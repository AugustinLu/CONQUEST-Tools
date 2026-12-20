"""LDOS profile: the computation, the command line and the PDOS viewer's tab."""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conquest_tools.ldos import (
    AtomicPDOS, compute_ldos, gaussian_broaden, load_atomic_pdos, miller_indices,
    plane_coordinates, plane_geometry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SILICON = REPO_ROOT / 'tests' / 'test_si_cubic'
BOHR = 0.52917721067

# A model interface: the A atoms (z < 0.5) have a 6 eV gap, the B atoms
# (z > 0.5) a 2 eV one, both centred on the Fermi level.
GRID = np.round(np.arange(-8.0, 8.0 + 1e-9, 0.01), 6)
GAPS = {'A': 3.0, 'B': 1.0}
ATOMS = [('A', 0.05), ('A', 0.15), ('A', 0.25), ('A', 0.35),
         ('B', 0.55), ('B', 0.65), ('B', 0.75), ('B', 0.85)]
CELL_BOHR = (8.0, 8.0, 60.0)


def _band(energy, centre):
    return np.exp(-0.5 * ((energy - centre) / 0.15) ** 2) / (0.15 * np.sqrt(2 * np.pi))


def _atom_file(label, spins=1):
    edge = GAPS[label]
    s = _band(GRID, -edge - 0.5)
    p = _band(GRID, edge + 0.5)
    blocks = []
    for spin in range(1, spins + 1):
        rows = ['# Spin %d' % spin, '# Original Fermi-level:     -4.0 eV',
                '# Energy(eV)   pDOS(/eV)',
                '#                  Total         l=0         l=1         l=2']
        rows += ['%12.6f %12.6f %12.6f %12.6f %12.6f' % (e, a + b, a, b, 0.0)
                 for e, a, b in zip(GRID, s, p)]
        blocks.append('\n'.join(rows))
    return '\n&\n'.join(blocks) + '\n'


def write_interface(directory, spins=1, atoms=ATOMS, cell=CELL_BOHR):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'Conquest_input').write_text(textwrap.dedent("""\
        IO.Coordinates coords.dat
        %block ChemicalSpeciesLabel
        1  10.0  A
        2  20.0  B
        %endblock ChemicalSpeciesLabel
        """))
    lines = ['%.6f 0.0 0.0' % cell[0], '0.0 %.6f 0.0' % cell[1], '0.0 0.0 %.6f' % cell[2],
             str(len(atoms))]
    for label, z in atoms:
        lines.append('0.25 0.25 %.6f %d T T T' % (z, 1 if label == 'A' else 2))
    (directory / 'coords.dat').write_text('\n'.join(lines) + '\n')
    for index, (label, _) in enumerate(atoms, start=1):
        (directory / ('Atom%07dDOS_l.dat' % index)).write_text(_atom_file(label, spins))
    return directory


@pytest.fixture
def interface(tmp_path):
    return write_interface(tmp_path / 'interface')


# --- Geometry -------------------------------------------------------------

def test_axis_names_and_miller_indices_are_reduced():
    assert miller_indices('c') == (0, 0, 1)
    assert miller_indices('x') == (1, 0, 0)
    assert miller_indices((0, 0, 2)) == (0, 0, 1)
    assert miller_indices('2 2 0') == (1, 1, 0)
    with pytest.raises(ValueError):
        miller_indices((0, 0, 0))
    with pytest.raises(ValueError):
        miller_indices('w')


def test_huge_miller_indices_are_refused_before_any_allocation():
    """(1000 1 0) would have allocated some 200 GB."""
    with pytest.raises(ValueError, match='Miller indices up to'):
        miller_indices((1000, 1, 0))


def test_profile_runs_along_the_plane_normal_of_a_skewed_cell():
    # Hexagonal cell: c is normal to the ab plane, a is not normal to (100).
    a, c = 3.0, 10.0
    lattice = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    hkl, normal, period, in_plane = plane_geometry(lattice, 'c')
    assert period == pytest.approx(c)
    assert np.allclose(normal, [0, 0, 1])
    assert abs(np.dot(in_plane, normal)) < 1e-12

    hkl, normal, period, _ = plane_geometry(lattice, 'a')
    # The (100) planes are a * sqrt(3) / 2 apart, along the normal of b and c.
    assert period == pytest.approx(a * np.sqrt(3) / 2)
    assert abs(np.dot(normal, lattice[1])) < 1e-12
    assert abs(np.dot(normal, lattice[2])) < 1e-12

    fractional = np.array([[0.3, 0.7, 0.25]])
    along, _ = plane_coordinates(fractional, lattice, 'a')
    assert along[0] == pytest.approx(0.3 * period)
    shifted, _ = plane_coordinates(fractional, lattice, 'a', shift=0.8)
    assert shifted[0] == pytest.approx(0.1 * period)


def test_energy_broadening_keeps_the_length_and_the_states():
    energy = np.linspace(-1.0, 1.0, 201)
    values = np.zeros(201)
    values[100] = 1.0 / 0.01
    broadened = gaussian_broaden(energy, values, 0.1)
    assert broadened.shape == values.shape
    assert np.sum(broadened) * 0.01 == pytest.approx(1.0, rel=1e-6)
    # A kernel wider than the grid must not lengthen it (pdos_gui's bug).
    assert gaussian_broaden(energy, values, 5.0).shape == values.shape


@pytest.mark.parametrize('sigma', [0.005, 0.003, 0.002, 0.001])
def test_energy_broadening_narrower_than_the_grid_keeps_the_states(sigma):
    # A Gaussian normalised analytically sums to 4 states at 0.001 eV on a
    # 0.01 eV grid; normalised on the grid it keeps the one state.
    energy = np.linspace(-1.0, 1.0, 201)
    values = np.zeros(201)
    values[100] = 1.0 / 0.01
    broadened = gaussian_broaden(energy, values, sigma)
    assert np.sum(broadened) * 0.01 == pytest.approx(1.0, rel=1e-12)


# --- The map --------------------------------------------------------------

def test_map_integrates_to_the_projected_dos(interface):
    data = load_atomic_pdos(str(interface))
    assert data.n_atoms == 8 and data.species_labels == ['A', 'B']
    assert data.channels == ['total', 's', 'p', 'd']
    assert data.default_energy_sigma == 0.0   # PostProcessCQ-style curves

    profile = compute_ldos(data, 'c', sigma_z=1.0, energy_window=(-6, 6))
    assert profile.period == pytest.approx(60.0 * BOHR)
    assert profile.axis_label == 'z (Å)'
    total = profile.layer_dos()['Total']
    expected = sum(data.curves[1]['total']).copy()
    expected = np.interp(profile.energy, data.energy, expected)
    assert np.allclose(total, expected, atol=1e-8 * expected.max())


def _single_atom_states(lattice, fractional, direction, sigma_z):
    """Whole-cell states of each atom, each given one state at one energy."""
    energy = np.array([-1.0, 0.0, 1.0])
    n_atoms = len(fractional)
    states = []
    for atom in range(n_atoms):
        curves = np.zeros((n_atoms, energy.size))
        curves[atom, 1] = 1.0
        data = AtomicPDOS(lattice, fractional, ['X'] * n_atoms, energy,
                          {1: {'total': curves}})
        profile = compute_ldos(data, direction, sigma_z=sigma_z, sigma_e=0.0,
                               energy_window=None)
        states.append(profile.layer_dos()['Total'][1])
    return np.array(states)


@pytest.mark.parametrize('period, sigma_z', [(5.43, 1.0), (400.0, 0.05), (1000.0, 0.1),
                                             (400.0, 1e-4)])
def test_every_atom_integrates_to_its_states_on_any_grid(period, sigma_z):
    # Long periods hit the cap on positions, with points several sigma_z
    # apart; each atom must still hold exactly its states, wherever it sits.
    lattice = np.diag([3.84, 3.84, period])
    fractional = np.random.default_rng(1).uniform(0.0, 1.0, (8, 3))
    states = _single_atom_states(lattice, fractional, 'c', sigma_z)
    assert np.allclose(states, 1.0, rtol=1e-12)


def test_resampling_a_long_energy_window_keeps_the_states():
    # More than 4000 energies are averaged onto 4000; an unbroadened
    # histogram must keep every spike.
    energy = np.round(np.arange(-30.0, 30.0 + 1e-9, 0.01), 6)
    curves = np.zeros((2, energy.size))
    rng = np.random.default_rng(2)
    for row in curves:
        row[rng.integers(0, energy.size, 50)] += 1.0 / 0.01
    data = AtomicPDOS(np.diag([5.0, 5.0, 10.0]), [[0, 0, 0.2], [0, 0, 0.7]],
                      ['X', 'Y'], energy, {1: {'total': curves}})
    profile = compute_ldos(data, 'c', sigma_e=0.0, energy_window=None)
    assert profile.energy.size == 4000
    width = profile.energy[1] - profile.energy[0]
    assert profile.layer_dos()['Total'].sum() * width == pytest.approx(100.0, rel=1e-9)


def test_states_sit_where_their_atoms_are(interface):
    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', sigma_z=0.5, energy_window=(-6, 6))
    # The B states at +1.5 eV peak in the B half of the cell.
    column = np.argmin(np.abs(profile.energy - 1.5))
    peak = profile.positions[np.argmax(profile.total[:, column])]
    assert 0.5 * profile.period < peak < profile.period
    # The A states at -3.5 eV are absent there.
    column = np.argmin(np.abs(profile.energy + 3.5))
    in_b = profile.window_mask((0.6 * profile.period, 0.8 * profile.period))
    assert profile.total[in_b, column].max() < 1e-6 * profile.total[:, column].max()


def test_moving_the_origin_only_rolls_the_map(interface):
    """The tail of an atom near one end of the cell continues at the other."""
    data = load_atomic_pdos(str(interface))
    settings = dict(sigma_z=1.0, n_positions=200)
    start = compute_ldos(data, 'c', **settings).total
    for shift in (0.25, 0.5, 0.75):
        moved = compute_ldos(data, 'c', shift=shift, **settings).total
        assert moved == pytest.approx(np.roll(start, int(200 * shift), axis=0), abs=1e-9)


def test_local_band_edges_follow_the_two_gaps(interface):
    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', sigma_z=1.0, energy_window=(-6, 6))
    valence, conduction = profile.band_edges(threshold=0.05)
    in_a = profile.window_mask((0.15 * profile.period, 0.25 * profile.period))
    in_b = profile.window_mask((0.65 * profile.period, 0.75 * profile.period))
    gap_a = np.median(conduction[in_a] - valence[in_a])
    gap_b = np.median(conduction[in_b] - valence[in_b])
    assert gap_a == pytest.approx(6.0, abs=0.6)
    assert gap_b == pytest.approx(2.0, abs=0.6)


@pytest.mark.parametrize('window', [(-6.0, -2.0), (2.0, 6.0)])
def test_band_edges_outside_the_window_are_missing(window):
    """A window without the Fermi level used to make every position metallic."""
    data = load_atomic_pdos(str(REPO_ROOT / 'examples' / 'data' / 'si001_slab'))
    profile = compute_ldos(data, 'c', energy_window=window)
    valence, conduction = profile.band_edges()
    if window[1] < 0:
        assert np.isnan(conduction).all()
        assert np.nanmax(valence) <= window[1] + 0.01
    else:
        assert np.isnan(valence).all()
        assert np.nanmin(conduction) >= window[0] - 0.01


def test_a_species_that_is_not_there_is_refused(interface):
    """A misspelt species gave an empty map, which looks like a gap."""
    data = load_atomic_pdos(str(interface))
    with pytest.raises(ValueError, match='No species Bb here'):
        compute_ldos(data, 'c', species=['Bb'])


def test_species_selection_and_slices(interface):
    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', sigma_z=1.0, species=['B'], energy_window=(-6, 6))
    assert profile.selected == ['B']
    assert np.allclose(profile.total, profile.maps['B'])
    whole = profile.layer_dos()
    assert np.allclose(whole['Total'], whole['B'])

    # A slice that wraps around the boundary holds the A atoms near z = 0.
    period = profile.period
    wrapped = profile.layer_dos((0.95 * period, 0.2 * period))
    inside = profile.layer_dos((0.3 * period, 0.5 * period))
    assert wrapped['A'].max() > 0 and inside['A'].max() > 0
    assert wrapped['B'].max() < whole['B'].max()


def test_orbital_channel_and_spin_selection(tmp_path):
    directory = write_interface(tmp_path / 'polarised', spins=2)
    data = load_atomic_pdos(str(directory))
    assert data.spins == [1, 2]
    both = compute_ldos(data, 'c', spin='sum', energy_window=(-6, 6))
    one = compute_ldos(data, 'c', spin=1, energy_window=(-6, 6))
    assert np.allclose(both.total, 2 * one.total)
    p_only = compute_ldos(data, 'c', channel='p', energy_window=(-6, 6))
    # The p channel holds only the conduction band of the model.
    assert p_only.total[:, p_only.energy < 0].max() < 1e-6 * p_only.total.max()
    with pytest.raises(ValueError):
        compute_ldos(data, 'c', spin=3)
    with pytest.raises(ValueError):
        compute_ldos(data, 'c', sigma_z=0.0)


def test_save_text_and_npz(interface, tmp_path):
    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', sigma_z=1.0, energy_window=(-2, 2))
    text = tmp_path / 'ldos.dat'
    profile.save(str(text))
    rows = np.loadtxt(text)
    assert rows.shape == (profile.positions.size * profile.energy.size, 3)
    assert np.allclose(rows[:, 2].reshape(profile.total.shape), profile.total, rtol=1e-5, atol=1e-12)

    archive = tmp_path / 'ldos.npz'
    profile.save(str(archive))
    stored = np.load(archive)
    assert np.allclose(stored['ldos'], profile.total)
    assert np.allclose(stored['ldos_A'] + stored['ldos_B'], profile.total)


def test_missing_projections_and_mismatched_atoms_are_explained(tmp_path):
    directory = write_interface(tmp_path / 'broken')
    for path in directory.glob('Atom*DOS*.dat'):
        path.unlink()
    with pytest.raises(ValueError, match='Atom\\*DOS'):
        load_atomic_pdos(str(directory))

    directory = write_interface(tmp_path / 'fewer', atoms=ATOMS)
    coords = (directory / 'coords.dat').read_text().splitlines()
    coords[3] = '7'
    (directory / 'coords.dat').write_text('\n'.join(coords[:-1]) + '\n')
    with pytest.raises(ValueError, match='different runs'):
        load_atomic_pdos(str(directory))


@pytest.fixture(scope='session')
def silicon(tmp_path_factory):
    """The silicon run, said to have its k-points on a mesh.

    They lie on a path, so the DOS means nothing; these tests look at the
    geometry and at the counting of states, for which any k-points do.
    """
    directory = tmp_path_factory.mktemp('silicon')
    for path in SILICON.iterdir():
        if path.is_file():
            shutil.copy(path, directory)
    text = (directory / 'Conquest_input').read_text()
    (directory / 'Conquest_input').write_text(
        text.replace('Diag.KspaceLines T', 'Diag.MPMesh T'))
    return directory


def test_a_band_structure_path_gives_no_ldos():
    with pytest.raises(ValueError, match='band-structure path'):
        load_atomic_pdos(str(SILICON))


def test_wavefunction_projection_of_the_silicon_fixture(silicon):
    data = load_atomic_pdos(str(silicon))
    assert data.source == 'Process*WF.dat'
    assert data.default_energy_sigma == pytest.approx(0.1)
    profile = compute_ldos(data, 'a', sigma_z=1.0, energy_window=(-1.5, 1.5))
    assert profile.period == pytest.approx(10.36 * BOHR)
    assert np.all(np.isfinite(profile.total))
    assert profile.total.max() > 0


def test_wavefunction_projection_counts_both_spins_like_postprocesscq(silicon):
    # PostProcessCQ doubles a non-spin-polarised DOS (spin_fac = 2), and so
    # does the wavefunction projection (io.pdos.spin_degeneracy); the map
    # takes it as it is, without doubling it a second time.
    from conquest_tools.io.pdos import pdos_from_wavefunctions
    data = load_atomic_pdos(str(silicon))
    assert data.spins == [1]
    total, raw = pdos_from_wavefunctions(str(silicon))
    both_spins = sum(np.asarray(atom[1]['total']) for atom in raw.values())
    width = total[1]['energy'][1] - total[1]['energy'][0]
    # 72 bands, two states each.
    assert np.sum(total[1]['total']) * width == pytest.approx(144.0)
    assert np.allclose(data.curves[1]['total'].sum(axis=0), both_spins)
    profile = compute_ldos(data, 'a', sigma_e=0.0, energy_window=(-1.5, 1.5))
    expected = np.interp(profile.energy, data.energy, both_spins)
    assert np.allclose(profile.layer_dos()['Total'], expected,
                       atol=1e-9 * expected.max())


# --- Drawing and the command line -------------------------------------------

def test_drawing_on_a_bare_figure(interface):
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import draw_ldos

    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', energy_window=(-6, 6))
    figure = Figure(figsize=(8, 6))
    axes = draw_ldos(figure, profile, data=data, window=(1.0, 5.0), show_edges=True,
                     log_scale=True)
    assert set(axes) == {'structure', 'map', 'colorbar', 'dos', 'cell'}
    assert axes['cell'].name == '3d'
    assert axes['map'].get_xlim() == pytest.approx((0.0, profile.period))
    axes = draw_ldos(figure, profile, data=data, show_structure=False)
    assert 'structure' not in axes and 'cell' not in axes
    axes = draw_ldos(figure, profile, data=data, show_cell=False)
    assert 'structure' in axes and 'cell' not in axes


def _run_cli(*arguments, block_gui=True):
    code = (
        'import sys\n'
        + ('for name in ("PySide6", "shiboken6", "pyqtgraph", "py3Dmol", "psutil"):\n'
           '    sys.modules[name] = None\n' if block_gui else '')
        + 'sys.argv = ["conquest-ldos", *sys.argv[1:]]\n'
        'from conquest_gui.ldos_main import main\n'
        'sys.exit(main())\n')
    environment = dict(os.environ)
    environment['MPLBACKEND'] = 'Agg'
    environment['PYTHONPATH'] = os.pathsep.join(
        filter(None, [str(REPO_ROOT), environment.get('PYTHONPATH')]))
    return subprocess.run([sys.executable, '-c', code, *arguments],
                          capture_output=True, text=True, env=environment)


def test_command_line_writes_figure_and_data_without_qt(interface, tmp_path):
    figure, data = tmp_path / 'ldos.png', tmp_path / 'ldos.npz'
    result = _run_cli(str(interface), '--hkl', '0', '0', '1', '--sigma-z', '0.8',
                      '--edges', '--window', '2', '10', '--save', str(figure),
                      '--data', str(data))
    assert result.returncode == 0, result.stderr
    assert figure.stat().st_size > 1000
    assert np.load(data)['ldos'].ndim == 2


def test_command_line_reports_a_directory_without_projections(tmp_path):
    directory = write_interface(tmp_path / 'empty')
    for path in directory.glob('Atom*DOS*.dat'):
        path.unlink()
    result = _run_cli(str(directory), '--save', str(tmp_path / 'x.png'))
    assert result.returncode != 0
    assert 'Atom*DOS*.dat' in result.stderr


def test_ldos_command_is_registered():
    text = (REPO_ROOT / 'pyproject.toml').read_text()
    assert 'conquest-ldos = "conquest_gui._launch:ldos"' in text


def test_command_line_opens_the_viewer_on_the_ldos_tab(interface, qtbot):
    from conquest_gui import ldos_main

    args = ldos_main.build_parser().parse_args(
        [str(interface), '--axis', 'a', '--sigma-z', '0.7', '--species', 'B',
         '--window', '1', '3', '--edges', '--orbital', 'p'])
    _, window = ldos_main.open_viewer(ldos_main.build_parser(), args, [])
    qtbot.addWidget(window)
    panel = window.ldos_panel
    assert window.tabs.currentWidget() is panel
    qtbot.waitUntil(lambda: panel.profile is not None)
    assert panel.profile.hkl == (1, 0, 0)
    assert panel.profile.sigma_z == pytest.approx(0.7)
    assert panel.profile.selected == ['B']
    qtbot.waitUntil(lambda: panel.profile.channel == 'p')
    assert panel.window() == (1.0, 3.0)
    assert panel.edges_check.isChecked()


# --- The PDOS viewer's tab ------------------------------------------------------

@pytest.fixture
def viewer(qtbot):
    from conquest_gui.pdos_gui import PDOSGUI
    window = PDOSGUI()
    qtbot.addWidget(window)
    window.show()
    return window


def test_tab_computes_when_shown(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    assert panel.profile is None          # not computed while hidden
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)
    assert panel.profile.selected == ['A', 'B']
    assert set(panel._axes) >= {'map', 'dos', 'structure'}
    assert not viewer.export_btn.isEnabled()   # that button saves the DOS tab


def test_tab_controls_recompute_and_redraw(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)

    panel.direction_combo.setCurrentText('a')
    qtbot.waitUntil(lambda: panel.profile.hkl == (1, 0, 0))
    assert panel.profile.period == pytest.approx(8.0 * BOHR)

    panel.direction_combo.setCurrentText(ldos_gui_custom())
    for box, value in zip(panel.miller_boxes, (0, 0, 2)):
        box.setValue(value)
    qtbot.waitUntil(lambda: panel.profile.hkl == (0, 0, 1))

    panel._species_boxes['A'].setChecked(False)
    assert panel.profile.selected == ['B']

    panel.whole_cell_check.setChecked(False)
    panel.window_low_spin.setValue(1.0)
    panel.window_high_spin.setValue(4.0)
    assert panel.window() == (1.0, 4.0)


def test_dragging_across_the_map_picks_the_slice(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)
    panel.canvas.draw()
    axes = panel._axes['map']

    class Event:
        def __init__(self, x):
            self.inaxes, self.xdata = axes, x

    panel.on_press(Event(3.0))
    panel.on_release(Event(9.0))
    assert not panel.whole_cell_check.isChecked()
    assert panel.window() == pytest.approx((3.0, 9.0))


def test_tab_explains_a_directory_without_projections(viewer, tmp_path, qtbot):
    directory = write_interface(tmp_path / 'totals_only')
    for path in directory.glob('Atom*DOS*.dat'):
        path.unlink()
    (directory / 'DOS.dat').write_text('# Spin 1\n-1.0 1.0\n0.0 2.0\n1.0 1.0\n')
    viewer.load_directory_path(str(directory))
    viewer.show_ldos_tab()
    assert viewer.ldos_panel.profile is None
    assert 'PostProcessCQ' in viewer.ldos_panel.info_label.text()


def ldos_gui_custom():
    from conquest_gui.ldos_gui import CUSTOM_DIRECTION
    return CUSTOM_DIRECTION


def test_every_offered_colour_map_draws(interface):
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import COLORMAPS, draw_ldos, get_colormap

    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', energy_window=(-6, 6))
    figure = Figure(figsize=(6, 4))
    for name in COLORMAPS:
        draw_ldos(figure, profile, data=data, colormap=name, show_structure=False)
    # The white-zero rainbows are white at zero and coloured above.
    rainbow = get_colormap('rainbow_white')
    assert tuple(rainbow(0.0)) == (1.0, 1.0, 1.0, 1.0)
    assert tuple(rainbow(0.5)) != (1.0, 1.0, 1.0, 1.0)
    # Any Matplotlib name works; an unknown one is refused with the list.
    assert get_colormap('coolwarm').name == 'coolwarm'
    with pytest.raises(ValueError, match='rainbow_white'):
        get_colormap('no_such_map')


def test_command_line_refuses_an_unknown_colour_map(interface, tmp_path):
    result = _run_cli(str(interface), '--cmap', 'no_such_map',
                      '--save', str(tmp_path / 'x.png'))
    assert result.returncode != 0
    assert 'no_such_map' in result.stderr



# --- Planes of any orientation (follow-ups of the Miller-plane review) --------

from conquest_tools.ldos import (flat_profile_warning, in_plane_lattice_vectors,
                                 MIN_PERIOD_PER_SIGMA)

CUBIC = np.eye(3) * 5.431
HEXAGONAL = np.array([[3.0, 0, 0], [-1.5, 3.0 * np.sqrt(3) / 2, 0], [0, 0, 4.9]])
SLAB = np.diag([3.84, 3.84, 57.87])


@pytest.mark.parametrize('lattice', [CUBIC, HEXAGONAL, SLAB], ids=['cubic', 'hexagonal', 'slab'])
@pytest.mark.parametrize('hkl', [(0, 0, 1), (1, 2, 0), (1, 1, 1), (1, 2, 3), (3, 1, 0), (2, -1, 1)])
def test_in_plane_vectors_are_a_basis_of_the_plane_lattice(lattice, hkl):
    v, w, v_indices, w_indices = in_plane_lattice_vectors(lattice, hkl)
    for vector, indices in ((v, v_indices), (w, w_indices)):
        assert np.dot(indices, hkl) == 0
        assert np.allclose(np.dot(indices, lattice), vector)
    _, normal, period, in_plane = plane_geometry(lattice, hkl)
    # Lying in the planes, and spanning them: area times spacing is the volume.
    assert abs(np.dot(v, normal)) < 1e-9 and abs(np.dot(w, normal)) < 1e-9
    area = np.linalg.norm(np.cross(v, w))
    assert area * period == pytest.approx(abs(np.linalg.det(lattice)))
    assert np.allclose(in_plane, v / np.linalg.norm(v))


def _interface_profile(directory, hkl, shift=0.0, sigma_z=0.5):
    data = load_atomic_pdos(str(directory))
    return data, compute_ldos(data, hkl, sigma_z=sigma_z, shift=shift,
                              energy_window=(-1.0, 1.0))


@pytest.mark.parametrize('hkl', [(0, 0, 1), (1, 2, 0), (1, 1, 1), (1, 2, 3)])
@pytest.mark.parametrize('shift', [0.0, 0.37])
def test_structure_strip_is_an_exact_projection(silicon, hkl, shift):
    """Each atom appears once per in-plane repeat, whatever the planes."""
    from conquest_gui.ldos_plot import _edge_on_atoms

    data, profile = _interface_profile(silicon, hkl, shift)
    v = np.linalg.norm(in_plane_lattice_vectors(data.lattice, hkl)[0])
    along, across, depth, index, thickness = _edge_on_atoms(data, profile, 3 * v, margin=0)
    assert len(index) == 3 * data.n_atoms
    assert np.bincount(index, minlength=data.n_atoms).tolist() == [3] * data.n_atoms
    assert np.all((along >= -1e-6) & (along < profile.period))
    # Every image sits where the profile puts its atom (on a circle of
    # circumference d, since 0 and d are the same position).
    expected = plane_coordinates(data.fractional, data.lattice, hkl, shift)[0]
    offset = np.mod(along - expected[index], profile.period)
    assert np.all(np.minimum(offset, profile.period - offset) < 1e-6)


def test_structure_strip_of_a_slab_along_an_in_plane_direction(tmp_path):
    """The strip used to be centred on the vacuum, and came out empty."""
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import draw_ldos

    directory = write_interface(tmp_path / 'slab')
    data = load_atomic_pdos(str(directory))
    profile = compute_ldos(data, (1, 2, 0), sigma_z=0.3, energy_window=(-6, 6))
    figure = Figure(figsize=(8, 6))
    axes = draw_ldos(figure, profile, data=data)
    strip = axes['structure']
    points = np.concatenate([collection.get_offsets() for collection in strip.collections
                             if len(collection.get_offsets())])
    low, high = strip.get_ylim()
    assert np.any((points[:, 1] >= low) & (points[:, 1] <= high))


def test_cell_view_draws_the_planes_of_the_slice(interface):
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import draw_ldos, planes_through_cell

    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, (1, 1, 1), energy_window=(-6, 6))
    for position in (0.0, 0.3 * profile.period, 0.9 * profile.period):
        for polygon in planes_through_cell(profile, position):
            # Every corner lies on a plane of the family at that position.
            phase = polygon.dot(profile.hkl) + profile.shift
            assert np.allclose(np.mod(phase - position / profile.period + 0.5, 1.0), 0.5)
            assert np.all((polygon >= -1e-9) & (polygon <= 1 + 1e-9))
    figure = Figure(figsize=(8, 6))
    axes = draw_ldos(figure, profile, data=data, window=(0.5, 1.0), cell_view=(30, 40))
    assert (axes['cell'].elev, axes['cell'].azim) == (30, 40)


def test_short_period_warning():
    assert flat_profile_warning(10.0, 1.0) is None
    assert 'nearly flat' in flat_profile_warning(MIN_PERIOD_PER_SIGMA * 1.0 - 0.01, 1.0)


def test_tab_shows_the_period_and_warns_when_it_is_short(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)
    assert panel.period_label.text().startswith('%.3f' % panel.profile.period)
    assert panel.period_warning.isHidden()

    panel.direction_combo.setCurrentText(ldos_gui_custom())
    for box, value in zip(panel.miller_boxes, (1, 2, 0)):
        box.setValue(value)
    panel.sigma_z_spin.setValue(1.5)
    qtbot.waitUntil(lambda: panel.profile.hkl == (1, 2, 0)
                    and panel.profile.sigma_z == pytest.approx(1.5))
    assert not panel.period_warning.isHidden()
    assert 'nearly flat' in panel.period_warning.text()
    assert 'simulation cell' in panel.miller_boxes[0].toolTip()


def test_zero_width_slice_shows_the_whole_cell(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)
    panel.whole_cell_check.setChecked(False)
    panel.window_low_spin.setValue(0.93)
    panel.window_high_spin.setValue(0.93)
    assert panel.window() is None
    assert panel._axes['dos'].get_legend().get_title().get_text() == 'Whole cell'


def test_tab_keeps_the_angle_of_the_3d_cell(viewer, interface, qtbot):
    panel = viewer.ldos_panel
    viewer.load_directory_path(str(interface))
    viewer.show_ldos_tab()
    qtbot.waitUntil(lambda: panel.profile is not None)
    panel._axes['cell'].view_init(35, 70)
    panel.log_check.setChecked(True)          # any redraw
    assert (panel._axes['cell'].elev, panel._axes['cell'].azim) == (35, 70)
    panel.cell_check.setChecked(False)
    assert 'cell' not in panel._axes


def test_command_line_refuses_a_zero_width_window_and_warns(interface, tmp_path):
    result = _run_cli(str(interface), '--window', '2', '2', '--save', str(tmp_path / 'x.png'))
    assert result.returncode != 0 and '--window' in result.stderr
    result = _run_cli(str(interface), '--hkl', '1', '2', '0', '--sigma-z', '1.5',
                      '--no-cell', '--save', str(tmp_path / 'y.png'))
    assert result.returncode == 0, result.stderr
    assert 'nearly flat' in result.stderr


# --- The slice DOS of an orbital channel ---------------------------------------

def test_an_orbital_channel_keeps_its_all_orbital_total(interface):
    data = load_atomic_pdos(str(interface))
    every = compute_ldos(data, 'c', energy_window=(-6, 6))
    p_only = compute_ldos(data, 'c', channel='p', energy_window=(-6, 6))
    assert every.all_orbital_maps is every.maps
    window = (0.6 * every.period, 0.8 * every.period)
    for label in ('A', 'B', 'Total'):
        assert np.allclose(p_only.layer_dos(window, all_orbitals=True)[label],
                           every.layer_dos(window)[label])
    # The p curves are part of the total, and in the model only above E_F.
    shells = p_only.layer_dos(window)
    totals = p_only.layer_dos(window, all_orbitals=True)
    assert np.all(shells['Total'] <= totals['Total'] + 1e-12)
    assert shells['Total'][p_only.energy < 0].max() < 1e-6 * shells['Total'].max()


def test_slice_is_named_inside_its_panel(interface):
    """Not as a title, which the 3-D cell view covered."""
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import draw_ldos

    data = load_atomic_pdos(str(interface))
    profile = compute_ldos(data, 'c', energy_window=(-6, 6))
    axes = draw_ldos(Figure(figsize=(8, 6)), profile, data=data, window=(1.0, 4.5))
    assert axes['dos'].get_title() == ''
    assert axes['dos'].get_legend().get_title().get_text() == '1.00–4.50 Å'


def _dos_lines(axes):
    return {line.get_label(): line for line in axes['dos'].get_lines()
            if not line.get_label().startswith('_')}


def test_slice_panel_shows_the_selected_shell_with_the_total(interface):
    from matplotlib.figure import Figure
    from conquest_gui.ldos_plot import draw_ldos

    data = load_atomic_pdos(str(interface))
    figure = Figure(figsize=(8, 6))
    profile = compute_ldos(data, 'c', channel='p', energy_window=(-6, 6))
    lines = _dos_lines(draw_ldos(figure, profile, data=data, show_cell=False))
    assert set(lines) == {'Total', 'Total p', 'A p', 'B p'}
    assert np.allclose(lines['Total'].get_xdata(), profile.layer_dos(all_orbitals=True)['Total'])
    assert np.allclose(lines['B p'].get_xdata(), profile.layer_dos()['B'])
    assert 'LDOS p' in figure.axes[-1].get_ylabel() or any(
        'LDOS p' in axis.get_ylabel() for axis in figure.axes)

    # One species: no separate shell total.  A shell a species lacks (d in
    # the model) is left out rather than drawn flat.
    profile = compute_ldos(data, 'c', channel='p', species=['B'], energy_window=(-6, 6))
    assert set(_dos_lines(draw_ldos(figure, profile, data=data))) == {'Total', 'B p'}
    profile = compute_ldos(data, 'c', channel='d', energy_window=(-6, 6))
    assert set(_dos_lines(draw_ldos(figure, profile, data=data))) == {'Total'}

    # The all-orbital view is unchanged.
    profile = compute_ldos(data, 'c', energy_window=(-6, 6))
    assert set(_dos_lines(draw_ldos(figure, profile, data=data))) == {'Total', 'A', 'B'}


def test_command_line_knows_the_f_shell():
    from conquest_gui.ldos_main import build_parser

    assert build_parser().parse_args(['.', '--orbital', 'f']).orbital == 'f'
