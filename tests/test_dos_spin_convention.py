"""Every DOS source counts the spins of a run the same way.

PostProcessCQ multiplies the DOS of a non-spin-polarised run by 2 (``spin_fac``
in ``tools/PostProcessing/process_module.f90``), so its ``DOS.dat`` and
``Atom*DOS*.dat`` count both spins.  The ``Process*WF.dat`` projection, the
``eigenvalues.dat`` histogram and ``BandStructure.density_of_states`` count
them the same way, so that the PDOS and band viewers draw the same curves for
the same run whatever files it left, and the species curves add up to the
total even when the two come from different sources.

The HfO2 checks against real PostProcessCQ output need a run too large for
the repository (200 MB of wavefunctions): a run of HfO2 with text
wavefunction files, ``DOS.dat`` and PostProcessCQ's
``Atom*DOS*.dat``, broadened with sigma_DOS = 0.1 eV. Point
``CONQUEST_TOOLS_HFO2_PDOS`` at its directory to run them.
"""
import os
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pytest

from conquest_tools.ldos import gaussian_broaden, load_atomic_pdos
from conquest_tools.io.bands import load_band_structure
from conquest_tools.io.pdos import (
    HARTREE_TO_EV, WAVEFUNCTION_SOURCE, load_all_pdos, parse_eigenvalues_file,
    pdos_from_wavefunctions, spin_degeneracy,
)

# numpy.trapz is numpy.trapezoid from NumPy 2.0 on.
trapezoid = getattr(np, 'trapezoid', None) or np.trapz

SILICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic')
HFO2 = os.environ.get('CONQUEST_TOOLS_HFO2_PDOS')
SIGMA = 0.1


def _states(curve):
    """States in a histogram of ``parse_eigenvalues_file`` layout."""
    energy = np.asarray(curve['energy'])
    return float(np.sum(curve['total']) * (energy[1] - energy[0]))


def _write_postprocesscq_dos(directory, grid, dos, fermi_level):
    """A ``DOS.dat`` in PostProcessCQ's layout (one spin block)."""
    lines = ['# Spin 1',
             '# Original Fermi-level: %12.5f eV' % fermi_level,
             '# DOS shifted relative to Fermi-level',
             '#  Energy (eV)     DOS (/eV)    Local iDOS']
    lines += ['%14.5f%14.5f%14.5f' % (energy, value, 0.0)
              for energy, value in zip(grid, dos)]
    (directory / 'DOS.dat').write_text('\n'.join(lines) + '\n')


@pytest.fixture
def silicon_with_dos_file(tmp_path):
    """The Si run with the ``DOS.dat`` PostProcessCQ would write, but no
    ``Atom*DOS*.dat``: the total then comes from the file and the species
    curves from the wavefunctions."""
    directory = tmp_path / 'si'
    shutil.copytree(SILICON, directory)
    bands = load_band_structure(SILICON)
    energies = bands.energies_relative(0)
    weights = np.asarray(bands.kpoint_weights)[:, None, None]
    grid = np.linspace(-5.0, 5.0, 2001)
    gaussians = np.exp(-0.5 * ((grid - energies[:, :, None]) / SIGMA) ** 2)
    # PostProcessCQ's sum: k-point weight, spin_fac = 2, unit-area Gaussian.
    dos = 2.0 * np.sum(weights * gaussians, axis=(0, 1)) / (SIGMA * np.sqrt(2 * np.pi))
    _write_postprocesscq_dos(directory, grid, dos, bands.fermi_level[0])
    return directory, grid, dos


def test_spin_degeneracy_is_two_only_without_spin_polarisation():
    assert spin_degeneracy(1) == 2.0
    assert spin_degeneracy(2) == 1.0


def test_every_source_of_one_run_counts_two_states_per_band():
    bands = load_band_structure(SILICON)
    expected = 2 * bands.n_bands

    from_eigenvalues = parse_eigenvalues_file(os.path.join(SILICON, 'eigenvalues.dat'))
    total, pdos = pdos_from_wavefunctions(SILICON)
    grid, curves = bands.density_of_states(sigma=0.05, n_points=4001)

    assert _states(from_eigenvalues[1]) == pytest.approx(expected)
    assert _states(total[1]) == pytest.approx(expected)
    assert trapezoid(curves['Total'], grid) == pytest.approx(expected, rel=1e-3)

    # Inside the wavefunction window the atoms hold the whole total.
    energy = np.asarray(total[1]['energy'])
    atoms = sum(np.asarray(atom[1]['total']) for atom in pdos.values())
    inside = np.abs(energy) < 1.0
    assert np.sum(atoms[inside]) == pytest.approx(np.sum(total[1]['total'][inside]), rel=1e-9)


def test_species_curves_add_up_to_a_total_from_dos_file(silicon_with_dos_file):
    directory, grid, dos = silicon_with_dos_file

    data = load_all_pdos(str(directory))
    assert data['total_dos_source'] == 'DOS.dat'
    assert data['pdos_source'] == WAVEFUNCTION_SOURCE

    energy = np.asarray(data['pdos'][1][1]['energy'])
    atoms = sum(np.asarray(atom[1]['total']) for atom in data['pdos'].values())
    broadened = np.interp(grid, energy, gaussian_broaden(energy, atoms, SIGMA))
    # Within the wavefunction window. The projection used to count one spin
    # only, which made it half as high.
    inside = np.abs(grid) < 1.0
    np.testing.assert_allclose(broadened[inside], dos[inside], atol=0.02 * dos.max())


def test_pdos_viewer_species_curve_matches_its_total(qtbot, silicon_with_dos_file):
    from conquest_gui.pdos_gui import PDOSGUI

    directory, _, _ = silicon_with_dos_file
    gui = PDOSGUI()
    qtbot.addWidget(gui)
    gui.load_directory_path(str(directory))
    gui.broadening_spin.setValue(0.0)
    gui.mode_combo.setCurrentText('Species-resolved DOS')
    gui.plot_data()

    lines = {line.get_label(): line for line in gui.canvas.axes.lines}
    total_energy, total = (np.asarray(values, dtype=float)
                           for values in lines['Total DOS'].get_data())
    species_energy, species = (np.asarray(values, dtype=float)
                               for values in lines['Si'].get_data())
    # DOS.dat is already broadened: broaden the projection to match it.
    species = gaussian_broaden(species_energy, species, SIGMA)
    inside = np.abs(total_energy) < 1.0
    np.testing.assert_allclose(np.interp(total_energy[inside], species_energy, species),
                               total[inside], atol=0.02 * total.max())


def test_a_spin_polarised_run_counts_each_channel_once(tmp_path):
    directory = tmp_path / 'polarised'
    directory.mkdir()
    (directory / 'Conquest_input').write_text(textwrap.dedent("""\
        IO.Coordinates coords.dat
        Diag.MPMesh T
        %block ChemicalSpeciesLabel
         1 28.086 Si
        %endblock
        """))
    (directory / 'coords.dat').write_text(
        '10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1 T T T\n')
    lines = ['#        3 eigenvalues      2 kpoints',
             '# Ef:      -0.1000000000     -0.1200000000',
             '# Format: nk kx ky kz weight, followed by eigenvalues']
    for spin in range(2):
        for kpoint in range(2):
            lines.append('%6d%12.5f%12.5f%12.5f%17.10f' % (kpoint + 1, 0.1 * kpoint, 0.0, 0.0, 0.5))
            lines += ['%6d%18.10f' % (band + 1, -0.3 + 0.2 * band + 0.01 * spin)
                      for band in range(3)]
    (directory / 'eigenvalues.dat').write_text('\n'.join(lines) + '\n')

    data = parse_eigenvalues_file(str(directory / 'eigenvalues.dat'))
    assert _states(data[1]) == pytest.approx(3.0)
    assert _states(data[2]) == pytest.approx(3.0)

    bands = load_band_structure(str(directory))
    assert bands.spin_degeneracy == 1.0
    for spin in range(2):
        grid, curves = bands.density_of_states(sigma=0.05, spin=spin, n_points=4001)
        assert trapezoid(curves['Total'], grid) == pytest.approx(3.0, rel=1e-3)


# ----------------------------------------------------------------------
# HfO2: real PostProcessCQ output against the wavefunction projection
# ----------------------------------------------------------------------
needs_hfo2 = pytest.mark.skipif(
    not (HFO2 and os.path.isdir(HFO2)),
    reason='set CONQUEST_TOOLS_HFO2_PDOS to the HfO2 PostProcessCQ run')


@pytest.fixture
def hfo2_without_atom_files(tmp_path):
    """The HfO2 run without ``Atom*DOS*.dat``: ``DOS.dat`` total, wavefunction
    species curves, the combination that used to disagree by 2."""
    directory = tmp_path / 'hfo2'
    directory.mkdir()
    for name in os.listdir(HFO2):
        if not (name.startswith('Atom') and 'DOS' in name):
            os.symlink(os.path.realpath(os.path.join(HFO2, name)), directory / name)
    return str(directory)


@needs_hfo2
def test_hfo2_postprocesscq_counts_44_electrons_below_the_fermi_level():
    data = load_all_pdos(HFO2)
    assert data['pdos_source'] == 'Atom*DOS*.dat'
    total = data['total_dos'][1]
    below = total['energy'] <= 0.0
    assert trapezoid(total['total'][below], total['energy'][below]) == pytest.approx(44.0, abs=0.01)


@needs_hfo2
def test_hfo2_both_sources_give_the_same_curves(hfo2_without_atom_files):
    postprocesscq = load_all_pdos(HFO2)
    projected = load_all_pdos(hfo2_without_atom_files)
    assert projected['pdos_source'] == WAVEFUNCTION_SOURCE
    assert projected['total_dos_source'] == 'DOS.dat'

    energy = np.asarray(projected['pdos'][1][1]['energy'])
    # The same 44 electrons below the Fermi level as PostProcessCQ.
    atoms = sum(np.asarray(atom[1]['total']) for atom in projected['pdos'].values())
    assert np.sum(atoms[energy <= 0.0]) * (energy[1] - energy[0]) == pytest.approx(44.0, abs=1e-6)

    # Atom by atom, broadened like PostProcessCQ (sigma_DOS = 0.1 eV).
    for index, atom in postprocesscq['pdos'].items():
        reference = atom[1]
        curve = gaussian_broaden(
            energy, np.asarray(projected['pdos'][index][1]['total']), SIGMA)
        np.testing.assert_allclose(np.interp(reference['energy'], energy, curve),
                                   reference['total'], atol=0.01 * np.max(reference['total']))

    # And the species curves add up to the DOS.dat total they are drawn with.
    total = projected['total_dos'][1]
    broadened = np.interp(total['energy'], energy,
                          gaussian_broaden(energy, atoms, SIGMA))
    np.testing.assert_allclose(broadened, total['total'], atol=0.01 * np.max(total['total']))


# ----------------------------------------------------------------------
# A spin-polarised run read from its wavefunctions
# ----------------------------------------------------------------------
@pytest.fixture
def polarised_silicon(tmp_path):
    """The silicon run with its one channel written twice, as spin 1 and 2,
    the second with the Fermi level 0.01 Ha lower."""
    for name in ('Conquest_input', 'coords.dat', 'Si.ion'):
        (tmp_path / name).write_bytes(Path(SILICON, name).read_bytes())
    for stub in ('Process', 'ProcessSij'):
        for spin in (1, 2):
            (tmp_path / f'{stub}0000001WF{spin}.dat').write_bytes(
                Path(SILICON, f'{stub}0000001WF.dat').read_bytes())
    text = Path(SILICON, 'eigenvalues.dat').read_text()
    lines = text.splitlines(keepends=True)
    header = [line for line in lines if line.startswith('#')]
    rows = [line for line in lines if not line.startswith('#')]
    level = float(header[1].split(':')[1])
    header[1] = f'# Ef: {level:18.10f} {level - 0.01:18.10f}\n'
    (tmp_path / 'eigenvalues.dat').write_text(''.join(header + rows + rows))
    return tmp_path


def test_both_spins_are_projected_from_their_own_fermi_level(polarised_silicon):
    """The files are named WF1 and WF2, and went unseen."""
    data = load_all_pdos(str(polarised_silicon))
    assert data['pdos_source'] == 'Process*WF.dat'
    one, two = (data['total_dos'][spin] for spin in (1, 2))
    assert one['fermi_level'] - two['fermi_level'] == pytest.approx(0.01 * HARTREE_TO_EV)
    assert data['pdos'][1][2]['fermi_level'] == two['fermi_level']
    # The same states, so the curves coincide in absolute energy.
    for curves in (data['total_dos'], data['pdos'][1]):
        centres = [np.average(curves[spin]['energy'], weights=curves[spin]['total'])
                   + curves[spin]['fermi_level'] for spin in (1, 2)]
        assert centres[0] == pytest.approx(centres[1], abs=0.01)


def test_the_ldos_of_both_spins_keeps_their_states(polarised_silicon):
    """Each channel has a grid of its own; the second lost its outer states."""
    path = polarised_silicon / 'Conquest_input'
    path.write_text(path.read_text().replace('Diag.KspaceLines T', 'Diag.MPMesh T'))
    data = load_atomic_pdos(str(polarised_silicon))
    width = data.energy[1] - data.energy[0]
    states = [data.curves[spin]['total'].sum() * width for spin in (1, 2)]
    assert states[0] == pytest.approx(states[1], rel=1e-3)
    raw = load_all_pdos(str(polarised_silicon))['pdos']
    expected = sum(trapezoid(atom[2]['total'], atom[2]['energy']) for atom in raw.values())
    assert states[1] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize('aligned', [True, False])
def test_the_band_viewer_puts_each_dos_at_its_own_energies(qtbot, polarised_silicon, aligned):
    from conquest_gui.bands_gui import BandStructureWindow
    viewer = BandStructureWindow()
    qtbot.addWidget(viewer)
    viewer.load_directory_path(str(polarised_silicon))
    viewer.fermi_checkbox.setChecked(aligned)
    viewer.broadening_spin.setValue(0.0)
    total = viewer.pdos['total_dos']
    for spin in (0, 1):
        for channel, (energy, _, _) in enumerate(viewer._dos_curves(spin), start=1):
            shift = 0.0 if aligned else total[channel]['fermi_level']
            assert energy[0] == pytest.approx(total[channel]['energy'][0] + shift)
