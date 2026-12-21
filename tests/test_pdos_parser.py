import os
import shutil

import pytest
import numpy as np
from ase.build import bulk
from conquest_tools.io import write_kpoints
from conquest_tools.io.pdos import (
    total_dos_from_pdos,
    HARTREE_TO_EV, common_grid, load_all_pdos, parse_dos_file, parse_eigenvalues_file,
    parse_pdos_file, rebin, uses_kpoint_path,
)
from conquest_tools.io.structure import read_species_mapping

def test_parse_dos_file(tmp_path):
    dos_content = """# Spin 1
# Original Fermi-level:     -5.95647 eV
# DOS shifted relative to Fermi-level
#  Energy (eV)     DOS (/eV)    Local iDOS
     -27.21139       0.10000       0.00000
     -27.18417       0.20000       0.00000
"""
    dos_file = tmp_path / "DOS.dat"
    dos_file.write_text(dos_content)

    data = parse_dos_file(str(dos_file))
    assert data['fermi_level'] == -5.95647
    assert 1 in data
    assert np.allclose(data[1]['energy'], [-27.21139, -27.18417])
    assert np.allclose(data[1]['total'], [0.1, 0.2])

def test_parse_pdos_file(tmp_path):
    pdos_content = """# Spin 1
# Original Fermi-level:     -5.95 eV
# DOS shifted relative to Fermi-level
# Energy(eV)   pDOS(/eV)
#                  Total         l=0         l=1                                 l=2
   -27.21     0.1     0.2     0.3     0.4     0.5     0.6     0.7     0.8     0.9     1.0
"""
    pdos_file = tmp_path / "Atom0000001DOS_lm.dat"
    pdos_file.write_text(pdos_content)

    data = parse_pdos_file(str(pdos_file))
    assert data['fermi_level'] == -5.95
    assert 1 in data
    assert np.allclose(data[1]['energy'], [-27.21])
    assert np.allclose(data[1]['total'], [0.1])
    assert np.allclose(data[1]['s'], [0.2])
    assert np.allclose(data[1]['p'], [1.2]) # 0.3 + 0.4 + 0.5
    assert np.allclose(data[1]['d'], [4.0]) # 0.6 + 0.7 + 0.8 + 0.9 + 1.0


def test_parse_l_resolved_pdos_for_single_and_two_spin_files(tmp_path):
    pdos_content = """# Spin 1
# Original Fermi-level:     -7.93 eV
# Energy(eV)   pDOS(/eV)
#                  Total         l=0         l=1         l=2
   -1.0     1.0     0.1     0.2     0.7
&
# Spin 2
   -1.0     2.0     0.3     0.4     1.3
"""
    pdos_file = tmp_path / "Atom0000001DOS_l.dat"
    pdos_file.write_text(pdos_content)

    data = parse_pdos_file(str(pdos_file))

    assert np.allclose(data[1]['s'], [0.1])
    assert np.allclose(data[1]['p'], [0.2])
    assert np.allclose(data[1]['d'], [0.7])
    assert np.allclose(data[2]['s'], [0.3])
    assert np.allclose(data[2]['p'], [0.4])
    assert np.allclose(data[2]['d'], [1.3])


def test_parse_eigenvalues_file_builds_weighted_fermi_referenced_dos(tmp_path):
    eigenvalues_content = """#        2 eigenvalues      2 kpoints
# Ef:       0.0000000000
# Format: nk kx ky kz weight, followed by eigenvalues
     1     0.00000     0.00000     0.00000     0.2500000000
     1     -0.1000000000
     2      0.1000000000
     2     0.50000     0.00000     0.00000     0.7500000000
     1     -0.2000000000
     2      0.2000000000
"""
    eigenvalues_file = tmp_path / "eigenvalues.dat"
    eigenvalues_file.write_text(eigenvalues_content)

    data = parse_eigenvalues_file(str(eigenvalues_file))

    assert data['fermi_level'] == 0.0
    assert 1 in data
    energy, dos = data[1]['energy'], data[1]['total']
    # Two bands, each holding both spins of this unpolarised run.
    assert np.isclose(np.sum((dos[1:] + dos[:-1]) * np.diff(energy) / 2), 4.0)
    assert data[1]['energy'][0] < -0.2 * HARTREE_TO_EV
    assert data[1]['energy'][-1] > 0.2 * HARTREE_TO_EV


def test_parse_eigenvalues_file_bins_finely_whatever_the_range(tmp_path):
    # Semicore states 60 eV below the Fermi level and bands 150 eV above it.
    levels = [-2.2, -0.3, -0.1, 0.1, 5.5]
    lines = ['#  %7d eigenvalues %6d kpoints' % (len(levels), 1),
             '# Ef:       0.0000000000',
             '# Format: nk kx ky kz weight, followed by eigenvalues',
             '     1     0.00000     0.00000     0.00000     1.0000000000']
    lines += ['%6d%18.10f' % (band + 1, level) for band, level in enumerate(levels)]
    eigenvalues_file = tmp_path / "eigenvalues.dat"
    eigenvalues_file.write_text('\n'.join(lines) + '\n')

    data = parse_eigenvalues_file(str(eigenvalues_file))
    energy, dos = data[1]['energy'], data[1]['total']

    assert energy[1] - energy[0] <= 0.0101
    assert np.sum(dos) * (energy[1] - energy[0]) == pytest.approx(10.0)

    capped = parse_eigenvalues_file(str(eigenvalues_file), max_points=3001)
    assert len(capped[1]['energy']) == 3001
    assert np.sum(capped[1]['total']) * np.diff(capped[1]['energy'])[0] == pytest.approx(10.0)


def test_load_all_pdos_uses_sources_in_authoritative_order(tmp_path):
    # Atom-projected files take precedence over DOS.dat.
    (tmp_path / "DOS.dat").write_text("0.0 99.0\n1.0 99.0\n")
    (tmp_path / "Atom0000001DOS_lm.dat").write_text(
        "# Broadening: 0.01000\n0.0 1.0\n1.0 2.0\n"
    )
    (tmp_path / "Atom0000002DOS_lm.dat").write_text(
        "# Broadening: 0.01000\n0.0 3.0\n1.0 4.0\n"
    )

    (tmp_path / "coords.dat").write_text(
        "10 0 0\n0 10 0\n0 0 10\n2\n0 0 0 1 T T T\n0.5 0.5 0.5 1 T T T\n")

    data = load_all_pdos(str(tmp_path))

    assert data['total_dos_source'] == 'Atom*DOS*.dat'
    assert np.allclose(data['total_dos'][1]['total'], [4.0, 6.0])
    assert data['source_broadening'] == 0.01


def test_load_all_pdos_falls_back_to_eigenvalues_when_no_dos_files(tmp_path):
    (tmp_path / "eigenvalues.dat").write_text("""#        1 eigenvalues      1 kpoints
# Ef:       0.0000000000
# Format: nk kx ky kz weight, followed by eigenvalues
     1     0.00000     0.00000     0.00000     1.0000000000
     1      0.1000000000
""")

    data = load_all_pdos(str(tmp_path))

    assert data['total_dos_source'] == 'eigenvalues.dat'
    assert 1 in data['total_dos']


def test_load_all_pdos_prefers_dos_dat_over_eigenvalues_without_atom_files(tmp_path):
    (tmp_path / "DOS.dat").write_text("0.0 5.0\n1.0 6.0\n")
    (tmp_path / "eigenvalues.dat").write_text("""#        1 eigenvalues      1 kpoints
# Ef:       0.0000000000
# Format: nk kx ky kz weight, followed by eigenvalues
     1     0.00000     0.00000     0.00000     1.0000000000
     1      0.1000000000
""")

    data = load_all_pdos(str(tmp_path))

    assert data['total_dos_source'] == 'DOS.dat'
    assert np.allclose(data['total_dos'][1]['total'], [5.0, 6.0])


def test_species_mapping_falls_back_to_trajectory_when_coordinates_are_absent(tmp_path):
    (tmp_path / "Conquest_input").write_text("""IO.Coordinates coords.in
%block ChemicalSpeciesLabel
1 1.008 H
2 15.999 O
%endblock
""")
    (tmp_path / "trajectory.xyz").write_text("""2
first trajectory frame
H 0.0 0.0 0.0
O 0.0 0.0 1.0
""")

    labels, atom_species = read_species_mapping(str(tmp_path))

    assert atom_species == {1: 'H', 2: 'O'}
    assert labels['H'] == 'H'
    assert labels['O'] == 'O'


def test_rotated_projection_is_reported(tmp_path):
    """Process.RotatePDOS changes what the m columns mean, and nothing in the
    output file records it, so the flag has to come from the input."""
    from conquest_tools.io.pdos import uses_rotated_projection

    (tmp_path / 'Conquest_input').write_text('Process.Job pdos\n')
    assert uses_rotated_projection(str(tmp_path)) is False

    (tmp_path / 'Conquest_input').write_text('Process.Job pdos\nProcess.RotatePDOS T\n')
    assert uses_rotated_projection(str(tmp_path)) is True

    (tmp_path / 'Conquest_input').write_text('Process.RotatePDOS F\n')
    assert uses_rotated_projection(str(tmp_path)) is False

    # No input file at all must not raise.
    assert uses_rotated_projection(str(tmp_path / 'nowhere')) is False


def test_load_all_pdos_reports_the_projection_frame(tmp_path):
    from conquest_tools.io.pdos import load_all_pdos

    (tmp_path / 'Conquest_input').write_text('Process.RotatePDOS T\n')
    assert load_all_pdos(str(tmp_path))['rotated_projection'] is True


def test_configured_broadening_is_reported_in_ev(tmp_path):
    """Process.sigma_DOS is in Hartree; the viewer compares against eV."""
    (tmp_path / "Conquest_input").write_text(
        "Process.sigma_DOS 0.001   ! default, in Hartree\n"
    )
    (tmp_path / "DOS.dat").write_text("0.0 1.0\n1.0 2.0\n")

    data = load_all_pdos(str(tmp_path))

    assert data['total_dos_source'] == 'DOS.dat'
    assert data['source_broadening'] == pytest.approx(0.001 * HARTREE_TO_EV)


def test_postprocesscq_default_broadening_is_known(tmp_path):
    """Without Process.sigma_DOS, PostProcessCQ broadens by 0.001 Ha; zero was assumed."""
    (tmp_path / "Conquest_input").write_text("Process.n_DOS 1001\n")
    (tmp_path / "DOS.dat").write_text("0.0 1.0\n1.0 2.0\n")

    data = load_all_pdos(str(tmp_path))

    assert data['total_dos_source'] == 'DOS.dat'
    assert data['source_broadening'] == pytest.approx(0.001 * HARTREE_TO_EV)


SI_CUBIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic')


def test_projected_dos_falls_back_on_the_wavefunctions():
    """Without PostProcessCQ output, Process*WF.dat still gives a pDOS."""
    from conquest_tools.io.pdos import WAVEFUNCTION_SOURCE, load_all_pdos

    data = load_all_pdos(SI_CUBIC)

    assert data['pdos_source'] == WAVEFUNCTION_SOURCE
    assert data['total_dos_source'] == WAVEFUNCTION_SOURCE
    assert data['rotated_projection'] is False
    assert sorted(data['pdos']) == list(range(1, 9))

    atom = data['pdos'][1][1]
    width = atom['energy'][1] - atom['energy'][0]
    # The l shells partition the basis, so they add up to the atom's total.
    np.testing.assert_allclose(atom['s'] + atom['p'] + atom['d'], atom['total'],
                               atol=1e-9)
    # k-point weights are normalised, and the unpolarised run counts both
    # spins, as PostProcessCQ does: two states per band.
    total = data['total_dos'][1]
    assert np.sum(total['total']) * width == pytest.approx(144.0)


def test_wavefunction_projection_can_be_switched_off():
    from conquest_tools.io.pdos import load_all_pdos

    data = load_all_pdos(SI_CUBIC, project_wavefunctions=False)

    assert data['pdos'] == {}
    assert data['total_dos_source'] == 'eigenvalues.dat'


def test_band_path_runs_are_flagged(tmp_path):
    from conquest_tools.io.pdos import load_all_pdos

    (tmp_path / 'Conquest_input').write_text('Diag.KspaceLines T\n')
    assert load_all_pdos(str(tmp_path))['kpoint_path'] is True


def test_each_spin_keeps_its_own_fermi_level(tmp_path):
    path = tmp_path / 'DOS.dat'
    path.write_text(
        "# Spin 1\n# Original Fermi-level:     -5.00000 eV\n  -1.0  2.0  0.0\n   0.0  3.0  2.5\n&\n"
        "# Spin 2\n# Original Fermi-level:     -4.50000 eV\n  -1.0  1.0  0.0\n   0.0  2.0  1.5\n&\n")

    for data in (parse_dos_file(str(path)), parse_pdos_file(str(path))):
        assert data['fermi_level'] == -5.0
        assert [data[spin]['fermi_level'] for spin in (1, 2)] == [-5.0, -4.5]
    assert list(parse_dos_file(str(path))[2]['integrated']) == [0.0, 1.5]


def _rows(n_columns):
    """Two energies; every column after them holds its own number."""
    return ''.join(
        '%10.3f' % energy + ''.join('%12.5f' % column for column in range(1, n_columns)) + '\n'
        for energy in (-1.0, 0.0))


def test_f_shells_are_read_in_both_layouts(tmp_path):
    """s, p, d and f take six columns by l, as s and the p shell do by m."""
    by_l = tmp_path / 'Atom0000001DOS_l.dat'
    by_l.write_text(_rows(6))
    curves = parse_pdos_file(by_l)[1]
    assert [curves[shell][0] for shell in 'spdf'] == [2, 3, 4, 5]

    by_m = tmp_path / 'Atom0000001DOS_lm.dat'
    by_m.write_text(_rows(18))
    curves = parse_pdos_file(by_m)[1]
    assert [curves[shell][0] for shell in 'spdf'] == [
        2, 3 + 4 + 5, sum(range(6, 11)), sum(range(11, 18))]

    sp_by_m = tmp_path / 'Atom0000002DOS_lm.dat'
    sp_by_m.write_text(_rows(6))
    curves = parse_pdos_file(sp_by_m)[1]
    assert curves['p'][0] == 12 and 'd' not in curves and 'f' not in curves


def test_fortran_exponents_are_not_skipped(tmp_path):
    (tmp_path / 'DOS.dat').write_text('-1.0D+00 2.0D-01 0.0\n0.0D+00 3.0D-01 0.2\n')
    assert parse_dos_file(tmp_path / 'DOS.dat')[1]['total'].tolist() == [0.2, 0.3]


@pytest.mark.parametrize('with_total', [True, False])
def test_the_sum_of_some_atoms_is_not_the_total(tmp_path, with_total):
    """Process.n_atoms_pDOS makes PostProcessCQ project some atoms only."""
    (tmp_path / 'coords.dat').write_text(
        '5 0 0\n0 5 0\n0 0 5\n2\n0 0 0 1 T T T\n0.5 0.5 0.5 1 T T T\n')
    (tmp_path / 'Atom0000002DOS_l.dat').write_text(_rows(5))
    if with_total:
        (tmp_path / 'DOS.dat').write_text('-1.0 9.0 0.0\n0.0 9.0 9.0\n')
    data = load_all_pdos(str(tmp_path))
    if with_total:
        assert data['total_dos_source'] == 'DOS.dat'
        assert data['total_dos'][1]['total'].tolist() == [9.0, 9.0]
    else:
        assert data['total_dos_source'] == 'Atom*DOS*.dat (1 of 2 atoms missing)'


@pytest.mark.parametrize('extra', ['stale', 'empty'])
def test_left_over_or_empty_atom_files_are_not_the_total(tmp_path, extra):
    """An atom file of another run, or one with no curve, made the total."""
    (tmp_path / 'coords.dat').write_text(
        '5 0 0\n0 5 0\n0 0 5\n2\n0 0 0 1 T T T\n0.5 0.5 0.5 1 T T T\n')
    (tmp_path / 'Atom0000001DOS_l.dat').write_text(_rows(5))
    if extra == 'stale':
        (tmp_path / 'Atom0000002DOS_l.dat').write_text(_rows(5))
        (tmp_path / 'Atom0000003DOS_l.dat').write_text(_rows(5))
    else:
        (tmp_path / 'Atom0000002DOS_l.dat').write_text('')
    (tmp_path / 'DOS.dat').write_text('-1.0 9.0 0.0\n0.0 9.0 9.0\n')
    data = load_all_pdos(str(tmp_path))
    assert data['total_dos_source'] == 'DOS.dat'


def test_atoms_on_different_grids_keep_their_states():
    """States outside the first atom's grid fell off the sum."""
    narrow = np.linspace(-1.0, 0.0, 11)
    wide = np.linspace(-1.0, 2.0, 31)
    pdos = {1: {1: {'energy': narrow, 'total': np.full(11, 0.1)}},
            2: {1: {'energy': wide, 'total': np.where(wide > 1.0, 0.1, 0.0)}}}
    total = total_dos_from_pdos(pdos)[1]
    spacing = total['energy'][1] - total['energy'][0]
    states = sum(c[1]['total'].sum() * (c[1]['energy'][1] - c[1]['energy'][0])
                 for c in pdos.values())
    assert total['total'].sum() * spacing == pytest.approx(states)


def test_wavefunction_files_that_cannot_be_used_are_explained(tmp_path):
    """They were passed over without a word."""
    for name in ('Conquest_input', 'coords.dat', 'Si.ion', 'eigenvalues.dat'):
        shutil.copy(os.path.join(SI_CUBIC, name), tmp_path)
    # The first record of a binary file, CONQUEST's default format.
    (tmp_path / 'Process0000001WF.dat').write_bytes(b'\x04\0\0\0\x08\0\0\0\x04\0\0\0')
    data = load_all_pdos(str(tmp_path))
    assert data['pdos'] == {}
    assert 'IO.MatrixFile.BinaryFormat F' in data['projection_error']

    shutil.copy(os.path.join(SI_CUBIC, 'Process0000001WF.dat'), tmp_path)
    data = load_all_pdos(str(tmp_path))
    assert data['pdos'] == {} and 'ProcessSij' in data['projection_error']
    assert data['total_dos_source'] == 'eigenvalues.dat'


def test_the_mesh_wins_over_the_lines(tmp_path):
    """As in initial_read_module.f90."""
    (tmp_path / 'Conquest_input').write_text('Diag.KspaceLines T\nDiag.MPMesh T\n')
    assert load_all_pdos(str(tmp_path))['kpoint_path'] is False


def test_a_sum_over_an_unknown_number_of_atoms_is_not_the_total(tmp_path):
    """Process.n_atoms_pDOS, and no coordinate file to count the atoms."""
    (tmp_path / 'Atom0000001DOS_l.dat').write_text('0.0 1.0 1.0\n1.0 2.0 2.0\n')
    assert 'there may be more' in load_all_pdos(str(tmp_path))['total_dos_source']
    (tmp_path / 'DOS.dat').write_text('0.0 20.0\n1.0 20.0\n')
    data = load_all_pdos(str(tmp_path))
    assert data['total_dos_source'] == 'DOS.dat'
    assert data['total_dos'][1]['total'].tolist() == [20.0, 20.0]


def test_rebinning_keeps_the_states():
    energy = np.linspace(-5, 5, 201)
    values = np.where(np.arange(201) == 180, 20.0, 0.0)  # one state
    other = np.linspace(-6, 2, 111)
    grid = common_grid([other, energy])
    for source, curve in ((energy, values), (other, np.ones(111))):
        states = curve.sum() * (source[1] - source[0])
        assert rebin(grid, source, curve).sum() * (grid[1] - grid[0]) == pytest.approx(states)


def test_a_band_path_listed_by_the_calculator_is_known_as_one(tmp_path):
    atoms = bulk('Si', cubic=True)
    for kpts, is_path in (({'path': 'GX', 'npoints': 5}, True), (np.zeros((2, 3)), False),
                          ((2, 2, 2), False)):
        (tmp_path / 'Conquest_input').write_text(write_kpoints(atoms, kpts))
        assert uses_kpoint_path(str(tmp_path)) is is_path


def test_eigenvalue_dos_weighs_k_points_and_shifts_each_spin_to_its_fermi_level(tmp_path):
    """Two bands at two k-points of weight 0.25 and 0.75, and two Fermi levels."""
    states = {1: [(0.25, [-0.5, -0.1]), (0.75, [-0.4, 0.0])],
              2: [(0.25, [-0.3, 0.1]), (0.75, [-0.2, 0.2])]}
    fermi = {1: -0.2, 2: 0.15}
    lines = ['#        2 eigenvalues      2 kpoints',
             '# Ef: %16.10f %16.10f' % (fermi[1], fermi[2]),
             '# Format: nk kx ky kz weight, followed by eigenvalues']
    for spin in (1, 2):
        for k, (weight, energies) in enumerate(states[spin], start=1):
            lines.append('%6d%12.5f%12.5f%12.5f%17.10f' % (k, 0.1 * k, 0.0, 0.0, weight))
            lines += ['%6d%18.10f' % row for row in enumerate(energies, start=1)]
    path = tmp_path / 'eigenvalues.dat'
    path.write_text('\n'.join(lines) + '\n')

    dos = parse_eigenvalues_file(str(path))

    for spin in (1, 2):
        energy, total = dos[spin]['energy'], dos[spin]['total']
        step = energy[1] - energy[0]
        assert dos[spin]['fermi_level'] == pytest.approx(fermi[spin] * HARTREE_TO_EV)
        for weight, energies in states[spin]:
            for value in energies:
                expected = (value - fermi[spin]) * HARTREE_TO_EV
                near = abs(energy - expected) < 0.1
                assert total[near].sum() * step == pytest.approx(weight)


def test_projected_dos_weighs_k_points(tmp_path):
    """The weights of the Si run, all equal in the file, are made unequal here."""
    from conquest_tools.io.bands import load_band_structure
    from conquest_tools.io.pdos import pdos_from_wavefunctions

    run = tmp_path / 'si'
    shutil.copytree(SI_CUBIC, run)
    lines, count = (run / 'eigenvalues.dat').read_text().splitlines(), 0
    for index, line in enumerate(lines):
        fields = line.split()
        if not line.startswith('#') and len(fields) == 5:
            count += 1
            lines[index] = ' '.join(fields[:4] + ['%.10f' % count])
    (run / 'eigenvalues.dat').write_text('\n'.join(lines) + '\n')
    weights = np.arange(1, count + 1) / (count * (count + 1) / 2)

    _, pdos = pdos_from_wavefunctions(str(run))

    bands = load_band_structure(str(run))
    of_atom = np.nan_to_num(bands.cube(0))[:, :, 0].sum(axis=2)
    expected = 2 * (weights[:, None] * of_atom).sum()
    equal = 2 * of_atom.sum() / count
    curve = pdos[1][1]
    states = curve['total'].sum() * (curve['energy'][1] - curve['energy'][0])
    assert abs(expected - equal) > 1e-3     # or this would test nothing
    assert states == pytest.approx(expected, abs=1e-6)
