import os
import shutil
import sys

import numpy as np
import pytest

from conquest_tools.io import bands as bands_io
from conquest_tools.units import BOHR_TO_ANGSTROM
from conquest_tools.io.bands import (
    BandStructure,
    BasisMap,
    build_kpath,
    build_species_orbitals,
    compute_projection_cube,
    find_wavefunction_files,
    label_kpoint,
    load_band_structure,
    read_structure,
    parse_eigenvalues,
    parse_kpoint_lines,
    parse_wavefunction_file,
    read_wavefunction_coefficients,
    _cartesian_from_fractional,
    _fractional_from_cartesian,
    kpoint_lines_block,
    lattice_point_group,
    reciprocal_vectors,
    special_points_for_cell,
)

# numpy.trapz is numpy.trapezoid from NumPy 2.0 on.
trapezoid = getattr(np, 'trapezoid', None) or np.trapz

SI_CUBIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic')

pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')


class FakeIon:
    def __init__(self, paos):
        self.paos = paos


def make_ion(*shells):
    """Build a stand-in for a parsed .ion file from (l, n, z, is_pol) tuples."""
    return FakeIon([{'l': l, 'n': n, 'z': z, 'is_pol': pol} for l, n, z, pol in shells])


# ----------------------------------------------------------------------
# Basis ordering
# ----------------------------------------------------------------------
def test_species_orbitals_follow_l_zeta_m_order():
    orbitals = build_species_orbitals(make_ion((0, 3, 1, 0), (1, 3, 1, 0), (2, 3, 1, 1)))

    assert len(orbitals) == 9
    assert [orbital.label for orbital in orbitals] == [
        's', 'py', 'pz', 'px', 'dxy', 'dyz', 'dz2', 'dxz', 'dx2-y2']
    assert [orbital.l for orbital in orbitals] == [0, 1, 1, 1, 2, 2, 2, 2, 2]
    assert [orbital.m for orbital in orbitals[1:4]] == [-1, 0, 1]


def test_zeta_index_follows_file_order_not_the_z_column():
    """CONQUEST numbers zetas by order of appearance within an l.

    The Ti-like ordering below lists 3s, 3p, 4s, 4s' ...; the two s shells
    share l=0 and therefore become zeta 1 and 2 even though the file calls them
    both z=1.
    """
    orbitals = build_species_orbitals(make_ion(
        (0, 3, 1, 0), (1, 3, 1, 0), (0, 4, 1, 0), (0, 4, 2, 0), (2, 3, 1, 0)))

    s_orbitals = [orbital for orbital in orbitals if orbital.l == 0]
    assert [orbital.zeta for orbital in s_orbitals] == [1, 2, 3]
    assert [orbital.n for orbital in s_orbitals] == [3, 4, 4]
    # l ascends across the whole list, so the p shell follows all three s ones.
    assert [orbital.l for orbital in orbitals[:5]] == [0, 0, 0, 1, 1]


def test_basis_map_masks_and_padding():
    basis = BasisMap(
        species_of_atom=['O', 'H', 'H'],
        orbitals_by_species={
            'O': build_species_orbitals(make_ion((0, 2, 1, 0), (1, 2, 1, 0))),
            'H': build_species_orbitals(make_ion((0, 1, 1, 0))),
        })

    assert basis.n_atoms == 3
    assert basis.n_orbitals == 4          # padded to the largest species
    assert basis.orbital_counts == [4, 1, 1]
    assert basis.valid_mask.sum() == 6    # 4 + 1 + 1 real basis functions
    assert basis.species == ['O', 'H']
    assert basis.angular_momenta() == ['s', 'p']

    assert basis.species_mask('H').sum() == 2
    assert basis.atom_mask(0).sum() == 4
    assert basis.orbital_mask('p').sum() == 3
    assert basis.orbital_mask('pz').sum() == 1
    assert basis.orbital_mask('s', species='H').sum() == 2
    assert basis.orbital_mask('s', atom_index=1).sum() == 1


# ----------------------------------------------------------------------
# Wavefunction files
# ----------------------------------------------------------------------
WF_RANK_ONE = """           2
           5 -0.10000000000000001
           1
        (1.0000000000000000,0.0000000000000000)
        (0.0000000000000000,0.0000000000000000)
           3
        (0.0000000000000000,0.5000000000000000)
        (0.0000000000000000,0.0000000000000000)
           6 -0.20000000000000001
           1
        (0.0000000000000000,0.0000000000000000)
        (1.0000000000000000,0.0000000000000000)
           3
        (0.0000000000000000,0.0000000000000000)
        (0.0000000000000000,1.0000000000000000)
           2
           5 -0.10000000000000001
           1
        (2.0000000000000000,0.0000000000000000)
        (0.0000000000000000,0.0000000000000000)
           3
        (0.0000000000000000,0.0000000000000000)
        (0.0000000000000000,0.0000000000000000)
"""

# A second rank holds the remaining atom, and only the bands that fell inside
# the energy window on that rank's k-points.
WF_RANK_TWO = """           1
           5 -0.10000000000000001
           2
        (0.0000000000000000,0.0000000000000000)
        (3.0000000000000000,0.0000000000000000)
           6 -0.20000000000000001
           2
        (1.0000000000000000,0.0000000000000000)
        (0.0000000000000000,0.0000000000000000)
           1
           5 -0.10000000000000001
           2
        (0.0000000000000000,0.0000000000000000)
        (0.0000000000000000,0.0000000000000000)
"""


def test_parse_wavefunction_file_splits_kpoints_and_bands(tmp_path):
    path = tmp_path / 'Process0000001WF.dat'
    path.write_text(WF_RANK_ONE)

    kpoints = parse_wavefunction_file(str(path))

    assert len(kpoints) == 2
    assert sorted(kpoints[0]) == [5, 6]
    assert sorted(kpoints[1]) == [5]      # band 6 left the window here

    eigenvalue, atoms = kpoints[0][5]
    assert eigenvalue == pytest.approx(-0.1)
    assert sorted(atoms) == [1, 3]
    assert atoms[1] == pytest.approx(np.array([1.0 + 0j, 0j]))
    assert atoms[3] == pytest.approx(np.array([0.5j, 0j]))


# ----------------------------------------------------------------------
# The bulk wavefunction reader against the line-by-line one
# ----------------------------------------------------------------------
def assert_same_wavefunctions(new, old):
    """Same k-points, bands and atoms in the same order, same numbers bit for bit."""
    assert len(new) == len(old)
    for new_bands, old_bands in zip(new, old):
        assert list(new_bands) == list(old_bands)
        for band in new_bands:
            (new_energy, new_atoms), (old_energy, old_atoms) = new_bands[band], old_bands[band]
            assert new_energy.hex() == old_energy.hex()
            assert list(new_atoms) == list(old_atoms)
            for atom in new_atoms:
                assert new_atoms[atom].dtype == old_atoms[atom].dtype
                assert new_atoms[atom].shape == old_atoms[atom].shape
                assert new_atoms[atom].tobytes() == old_atoms[atom].tobytes()


def read_in_bulk(path):
    with open(path, 'rb') as handle:
        return bands_io._parse_wavefunction_records(handle.read())


@pytest.fixture(params=['pyarrow', 'numpy'])
def converter(request, monkeypatch):
    """Convert the coefficients with Arrow, then as an installation without it."""
    if request.param == 'pyarrow':
        pytest.importorskip('pyarrow')
        # NumPy must not be what makes the result right.
        monkeypatch.setattr(np, 'loadtxt', None)
    else:
        monkeypatch.setitem(sys.modules, 'pyarrow', None)
    return request.param


@pytest.mark.parametrize('name', ['Process0000001WF.dat', 'ProcessSij0000001WF.dat'])
def test_bulk_reader_matches_the_line_reader_on_the_reference_run(name, converter):
    path = os.path.join(SI_CUBIC, name)

    assert_same_wavefunctions(read_in_bulk(path), bands_io._parse_wavefunction_lines(path))


def random_wavefunction_file(seed):
    """A file CONQUEST could write, with the liberties a compiler may take:
    D exponents, blank lines, CRLF line ends, no final newline, k-points with
    no band in the window and ranks with any number of atoms."""
    rng = np.random.RandomState(seed)

    def real():
        value = rng.standard_normal() * 10.0 ** rng.randint(-12, 4)
        text = repr(float(value)) if rng.rand() < 0.5 else '%.17E' % value
        if rng.rand() < 0.2:
            text = text.replace('E', 'D').replace('e', 'd')
        return text

    lines = []
    for _ in range(rng.randint(1, 5)):
        n_primary = rng.randint(1, 4)
        lines.append('%12d' % n_primary)
        for band in rng.choice(np.arange(1, 30), rng.randint(0, 4), replace=False):
            lines.append('%12d  %s     ' % (band, real()))
            for atom in rng.choice(np.arange(1, 9), n_primary, replace=False):
                lines.append('%12d' % atom)
                for _ in range(rng.randint(1, 20)):
                    lines.append('%s(%s,%s)' % (' ' * rng.randint(0, 12), real(), real()))
                if rng.rand() < 0.1:
                    lines.append('')
    end = '\r\n' if seed % 3 == 0 else '\n'
    return end.join(lines) + (end if seed % 2 else '')


@pytest.mark.parametrize('seed', range(40))
def test_bulk_reader_matches_the_line_reader_on_random_files(tmp_path, seed, converter):
    path = tmp_path / 'Process0000001WF.dat'
    path.write_bytes(random_wavefunction_file(seed).encode())

    assert_same_wavefunctions(read_in_bulk(str(path)),
                              bands_io._parse_wavefunction_lines(str(path)))


def test_regular_files_do_not_need_the_line_reader(tmp_path, monkeypatch, converter):
    def unexpected(filepath):
        raise AssertionError('the bulk reader gave up on %s' % filepath)
    monkeypatch.setattr(bands_io, '_parse_wavefunction_lines', unexpected)
    path = tmp_path / 'Process0000001WF.dat'

    # The last one as a compiler that pads its lines would write it.
    padded = WF_RANK_ONE.replace('\n', '   \n')
    for text in (WF_RANK_ONE, WF_RANK_TWO, random_wavefunction_file(1), '', padded):
        path.write_text(text)
        parse_wavefunction_file(str(path))
    for name in ('Process0000001WF.dat', 'ProcessSij0000001WF.dat'):
        parse_wavefunction_file(os.path.join(SI_CUBIC, name))


@pytest.mark.parametrize('text', [
    # Spaces inside the parentheses, which the line reader accepts too.
    '1\n 5 -0.1\n 1\n ( 1.0 , 2.0 )\n (3.0,4.0)\n',
    # A k-point with no band in the window, then one with a band.
    '2\n1\n 5 -0.1\n 1\n (1.0,2.0)\n',
    # An atom count of zero.
    '0\n 5 -0.1\n 6 -0.2\n',
])
def test_unusual_layouts_read_the_same_both_ways(tmp_path, text, converter):
    path = tmp_path / 'Process0000001WF.dat'
    path.write_text(text)

    assert_same_wavefunctions(read_in_bulk(str(path)),
                              bands_io._parse_wavefunction_lines(str(path)))


@pytest.mark.parametrize('text', [
    '1\n 5 -0.1\n 1\n (1.0,2.0) (3.0,4.0)\n',       # two coefficients on a line
    '1\n 5 -0.1\n 1\n (1.0,2.0)\n (3.0,\n',          # cut off in a coefficient
    '1\n 5 -0.1\n 1\n (1.0,2.0)\n (3.0,\n4.0)\n',    # a coefficient over two lines
    '1\n 5 -0.1\n 1\n (1.0,NaN)\n',                  # not a number
    '1\n 5 -0.1\n 1\n (1.0,2.0) 7\n',                # text next to a coefficient
    '1\n 5 -0.1\n 1.0\n (1.0,2.0)\n',                # an atom index that is not an integer
    '1\n 5 -0.1,\n 1\n (1.0 2.0)\n',                 # the comma on the wrong line
    '(1.0,2.0)\n',                                    # no atom count
    '2\n 5 -0.1\n 1\n (1.0,2.0)\n',                  # fewer atoms than announced
    '1\n 5 -0.1\n 1\n 7 (1.0,2.0)\n',                # text before a coefficient
    '1\n 5 -0.1\n 1\n (1 2,3)\n',                    # three numbers in a coefficient
    '1\n 5 -0.1\n 1\n (1.0,2.0,3.0)\n',
    '1\n 5 -0.1\n 1\n (1.0)\n',
    '1\n 5 -0.1)\n 1\n (1.0,2.0\n',                  # the parenthesis on the wrong line
    'not a wavefunction file\n',
])
def test_a_damaged_file_is_left_to_the_line_reader(tmp_path, text, converter):
    path = tmp_path / 'Process0000001WF.dat'
    path.write_text(text)

    # Whatever the line reader makes of it is what the caller gets.
    try:
        expected = bands_io._parse_wavefunction_lines(str(path))
    except Exception as error:
        with pytest.raises(type(error)) as raised:
            parse_wavefunction_file(str(path))
        assert str(raised.value) == str(error)
    else:
        assert_same_wavefunctions(parse_wavefunction_file(str(path)), expected)
        # Never a silent second reading of a damaged file.
        with pytest.raises(ValueError):
            read_in_bulk(str(path))


def test_read_wavefunction_coefficients_merges_mpi_ranks(tmp_path):
    (tmp_path / 'Process0000001WF.dat').write_text(WF_RANK_ONE)
    (tmp_path / 'Process0000002WF.dat').write_text(WF_RANK_TWO)

    merged = read_wavefunction_coefficients(str(tmp_path), 'Process')

    assert len(merged) == 2
    # Each rank contributed its own primary atoms to the same band.
    assert sorted(merged[0][5][1]) == [1, 2, 3]
    assert merged[0][5][1][2] == pytest.approx(np.array([0j, 3.0 + 0j]))


def test_find_wavefunction_files_keeps_the_stubs_apart(tmp_path):
    for name in ('Process0000001WF.dat', 'Process0000002WF.dat',
                 'ProcessSij0000001WF.dat', 'Process0000001WF1.dat'):
        (tmp_path / name).write_text('0\n')

    plain = find_wavefunction_files(str(tmp_path), 'Process')
    assert [os.path.basename(path) for path in plain] == [
        'Process0000001WF.dat', 'Process0000002WF.dat']

    scaled = find_wavefunction_files(str(tmp_path), 'ProcessSij')
    assert [os.path.basename(path) for path in scaled] == ['ProcessSij0000001WF.dat']

    spin_down = find_wavefunction_files(str(tmp_path), 'Process', spin=1)
    assert [os.path.basename(path) for path in spin_down] == ['Process0000001WF1.dat']


def test_projection_cube_uses_the_real_part_of_c_times_sc():
    basis = BasisMap(['H'], {'H': build_species_orbitals(make_ion((0, 1, 1, 0)))})

    coefficients = [{1: (0.0, {1: np.array([1.0 + 2.0j])})}]
    # S c is chosen so that conj(c) * (Sc) has a known real part.
    scaled = [{1: (0.0, {1: np.array([3.0 + 4.0j])})}]

    cube, bands = compute_projection_cube(coefficients, scaled, basis)

    assert bands == [1]
    assert cube.shape == (1, 1, 1, 1)
    # Re[(1 - 2i)(3 + 4i)] = 3 + 8 = 11
    assert cube[0, 0, 0, 0] == pytest.approx(11.0)


def test_projection_cube_marks_absent_bands_as_nan():
    basis = BasisMap(['H'], {'H': build_species_orbitals(make_ion((0, 1, 1, 0)))})
    value = np.array([1.0 + 0j])

    coefficients = [{1: (0.0, {1: value})}, {2: (0.0, {1: value})}]
    scaled = [{1: (0.0, {1: value})}, {2: (0.0, {1: value})}]

    cube, bands = compute_projection_cube(coefficients, scaled, basis)

    assert bands == [1, 2]
    assert cube[0, 0, 0, 0] == pytest.approx(1.0)
    assert np.isnan(cube[0, 1, 0, 0])     # band 2 was not written at k-point 0
    assert np.isnan(cube[1, 0, 0, 0])


# ----------------------------------------------------------------------
# Eigenvalues, k-path and labels
# ----------------------------------------------------------------------
EIGENVALUES = """#        3 eigenvalues      2 kpoints
# Ef:      -0.2000000000
# Format: nk kx ky kz weight, followed by eigenvalues
     1     0.00000     0.00000     0.00000     0.5000000000
     1     -0.5000000000
     2     -0.2000000000
     3      0.1000000000
     2     0.30000     0.00000     0.00000     0.5000000000
     1     -0.4000000000
     2     -0.1000000000
     3      0.2000000000
"""


def test_parse_eigenvalues_converts_kpoints_to_inverse_angstrom(tmp_path):
    path = tmp_path / 'eigenvalues.dat'
    path.write_text(EIGENVALUES)

    data = parse_eigenvalues(str(path))

    assert data['n_bands'] == 3
    assert data['n_kpoints'] == 2
    assert data['n_spins'] == 1
    assert data['fermi_level'] == pytest.approx([-0.2])
    # CONQUEST writes Cartesian k in inverse Bohr.
    assert data['kpoints_cartesian'][1, 0] == pytest.approx(0.3 / BOHR_TO_ANGSTROM)
    assert data['eigenvalues'].shape == (1, 2, 3)
    assert data['eigenvalues'][0, 1, 2] == pytest.approx(0.2)


def test_parse_eigenvalues_reads_both_spin_channels(tmp_path):
    spin_polarised = EIGENVALUES.replace(
        '# Ef:      -0.2000000000',
        '# Ef:      -0.2000000000     -0.1000000000')
    spin_polarised += """     1     0.00000     0.00000     0.00000     0.5000000000
     1     -0.6000000000
     2     -0.3000000000
     3      0.0000000000
     2     0.30000     0.00000     0.00000     0.5000000000
     1     -0.5000000000
     2     -0.2000000000
     3      0.1000000000
"""
    path = tmp_path / 'eigenvalues.dat'
    path.write_text(spin_polarised)

    data = parse_eigenvalues(str(path))

    assert data['n_spins'] == 2
    assert data['eigenvalues'].shape == (2, 2, 3)
    assert data['eigenvalues'][1, 0, 0] == pytest.approx(-0.6)


KPOINT_INPUT = """Diag.KspaceLines T
Diag.NumKptLines 2
Diag.NumKpts 3
%block Diag.KpointLines
0.0 0.0 0.0
0.5 0.0 0.0
0.5 0.0 0.0
0.5 0.5 0.0
%endblock
"""


def test_parse_kpoint_lines_drops_the_shared_corner(tmp_path):
    path = tmp_path / 'Conquest_input'
    path.write_text(KPOINT_INPUT)

    info = parse_kpoint_lines(str(path))

    # 2 lines x 3 points, minus one duplicated corner.
    assert len(info['kpoints_fractional']) == 5
    assert info['kpoints_fractional'][2] == pytest.approx([0.5, 0.0, 0.0])
    # The corner belongs to both segments so the drawn line stays connected.
    assert info['segments'] == [(0, 2), (2, 4)]
    assert info['breaks'] == []
    assert [label for _, label in info['tick_indices']] == ['$\\Gamma$', 'X', 'X', 'M']


def test_parse_kpoint_lines_records_a_discontinuous_path(tmp_path):
    path = tmp_path / 'Conquest_input'
    path.write_text(KPOINT_INPUT.replace(
        '0.5 0.0 0.0\n0.5 0.5 0.0', '0.5 0.5 0.5\n0.0 0.0 0.0'))

    info = parse_kpoint_lines(str(path))

    # Nothing is shared, so both lines keep all three of their points.
    assert len(info['kpoints_fractional']) == 6
    assert info['segments'] == [(0, 2), (3, 5)]
    assert info['breaks'] == [3]


def test_build_kpath_flattens_the_jump_at_a_break():
    kpoints = np.array([[0.0, 0, 0], [1.0, 0, 0], [5.0, 0, 0], [6.0, 0, 0]])

    joined = build_kpath(kpoints)
    broken = build_kpath(kpoints, breaks=[2])

    assert joined == pytest.approx([0.0, 1.0, 5.0, 6.0])
    # The 4 A^-1 jump between the two lines adds no path length.
    assert broken == pytest.approx([0.0, 1.0, 1.0, 2.0])


def test_label_kpoint_names_the_cubic_special_points():
    assert label_kpoint([0.0, 0.0, 0.0]) == '$\\Gamma$'
    assert label_kpoint([0.5, 0.0, 0.0]) == 'X'
    assert label_kpoint([0.5, 0.5, 0.0]) == 'M'
    assert label_kpoint([0.5, 0.5, 0.5]) == 'R'
    assert label_kpoint([0.25, 0.0, 0.0]) == '(0.25,0.00,0.00)'


# ----------------------------------------------------------------------
# Whole-directory load against the committed reference calculation
# ----------------------------------------------------------------------
@pytest.fixture(scope='module')
def silicon():
    return load_band_structure(SI_CUBIC)


def test_reference_calculation_dimensions(silicon):
    assert silicon.basis_map.n_atoms == 8
    assert silicon.basis_map.n_orbitals == 9
    assert silicon.basis_map.species == ['Si']
    assert silicon.n_kpoints == 17
    assert silicon.n_bands == 72
    assert silicon.n_spins == 1
    assert silicon.has_projections

    cube = silicon.cube(0)
    assert cube.shape == (17, len(silicon.projected_bands), 8, 9)


def test_reference_mulliken_weights_sum_to_one(silicon):
    totals = silicon.get_weights('total')

    finite = totals[np.isfinite(totals)]
    assert finite.size > 0
    assert np.abs(finite - 1.0).max() < 1e-9


def test_reference_states_outside_the_window_stay_nan(silicon):
    totals = silicon.get_weights('total')

    # CONQUEST only writes coefficients for bands inside IO.min/max_wf_E, so
    # some (k, band) pairs must have no data at all.
    assert np.isnan(totals).any()


def test_reference_angular_momenta_partition_the_total(silicon):
    totals = silicon.get_weights('total')
    partial = sum(silicon.get_weights('orbital', target=symbol)
                  for symbol in silicon.basis_map.angular_momenta())

    assert np.nanmax(np.abs(partial - totals)) < 1e-9


def test_reference_species_projection_equals_the_total(silicon):
    # A single-species cell means the species projection is the whole basis.
    assert np.allclose(silicon.get_weights('species', target='Si'),
                       silicon.get_weights('total'), equal_nan=True)


def test_reference_kpath_matches_the_cubic_brillouin_zone(silicon):
    # a = 10.36 Bohr, so Gamma-X is pi/a in inverse Angstrom.
    lattice_angstrom = 10.36 * BOHR_TO_ANGSTROM
    gamma_to_x = np.pi / lattice_angstrom

    start, end = silicon.segments[0]
    assert silicon.kpath[end] - silicon.kpath[start] == pytest.approx(gamma_to_x, rel=1e-4)
    assert [label for _, label in silicon.ticks] == [
        '$\\Gamma$', 'X', 'M', '$\\Gamma$', 'R']
    assert silicon.sources['kpath'] == '%block Diag.KpointLines'


def test_reference_top_contributions_are_named_and_normalised(silicon):
    # Pick a state that really has coefficients.
    totals = silicon.get_weights('total')
    kpoint, position = [int(index) for index in
                        np.argwhere(np.isfinite(totals))[0]]

    contributions = silicon.top_contributions(kpoint, position, count=3)

    assert len(contributions) == 3
    for label, fraction in contributions:
        assert label.startswith('Si')
        assert -1.0 <= fraction <= 1.0
    # Sorted by magnitude, largest first.
    magnitudes = [abs(fraction) for _, fraction in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_reference_partial_projections_stay_within_the_total(silicon):
    """No l-projection may exceed the state's total weight.

    Individual Mulliken weights can be very slightly negative, because the
    overlap term redistributes charge between neighbours, so only a small
    negative tolerance is allowed rather than exact positivity.
    """
    totals = silicon.get_weights('total')
    for symbol in silicon.basis_map.angular_momenta():
        partial = silicon.get_weights('orbital', target=symbol)
        assert np.nanmax(partial - totals) < 1e-9
        assert np.nanmin(partial) > -1e-3


def test_projection_completeness_sum_rule():
    """Summed over a complete band set, each basis function carries weight one.

    Built from an orthonormal basis (S = 1) whose eigenvectors are the unit
    vectors, so every reduction must return exactly the number of basis
    functions its mask selects.
    """
    basis = BasisMap(
        species_of_atom=['O', 'H'],
        orbitals_by_species={
            'O': build_species_orbitals(make_ion((0, 2, 1, 0), (1, 2, 1, 0))),
            'H': build_species_orbitals(make_ion((0, 1, 1, 0))),
        })

    n_basis = 5                       # O: s + 3 p, H: s
    layout = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]
    kpoint = {}
    for band, (atom, orbital) in enumerate(layout, start=1):
        vectors = {1: np.zeros(4, dtype=complex), 2: np.zeros(1, dtype=complex)}
        vectors[atom + 1][orbital] = 1.0
        kpoint[band] = (0.0, vectors)

    cube, bands = compute_projection_cube([kpoint], [kpoint], basis)
    assert bands == list(range(1, n_basis + 1))

    structure = BandStructure(
        energies=np.zeros((1, 1, n_basis)),
        fermi_level=[0.0],
        kpoints_cartesian=np.zeros((1, 3)),
        kpath=np.zeros(1),
        basis_map=basis,
        weights=cube[None],
        projected_bands=bands)

    assert structure.get_weights('total').sum() == pytest.approx(n_basis)
    assert structure.get_weights('species', target='O').sum() == pytest.approx(4)
    assert structure.get_weights('species', target='H').sum() == pytest.approx(1)
    assert structure.get_weights('orbital', target='s').sum() == pytest.approx(2)
    assert structure.get_weights('orbital', target='p').sum() == pytest.approx(3)
    assert structure.get_weights('orbital', target='pz').sum() == pytest.approx(1)
    assert structure.get_weights('atom', atom_id=1).sum() == pytest.approx(1)
    assert structure.get_weights(
        'atom_orbital', atom_id=0, orbital='px').sum() == pytest.approx(1)


def test_load_band_structure_without_eigenvalues(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_band_structure(str(tmp_path))


# ----------------------------------------------------------------------
# General cells: reciprocal metric, symmetry and path generation
# ----------------------------------------------------------------------
def hexagonal(a=3.16, c=20.0):
    return np.array([[a, 0.0, 0.0],
                     [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
                     [0.0, 0.0, c]])


def face_centred_cubic(a=5.43):
    return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def test_reciprocal_vectors_satisfy_the_defining_relation():
    for lattice in (np.diag([3.0, 4.0, 5.0]), hexagonal(), face_centred_cubic()):
        reciprocal = reciprocal_vectors(lattice)
        assert np.allclose(reciprocal.dot(lattice.T), 2.0 * np.pi * np.eye(3))


def test_orthorhombic_reciprocal_matches_conquests_own_formula():
    # Standard CONQUEST maps fractional k to Cartesian as k_i = 2 pi q_i / a_i.
    lattice = np.diag([3.0, 4.0, 5.0])
    fractional = np.array([[0.5, 0.25, 0.125]])

    cartesian = _cartesian_from_fractional(fractional, lattice)

    assert cartesian[0] == pytest.approx(
        [2 * np.pi * 0.5 / 3.0, 2 * np.pi * 0.25 / 4.0, 2 * np.pi * 0.125 / 5.0])


def test_fractional_and_cartesian_round_trip_for_a_general_cell():
    lattice = hexagonal()
    fractional = np.array([[0.0, 0.0, 0.0], [1 / 3.0, 1 / 3.0, 0.0], [0.5, 0.0, 0.25]])

    cartesian = _cartesian_from_fractional(fractional, lattice)

    assert _fractional_from_cartesian(cartesian, lattice) == pytest.approx(fractional)


def test_hexagonal_kpath_lengths_are_the_textbook_ones():
    # For a hexagonal cell, |Gamma-M| = 2 pi / (a sqrt 3) and |Gamma-K| is
    # twice |M-K|, so Gamma-M-K-Gamma has known segment lengths.
    a = 3.16
    lattice = hexagonal(a)
    fractional = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1 / 3.0, 1 / 3.0, 0.0]])
    cartesian = _cartesian_from_fractional(fractional, lattice)

    gamma_to_m = np.linalg.norm(cartesian[1] - cartesian[0])
    gamma_to_k = np.linalg.norm(cartesian[2] - cartesian[0])

    assert gamma_to_m == pytest.approx(2 * np.pi / (a * np.sqrt(3.0)))
    assert gamma_to_k == pytest.approx(4 * np.pi / (3.0 * a))


def test_lattice_point_group_orders():
    assert len(lattice_point_group(np.eye(3) * 5.0)) == 48       # cubic, m-3m
    assert len(lattice_point_group(hexagonal())) == 24           # hexagonal, 6/mmm
    assert len(lattice_point_group(face_centred_cubic())) == 48  # fcc, m-3m
    assert len(lattice_point_group(np.diag([3.0, 4.0, 5.0]))) == 8   # orthorhombic, mmm


def test_special_points_of_a_hexagonal_cell():
    points, source = special_points_for_cell(hexagonal())

    assert source is not None
    assert set(points) >= {'$\\Gamma$', 'M', 'K', 'A'}
    assert points['K'] == pytest.approx([1 / 3.0, 1 / 3.0, 0.0], abs=1e-4)
    assert points['M'] == pytest.approx([0.5, 0.0, 0.0], abs=1e-4)


def test_special_points_of_an_fcc_cell():
    points, _ = special_points_for_cell(face_centred_cubic())

    assert set(points) >= {'$\\Gamma$', 'X', 'L', 'W', 'K', 'U'}
    assert points['L'] == pytest.approx([0.5, 0.5, 0.5], abs=1e-4)


def test_label_kpoint_prefers_the_coordinates_as_written():
    # U and K are symmetry-equivalent in an fcc cell, but a path that names U
    # should keep saying U.
    points, _ = special_points_for_cell(face_centred_cubic())
    operations = lattice_point_group(face_centred_cubic())

    assert label_kpoint(points['U'], points, operations) == 'U'
    assert label_kpoint(points['K'], points, operations) == 'K'


def test_label_kpoint_falls_back_to_a_symmetry_equivalent_setting():
    # ASE's simple-cubic X is (0, 1/2, 0); a path written as (1/2, 0, 0) is the
    # same point under a rotation of the cubic point group.
    points, _ = special_points_for_cell(np.eye(3) * 5.0)
    operations = lattice_point_group(np.eye(3) * 5.0)

    assert label_kpoint([0.5, 0.0, 0.0], points, operations) == 'X'
    assert label_kpoint([0.3, 0.1, 0.0], points, operations) == '(0.30,0.10,0.00)'


def test_kpoint_lines_block_counts_shared_corners():
    info = kpoint_lines_block(hexagonal(), 'GMKG', points_per_line=11)

    assert info['n_lines'] == 3
    # Three lines of 11 points share two corners, so CONQUEST emits 31.
    assert info['n_kpoints'] == 31
    assert info['block'].startswith('%block Diag.KpointLines')
    assert info['block'].rstrip().endswith('%endblock')
    assert info['block'].count('\n') == 7          # header, six points, endblock


def test_kpoint_lines_block_handles_a_discontinuous_path():
    info = kpoint_lines_block(face_centred_cubic(), 'GX,LG', points_per_line=5)

    # Two of the three joins are shared; the comma is a jump, so nothing is
    # removed there.
    assert info['n_lines'] == 2
    assert info['n_kpoints'] == 10


def test_kpoint_lines_block_rejects_an_unknown_point():
    with pytest.raises(ValueError):
        kpoint_lines_block(hexagonal(), 'GQ', points_per_line=5)


def test_kpoint_lines_round_trip_through_parse_kpoint_lines(tmp_path):
    lattice = hexagonal()
    info = kpoint_lines_block(lattice, 'GMKG', points_per_line=7)

    path = tmp_path / 'Conquest_input'
    path.write_text('Diag.KspaceLines T\nDiag.NumKptLines %d\nDiag.NumKpts %d\n%s\n'
                    % (info['n_lines'], info['points_per_line'], info['block']))

    points, _ = special_points_for_cell(lattice)
    operations = lattice_point_group(lattice)
    parsed = parse_kpoint_lines(str(path), points, operations)

    assert len(parsed['kpoints_fractional']) == info['n_kpoints']
    assert [label for _, label in parsed['tick_indices']] == [
        '$\\Gamma$', 'M', 'M', 'K', 'K', '$\\Gamma$']


def test_projections_are_invariant_within_a_degenerate_multiplet():
    """A shell sum survives an arbitrary rotation of degenerate eigenvectors.

    This is what makes ``get_weights(mode='orbital')`` trustworthy and an
    individual ``px`` weight of a degenerate band not: the eigensolver's choice
    of basis inside the multiplet is arbitrary.
    """
    basis = BasisMap(['C'], {'C': build_species_orbitals(make_ion((0, 2, 1, 0),
                                                                  (1, 2, 1, 0)))})

    # Two degenerate states spanning px and py (basis indices 3 and 1).
    first = np.zeros(4, dtype=complex)
    second = np.zeros(4, dtype=complex)
    first[3] = 1.0
    second[1] = 1.0

    def cube_for(vectors):
        kpoint = {index + 1: (0.0, {1: vector}) for index, vector in enumerate(vectors)}
        cube, bands = compute_projection_cube([kpoint], [kpoint], basis)
        return BandStructure(
            energies=np.zeros((1, 1, len(vectors))), fermi_level=[0.0],
            kpoints_cartesian=np.zeros((1, 3)), kpath=np.zeros(1),
            basis_map=basis, weights=cube[None], projected_bands=bands)

    angle = 0.7
    rotated = [np.cos(angle) * first + np.sin(angle) * second,
               -np.sin(angle) * first + np.cos(angle) * second]

    plain = cube_for([first, second])
    turned = cube_for(rotated)

    # The p shell is unchanged by the rotation ...
    assert plain.get_weights('orbital', target='p').sum() == pytest.approx(
        turned.get_weights('orbital', target='p').sum())
    # ... but the individual px weights of the two states are not.
    assert not np.allclose(plain.get_weights('orbital', target='px'),
                           turned.get_weights('orbital', target='px'))


# ----------------------------------------------------------------------
# Aggregating a state into the groups a tooltip reports
# ----------------------------------------------------------------------
def test_group_keys_never_separate_zetas():
    basis = BasisMap(['Mo'], {'Mo': build_species_orbitals(
        make_ion((0, 5, 1, 0), (2, 4, 1, 0), (2, 4, 2, 0)))})

    keys = basis.group_keys('atom_orbital')

    # The two 4d zetas share one group; the zeta index is not in the name.
    labels = [key for key in keys[0] if key is not None]
    assert labels.count('Mo1 4dz2') == 2
    assert not any('ζ' in label for label in labels)
    assert set(labels) == {'Mo1 5s', 'Mo1 4dxy', 'Mo1 4dyz', 'Mo1 4dz2',
                           'Mo1 4dxz', 'Mo1 4dx2-y2'}


def test_group_keys_for_each_grouping():
    basis = BasisMap(['O', 'H'], {
        'O': build_species_orbitals(make_ion((0, 2, 1, 0), (1, 2, 1, 0))),
        'H': build_species_orbitals(make_ion((0, 1, 1, 0))),
    })

    def present(grouping):
        keys = basis.group_keys(grouping)
        return sorted({key for key in keys.ravel() if key is not None})

    assert present('species') == ['H', 'O']
    assert present('angular_momentum') == ['p', 's']
    assert present('species_angular_momentum') == ['H s', 'O p', 'O s']
    assert present('atom') == ['H2', 'O1']
    assert present('atom_orbital') == ['H2 1s', 'O1 2px', 'O1 2py', 'O1 2pz', 'O1 2s']

    with pytest.raises(ValueError):
        basis.group_keys('nonsense')


def test_top_contributions_sum_over_zeta():
    """Zeta components of one shell must be reported together.

    Their individual Mulliken weights cancel heavily -- a real state in the
    MoS2 example splits 115 percent against -39 percent between the two 4d
    zetas -- so only the sum says anything about the state.
    """
    basis = BasisMap(['Mo'], {'Mo': build_species_orbitals(
        make_ion((2, 4, 1, 0), (2, 4, 2, 0)))})

    # Weight +1.2 on the first dz2 zeta and -0.4 on the second, plus 0.2
    # elsewhere, so the shell carries 0.8 of a total of 1.0.
    plane = np.zeros((1, 10))
    plane[0, basis.orbitals_by_species['Mo'][2].index] = 1.2      # dz2, zeta 1
    plane[0, basis.orbitals_by_species['Mo'][7].index] = -0.4     # dz2, zeta 2
    plane[0, basis.orbitals_by_species['Mo'][0].index] = 0.2      # dxy, zeta 1

    structure = BandStructure(
        energies=np.zeros((1, 1, 1)), fermi_level=[0.0],
        kpoints_cartesian=np.zeros((1, 3)), kpath=np.zeros(1),
        basis_map=basis, weights=plane[None, None, None], projected_bands=[1])

    contributions = structure.top_contributions(0, 0, count=None,
                                                grouping='atom_orbital')

    assert dict(contributions) == pytest.approx({'Mo1 4dz2': 0.8, 'Mo1 4dxy': 0.2})


def test_top_contributions_are_sorted_by_magnitude_and_grouped(silicon):
    for grouping in BasisMap.GROUPINGS:
        contributions = silicon.top_contributions(0, 4, count=None, grouping=grouping)
        assert contributions
        magnitudes = [abs(fraction) for _, fraction in contributions]
        assert magnitudes == sorted(magnitudes, reverse=True)

        # Every grouping partitions the same state, so with nothing filtered
        # out the fractions add to one.
        whole = silicon.top_contributions(0, 4, count=None, grouping=grouping,
                                          minimum=0.0)
        assert sum(fraction for _, fraction in whole) == pytest.approx(1.0)


def test_top_contributions_drop_negligible_groups(silicon):
    everything = silicon.top_contributions(0, 4, count=None,
                                           grouping='atom_orbital', minimum=0.0)
    filtered = silicon.top_contributions(0, 4, count=None, grouping='atom_orbital')

    assert len(filtered) < len(everything)
    assert all(abs(fraction) > 5e-4 for _, fraction in filtered)


# ----------------------------------------------------------------------
# Density of states computed from the projection cube
# ----------------------------------------------------------------------
def test_density_of_states_integrates_to_the_band_count(silicon):
    grid, curves = silicon.density_of_states(sigma=0.05, n_points=4001)

    # Every band contributes one state per k-point and spin, and the k-point
    # weights are normalised, so the total of this unpolarised run integrates
    # to twice the number of bands, as PostProcessCQ's DOS.dat does.
    assert silicon.spin_degeneracy == 2.0
    assert trapezoid(curves['Total'], grid) == pytest.approx(2 * silicon.n_bands, rel=1e-3)
    assert list(curves) == ['Total']


def test_density_of_states_groups_match_the_projections(silicon):
    grid, curves = silicon.density_of_states(sigma=0.05, n_points=4001,
                                             grouping='angular_momentum')

    assert 'Total' in curves
    assert set(curves) - {'Total'} <= {'s', 'p', 'd'}

    # Inside the wavefunction window the decomposition is complete, so the
    # groups add up to the total.  The reference calculation used a narrow
    # +/- 0.06 Ha window, so stay well inside it.
    window = (grid > -1.5) & (grid < 1.5)
    projected = sum(curve for name, curve in curves.items() if name != 'Total')
    assert trapezoid(projected[window], grid[window]) == pytest.approx(
        trapezoid(curves['Total'][window], grid[window]), rel=1e-3)


def test_density_of_states_honours_an_explicit_grid(silicon):
    grid = np.linspace(-5.0, 5.0, 101)

    returned, curves = silicon.density_of_states(energies=grid, sigma=0.1)

    assert returned is grid or np.array_equal(returned, grid)
    assert curves['Total'].shape == grid.shape


def test_kpoint_weights_are_normalised(silicon):
    assert silicon.kpoint_weights.sum() == pytest.approx(1.0)
    assert len(silicon.kpoint_weights) == silicon.n_kpoints


def test_a_band_path_is_not_a_brillouin_zone_sample(silicon):
    # The reference calculation runs along Diag.KpointLines, so its k-points
    # carry equal weights but do not sample the zone.
    assert silicon.is_brillouin_zone_sample() is False


def test_a_mesh_is_a_brillouin_zone_sample():
    basis = BasisMap(['H'], {'H': build_species_orbitals(make_ion((0, 1, 1, 0)))})
    structure = BandStructure(
        energies=np.zeros((1, 8, 1)), fermi_level=[0.0],
        kpoints_cartesian=np.random.RandomState(0).rand(8, 3),
        kpath=np.arange(8.0), basis_map=basis,
        kpoint_weights=np.full(8, 0.125), kpath_kind='mesh')

    assert structure.is_brillouin_zone_sample() is True
    assert structure.is_kpoint_path is False
    assert structure.kpath_label == 'k-point index'


def test_monkhorst_pack_runs_are_indexed_not_pathed(tmp_path):
    """A mesh has no path, so it must not get a cumulative k-distance."""
    from conquest_tools.io.bands import uses_monkhorst_pack

    (tmp_path / 'Conquest_input').write_text('Diag.MPMesh T\nDiag.MPMeshX 4\n')
    assert uses_monkhorst_pack(str(tmp_path / 'Conquest_input')) is True

    (tmp_path / 'Conquest_input').write_text('Diag.KspaceLines T\n')
    assert uses_monkhorst_pack(str(tmp_path / 'Conquest_input')) is False

    assert uses_monkhorst_pack(str(tmp_path / 'absent')) is False


def test_reference_band_path_is_a_path(silicon):
    assert silicon.kpath_kind == 'lines'
    assert silicon.is_kpoint_path is True
    assert silicon.kpath_label.startswith('k-path')
    # A path is not a Brillouin-zone average.
    assert silicon.is_brillouin_zone_sample() is False


def write_mesh_calculation(directory, n_kpoints=8, n_bands=2):
    """A minimal Monkhorst-Pack calculation: no k-point path anywhere."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'Conquest_input').write_text(
        'IO.Coordinates coords.dat\n'
        'Diag.MPMesh T\nDiag.MPMeshX 2\nDiag.MPMeshY 2\nDiag.MPMeshZ 2\n'
        '%block ChemicalSpeciesLabel\n 1 28.086 Si\n%endblock\n')
    (directory / 'coords.dat').write_text(
        '10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1 T T T\n')

    # Points scattered through the zone, deliberately not on a line.
    rng = np.random.RandomState(3)
    lines = ['#  %7d eigenvalues %6d kpoints' % (n_bands, n_kpoints),
             '# Ef:      -0.2000000000',
             '# Format: nk kx ky kz weight, followed by eigenvalues']
    for kpoint in range(n_kpoints):
        kx, ky, kz = rng.rand(3) * 0.6
        lines.append('%6d%12.5f%12.5f%12.5f%17.10f'
                     % (kpoint + 1, kx, ky, kz, 1.0 / n_kpoints))
        for band in range(n_bands):
            lines.append('%6d%18.10f' % (band + 1, -0.3 + 0.2 * band))
    (directory / 'eigenvalues.dat').write_text('\n'.join(lines) + '\n')


def test_a_mesh_calculation_is_indexed_and_unlabelled(tmp_path):
    directory = tmp_path / 'mesh'
    write_mesh_calculation(directory)

    bands = load_band_structure(str(directory))

    assert bands.kpath_kind == 'mesh'
    assert bands.is_kpoint_path is False
    assert bands.kpath_label == 'k-point index'
    # The x coordinate is the index, not a distance through the zone.
    assert bands.kpath == pytest.approx(np.arange(bands.n_kpoints, dtype=float))
    # No high-symmetry labels are invented for scattered mesh points.
    assert bands.ticks == []
    # One segment, so nothing tries to draw separate lines.
    assert bands.segments == [(0, bands.n_kpoints - 1)]
    assert 'Monkhorst-Pack' in bands.sources['kpath']
    # A mesh does average over the zone, so its DOS is meaningful.
    assert bands.is_brillouin_zone_sample() is True


def test_a_mesh_still_yields_a_density_of_states(tmp_path):
    directory = tmp_path / 'mesh'
    write_mesh_calculation(directory, n_kpoints=8, n_bands=2)

    bands = load_band_structure(str(directory))
    grid, curves = bands.density_of_states(sigma=0.1, n_points=801)

    # Two bands, each contributing two states (both spins) per k-point.
    assert trapezoid(curves['Total'], grid) == pytest.approx(4.0, rel=1e-3)


# ----------------------------------------------------------------------
# The energy grid of the density of states follows the broadening
# ----------------------------------------------------------------------
@pytest.fixture
def wide_mesh(tmp_path):
    """Forty flat bands 5.4 eV apart: 212 eV of eigenvalues, like a run that
    keeps its semicore states and a tall conduction band."""
    directory = tmp_path / 'wide'
    write_mesh_calculation(directory, n_kpoints=8, n_bands=40)
    return load_band_structure(str(directory))


def test_default_dos_grid_resolves_the_broadening(wide_mesh):
    grid, curves = wide_mesh.density_of_states()

    # A quarter of the default 0.05 eV, however far apart the bands are.
    assert grid[1] - grid[0] <= 0.05 / 4 + 1e-12
    assert trapezoid(curves['Total'], grid) == pytest.approx(80.0, rel=1e-6)


@pytest.mark.parametrize('sigma', [0.01, 0.05, 0.1])
def test_dos_window_holds_the_states_inside_it(wide_mesh, sigma):
    grid, curves = wide_mesh.density_of_states(sigma=sigma, window=(-5.0, 5.0))

    # The window, a margin of six sigma, and four points per sigma.
    assert grid[0] == pytest.approx(-5.0 - 6 * sigma)
    assert grid[-1] == pytest.approx(5.0 + 6 * sigma)
    assert grid[1] - grid[0] <= sigma / 4 + 1e-12
    # Of the forty bands, the two at -2.72 and +2.72 eV, two states each.
    assert trapezoid(curves['Total'], grid) == pytest.approx(4.0, rel=1e-6)
    below = grid < 0.0
    assert trapezoid(curves['Total'][below], grid[below]) == pytest.approx(2.0, rel=1e-6)


def test_capped_dos_grid_broadens_to_its_spacing(wide_mesh):
    grid, curves = wide_mesh.density_of_states(sigma=0.01, max_points=501)

    # 0.4 eV between points: Gaussians of 0.01 eV would fall between them.
    assert grid.size == 501
    assert grid[1] - grid[0] > 0.3
    assert trapezoid(curves['Total'], grid) == pytest.approx(80.0, rel=1e-6)


def test_forced_point_count_keeps_the_broadening(wide_mesh):
    grid, curves = wide_mesh.density_of_states(sigma=0.5, n_points=301,
                                               window=(-5.0, 5.0))

    assert grid.size == 301
    assert np.max(curves['Total']) == pytest.approx(2.0 / (0.5 * np.sqrt(2 * np.pi)),
                                                    rel=1e-3)


def test_uneven_dos_grid_matches_the_even_one(wide_mesh):
    even = np.linspace(-5.0, 5.0, 2001)
    uneven = np.delete(even, 1000)

    _, on_even = wide_mesh.density_of_states(energies=even, sigma=0.05)
    _, on_uneven = wide_mesh.density_of_states(energies=uneven, sigma=0.05)

    # The even grid drops each Gaussian beyond six sigma, 1.5e-8 of its height.
    assert np.delete(on_even['Total'], 1000) == pytest.approx(on_uneven['Total'], abs=1e-6)


def test_dos_refuses_a_broadening_of_zero(wide_mesh):
    with pytest.raises(ValueError, match='broadening'):
        wide_mesh.density_of_states(sigma=0.0)


def test_kpoint_lines_block_reads_labels_of_two_characters():
    """ASE names points such as X1; a path was split into single letters."""
    lattice = np.array([[5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [-1.5, 0.0, 7.0]])  # monoclinic
    info = kpoint_lines_block(lattice, points_per_line=5)

    assert any(len(label) > 1 for label in info['special_points'])
    assert any(character.isdigit() for character in info['path'])
    assert info['block'].count('\n') == 2 * info['n_lines'] + 1


# ----------------------------------------------------------------------
# Data that do not fit together are refused, not filled in
# ----------------------------------------------------------------------
@pytest.mark.parametrize('change', [
    ('     2     -0.2000000000', '     3     -0.2000000000'),
    ('     2     0.30000', '     1     0.30000'),
])
def test_eigenvalues_out_of_order_are_refused(tmp_path, change):
    assert change[0] in EIGENVALUES
    path = tmp_path / 'eigenvalues.dat'
    path.write_text(EIGENVALUES.replace(*change, 1))
    assert parse_eigenvalues(str(path)) is None


def test_the_kpoints_of_both_spins_must_agree(tmp_path):
    header = EIGENVALUES.replace('-0.2000000000', '-0.2000000000     -0.1000000000', 1)
    block = EIGENVALUES.split('eigenvalues\n', 1)[1]
    path = tmp_path / 'eigenvalues.dat'
    path.write_text(header + block)
    assert parse_eigenvalues(str(path))['n_spins'] == 2
    path.write_text(header + block.replace('0.30000', '0.40000'))
    assert parse_eigenvalues(str(path)) is None


@pytest.mark.parametrize('damage', ['short Process', 'short ProcessSij', 'both short',
                                    'no atom', 'no state'])
def test_an_incomplete_state_is_not_projected(damage):
    """The weights of what is there would not add up to one."""
    basis = BasisMap(['O', 'O'], {'O': build_species_orbitals(make_ion((0, 2, 1, 0),
                                                                       (1, 2, 1, 0)))})
    def state():
        return {1: (0.0, {1: np.ones(4, complex), 2: np.ones(4, complex)})}
    coefficients, scaled = state(), state()
    assert compute_projection_cube([coefficients], [scaled], basis)[0].sum() == 8
    if damage in ('short Process', 'both short'):
        coefficients[1][1][2] = np.ones(3, complex)
    if damage in ('short ProcessSij', 'both short'):
        scaled[1][1][2] = np.ones(3, complex)
    if damage == 'no atom':
        del coefficients[1][1][2], scaled[1][1][2]
    if damage == 'no state':
        del scaled[1]
    with pytest.raises(ValueError):
        compute_projection_cube([coefficients], [scaled], basis)


def test_a_missing_ion_file_is_named_and_the_bands_still_load(tmp_path):
    for name in os.listdir(SI_CUBIC):
        if name not in ('Si.ion', 'README.md'):
            shutil.copy(os.path.join(SI_CUBIC, name), tmp_path / name)
    bands = load_band_structure(str(tmp_path))
    assert bands.n_bands == 72 and not bands.has_projections
    assert 'ion file of Si' in bands.projection_error


def test_a_corner_is_shared_only_as_closely_as_conquest_asks(tmp_path):
    """Each component within 1e-8 (RD_ERR); a relative tolerance is wider."""
    path = tmp_path / 'Conquest_input'
    path.write_text(KPOINT_INPUT.replace('0.5 0.0 0.0\n0.5 0.5', '0.500001D0 0.0 0.0\n0.5 0.5'))
    assert len(parse_kpoint_lines(str(path))['kpoints_fractional']) == 6
    path.write_text(KPOINT_INPUT)
    assert len(parse_kpoint_lines(str(path))['kpoints_fractional']) == 5


def test_a_path_of_two_points_is_still_a_path(silicon):
    path = BandStructure(
        energies=np.zeros((1, 2, 1)), fermi_level=[0.0],
        kpoints_cartesian=np.zeros((2, 3)), kpath=np.arange(2.0), basis_map=silicon.basis_map,
        kpath_kind='lines', sources={'kpath': '%block Diag.KpointLines'})
    assert not path.is_brillouin_zone_sample()


@pytest.fixture
def run(tmp_path):
    """A copy of the silicon run, to damage."""
    for name in os.listdir(SI_CUBIC):
        shutil.copy(os.path.join(SI_CUBIC, name), tmp_path)
    return tmp_path


def _records(path):
    """The k-points of a wavefunction file of one rank: each opens with the atom count."""
    lines = path.read_text().splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines)
              if len(line.split()) == 1 and '(' not in line
              and (i + 1 < len(lines) and len(lines[i + 1].split()) == 2)]
    return [lines[a:b] for a, b in zip(starts, [*starts[1:], len(lines)])]


def test_wavefunctions_of_other_kpoints_are_refused(run):
    """The bands and the atoms are the same; the energies are not."""
    path = run / 'ProcessSij0000001WF.dat'
    records = _records(path)
    records[0], records[1] = records[1], records[0]
    path.write_text(''.join(line for record in records for line in record))
    bands = load_band_structure(str(run))
    assert not bands.has_projections
    assert 'different runs' in bands.projection_error


@pytest.mark.parametrize('damage, reason', [
    ('cut wavefunctions', 'ends inside band'),
    ('no ProcessSij', 'no ProcessSij'),
    ('cut ion file', 'Si.ion is not a complete ion file'),
])
def test_the_bands_do_not_need_the_projections(run, damage, reason):
    if damage == 'cut wavefunctions':
        for stub in ('Process', 'ProcessSij'):
            (run / f'{stub}0000001WF.dat').write_text('     8\n     1   0.000000\n')
    elif damage == 'no ProcessSij':
        (run / 'ProcessSij0000001WF.dat').unlink()
    else:
        text = (run / 'Si.ion').read_text()
        (run / 'Si.ion').write_text(text[:len(text) // 2])
    bands = load_band_structure(str(run))
    assert bands.n_bands == 72 and not bands.has_projections
    assert reason in bands.projection_error


def test_a_relaxed_run_without_species_labels_still_has_its_cell(run):
    (run / 'coords.dat').rename(run / 'coord_next.dat')
    (run / 'Conquest_input').write_text('AtomMove.TypeOfRun cg\n')
    lattice, positions, numbers = read_structure(str(run))
    assert lattice.shape == (3, 3) and positions is None and numbers is None


def test_a_short_band_path_listed_by_the_calculator_is_no_zone_sample(tmp_path):
    """Two points of a path were taken for a sample of the zone."""
    from ase.build import bulk
    from conquest_tools.io.ase_io import write_kpoints

    atoms = bulk('Si', cubic=True)
    (tmp_path / 'Conquest_input').write_text(
        write_kpoints(atoms, {'path': 'GX', 'npoints': 2}))
    lines = ['#        2 eigenvalues      2 kpoints', '# Ef:      -0.1800000000',
             '# Format: nk kx ky kz weight, followed by eigenvalues']
    for k, x in enumerate((0.0, 0.57818), 1):
        lines.append(f'{k:6d}{x:12.5f}{0.0:12.5f}{0.0:12.5f}{0.5:17.10f}')
        lines += [f'{b:6d}{e:18.10f}' for b, e in ((1, -0.3), (2, -0.1))]
    (tmp_path / 'eigenvalues.dat').write_text('\n'.join(lines) + '\n')
    bands = load_band_structure(str(tmp_path))
    assert not bands.is_brillouin_zone_sample()


@pytest.mark.parametrize('from_files', [False, True])
def test_the_ion_file_is_the_one_conquest_reads(tmp_path, from_files):
    """The fourth field counts only with General.PAOFromFiles T, and then alone."""
    for name in os.listdir(SI_CUBIC):
        shutil.copy(os.path.join(SI_CUBIC, name), tmp_path)
    path = tmp_path / 'Conquest_input'
    text = path.read_text().replace(' 1 28.086 Si\n', ' 1 28.086 Si missing.ion\n')
    path.write_text(text + ('General.PAOFromFiles T\n' if from_files else ''))
    # Without the flag CONQUEST reads Si.ion, which is there; with it, the
    # missing file, and Si.ion must not stand in for it.
    assert load_band_structure(str(tmp_path)).has_projections is not from_files
