"""Cartesian vs. fractional interpretation of CONQUEST coordinate files.

``IO.FractionalAtomicCoords`` (default T) decides how CONQUEST reads the
coordinate columns; with F they are Cartesian in Bohr.  Nothing in the
coordinate file records the choice, so the parser has to read the input file.
"""
import shutil
import textwrap

import numpy as np
import pytest

from conquest_tools.io.bands import read_structure
from conquest_tools.io.structure import (
    parse_structure_file, read_cell_and_positions, read_species_mapping,
)

BOHR_TO_ANG = 0.529177210903
# 5.43 Angstrom cubic silicon cell, written the way CONQUEST does, in Bohr.
CELL_BOHR = 5.43 / BOHR_TO_ANG
FRACTIONAL = [(0.0, 0.0, 0.0), (0.25, 0.25, 0.25)]


def _write_case(tmp_path, fractional_flag):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'Conquest_input').write_text(textwrap.dedent(f"""\
        IO.Coordinates coords.dat
        IO.FractionalAtomicCoords {fractional_flag}
        %block ChemicalSpeciesLabel
        1  28.0855  Si
        %endblock ChemicalSpeciesLabel
        """))

    rows = []
    for x, y, z in FRACTIONAL:
        if fractional_flag.strip('.').upper() in ('F', 'FALSE'):
            x, y, z = x * CELL_BOHR, y * CELL_BOHR, z * CELL_BOHR
        rows.append(f"{x:.12f} {y:.12f} {z:.12f} 1")

    (tmp_path / 'coords.dat').write_text(
        f"{CELL_BOHR:.12f} 0.0 0.0\n0.0 {CELL_BOHR:.12f} 0.0\n0.0 0.0 {CELL_BOHR:.12f}\n"
        f"{len(rows)}\n" + "\n".join(rows) + "\n"
    )
    return tmp_path


def test_coordinates_are_fractional_without_an_input_file(tmp_path):
    _write_case(tmp_path, 'T')
    (tmp_path / 'Conquest_input').unlink()
    data = parse_structure_file(str(tmp_path / 'coords.dat'))
    assert data['coordinates_are_fractional'] is True
    assert data['coordinate_units'] == 'bohr'


def test_cartesian_flag_is_reported_by_the_parser(tmp_path):
    _write_case(tmp_path, 'F')
    data = parse_structure_file(str(tmp_path / 'coords.dat'))
    assert data['coordinates_are_fractional'] is False


def test_cartesian_and_fractional_files_describe_the_same_crystal(tmp_path):
    fractional_dir = _write_case(tmp_path / 'frac', 'T')
    cartesian_dir = _write_case(tmp_path / 'cart', 'F')

    _, positions_fractional, numbers_fractional = read_structure(str(fractional_dir))
    _, positions_cartesian, numbers_cartesian = read_structure(str(cartesian_dir))

    assert numbers_fractional == numbers_cartesian == [14, 14]
    assert np.allclose(positions_fractional, FRACTIONAL)
    # Without the Bohr->Angstrom conversion these came out ~10x too large and
    # spglib/seekpath saw a different crystal.
    assert np.allclose(positions_cartesian, FRACTIONAL)


def test_a_missing_file_is_an_error_and_not_an_empty_structure(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_structure_file(tmp_path / 'coords.dat')


def test_a_path_object_is_accepted(tmp_path):
    _write_case(tmp_path, 'T')
    assert len(parse_structure_file(tmp_path / 'coords.dat')['atoms']) == 2


@pytest.mark.parametrize('flag', ['T', 'F'])
@pytest.mark.parametrize('units, scale', [('Bohr', 1.0), ('Ang', BOHR_TO_ANG), ('a0', 1.0)])
def test_lengths_are_in_the_units_of_the_input(tmp_path, flag, units, scale):
    """General.DistanceUnits applies to the cell and to Cartesian columns."""
    _write_case(tmp_path, flag)
    lines = (tmp_path / 'coords.dat').read_text().splitlines()
    for number, line in enumerate(lines):
        fields = line.split()
        if number < 3 or (number > 3 and flag == 'F'):
            fields[:3] = [f'{float(x) * scale:.12f}' for x in fields[:3]]
        lines[number] = ' '.join(fields)
    (tmp_path / 'coords.dat').write_text('\n'.join(lines) + '\n')
    with open(tmp_path / 'Conquest_input', 'a') as handle:
        handle.write(f'General.DistanceUnits {units}\n')

    lattice, positions, _ = read_structure(str(tmp_path))
    assert np.diag(lattice) == pytest.approx([5.43] * 3)
    assert positions == pytest.approx(np.array(FRACTIONAL))


def test_a_coordinate_file_in_a_subdirectory_is_read_with_the_input_of_the_run(tmp_path):
    _write_case(tmp_path, 'F')
    (tmp_path / 'structures').mkdir()
    (tmp_path / 'coords.dat').rename(tmp_path / 'structures' / 'si.dat')
    text = (tmp_path / 'Conquest_input').read_text()
    (tmp_path / 'Conquest_input').write_text(text.replace('coords.dat', 'structures/si.dat'))
    _, positions, _ = read_structure(str(tmp_path))
    assert positions == pytest.approx(np.array(FRACTIONAL))


def test_fortran_exponents_are_numbers(tmp_path):
    _write_case(tmp_path, 'T')
    path = tmp_path / 'coords.dat'
    path.write_text(path.read_text().replace('0.250000000000', '2.5D-01'))
    atoms = parse_structure_file(path)['atoms']
    assert [atoms[1][axis] for axis in 'xyz'] == [0.25] * 3


def test_results_of_a_relaxation_belong_to_its_final_structure(tmp_path):
    """coord_next.dat is in Bohr, whatever the units of the input."""
    _write_case(tmp_path, 'T')
    with open(tmp_path / 'Conquest_input', 'a') as handle:
        handle.write('AtomMove.TypeOfRun lbfgs\nGeneral.DistanceUnits Ang\n')
    with pytest.raises(FileNotFoundError, match='coord_next.dat'):
        read_cell_and_positions(str(tmp_path))

    final = (tmp_path / 'coords.dat').read_text().replace('0.250000000000', '0.260000000000')
    (tmp_path / 'coord_next.dat').write_text(final)
    lattice, positions, _ = read_cell_and_positions(str(tmp_path))
    assert np.diag(lattice) == pytest.approx([5.43] * 3)
    assert positions[1] == pytest.approx([0.26] * 3)


@pytest.mark.parametrize('name', ['coords.dat', 'trajectory.xyz', 'trajectory.xsf'])
def test_a_file_that_is_no_structure_is_named_in_the_error(tmp_path, name):
    (tmp_path / name).write_text('one\ntwo\nthree\nfour\nfive\n')
    with pytest.raises(ValueError, match=name):
        parse_structure_file(tmp_path / name)


def test_coordinates_named_coord_next_are_in_the_units_of_the_input(tmp_path):
    """Unless they are those this run wrote, which are in Bohr."""
    _write_case(tmp_path, 'T')
    (tmp_path / 'earlier').mkdir()
    (tmp_path / 'coords.dat').rename(tmp_path / 'earlier' / 'coord_next.dat')
    text = (tmp_path / 'Conquest_input').read_text()
    (tmp_path / 'Conquest_input').write_text(
        text.replace('coords.dat', 'earlier/coord_next.dat') + 'General.DistanceUnits Ang\n')
    lattice, _, _ = read_structure(str(tmp_path))
    assert np.diag(lattice) == pytest.approx([5.43 / 0.529177210903] * 3, rel=1e-6)


@pytest.mark.parametrize('named', ['coord_next.dat', '../start/coord_next.dat'])
def test_the_starting_coord_next_and_the_final_one_are_told_apart(tmp_path, named):
    """By their place, not their name: the input's in its units, the run's in Bohr."""
    run = tmp_path / 'run'
    run.mkdir()
    _write_case(run, 'T')
    start = run / named
    start.parent.mkdir(exist_ok=True)
    (run / 'coords.dat').rename(start)
    text = (run / 'Conquest_input').read_text().replace('coords.dat', named)
    (run / 'Conquest_input').write_text(text + 'General.DistanceUnits Ang\n')
    in_angstrom = parse_structure_file(start, directory=str(run))
    assert in_angstrom['coordinate_units'] == 'angstrom'
    if named.startswith('..'):
        shutil.copy(start, run / 'coord_next.dat')
        assert parse_structure_file(run / 'coord_next.dat')['coordinate_units'] == 'bohr'


def test_as_many_atoms_are_read_as_the_file_declares(tmp_path):
    _write_case(tmp_path, 'T')
    path = tmp_path / 'coords.dat'
    lines = path.read_text().splitlines()
    n_atoms = int(lines[3])
    path.write_text('\n'.join([*lines, lines[-1]]) + '\n')
    assert len(parse_structure_file(path)['atoms']) == n_atoms
    path.write_text('\n'.join(lines[:-1]) + '\n')
    with pytest.raises(ValueError, match=f'{n_atoms} atoms and has {n_atoms - 1}'):
        parse_structure_file(path)


def test_the_final_structure_is_enough_to_know_the_atoms(tmp_path):
    _write_case(tmp_path, 'T')
    (tmp_path / 'coords.dat').rename(tmp_path / 'coord_next.dat')
    with open(tmp_path / 'Conquest_input', 'a') as handle:
        handle.write('AtomMove.TypeOfRun cg\n')
    assert len(read_species_mapping(str(tmp_path))[1]) == len(FRACTIONAL)
