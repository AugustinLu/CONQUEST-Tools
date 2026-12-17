"""``conquest-structure-convert``: what it writes, and what it refuses."""
import ase.io
import pytest
from ase import Atoms
from ase.build import bulk

from conquest_gui.convert_structure import main
from conquest_tools.io import read_cell_and_positions, read_conquest


@pytest.fixture
def directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ase.io.write('nacl.cif', bulk('NaCl', 'rocksalt', a=5.64, cubic=True))
    return tmp_path


def write_input(directory, *labels):
    (directory / 'Conquest_input').write_text(
        '%block ChemicalSpeciesLabel\n'
        + ''.join(f'{index} 1.0 {label}\n' for index, label in enumerate(labels, 1))
        + '%endblock\n')


@pytest.mark.parametrize('labels, order', [
    (None, ['Cl', 'Na']), (('Na', 'Cl'), ['Na', 'Cl']), (('NaCQ', 'Cl_1'), ['Na', 'Cl'])])
@pytest.mark.parametrize('options', [[], ['--cartesian']])
def test_the_structure_survives_a_round_trip(directory, labels, order, options):
    if labels:
        write_input(directory, *labels)
    main(['nacl.cif', *options])
    written = read_conquest(directory / 'coords.dat', fractional=not options,
                            atomic_order=order)
    original = ase.io.read('nacl.cif')
    assert written.get_chemical_symbols() == original.get_chemical_symbols()
    assert written.positions == pytest.approx(original.positions, abs=1e-9)
    assert written.cell.array == pytest.approx(original.cell.array, abs=1e-9)


@pytest.mark.parametrize('case', ['species absent', 'no cell', 'no file'])
def test_an_error_leaves_no_file(directory, case):
    name = 'nacl.cif'
    if case == 'species absent':
        write_input(directory, 'Na')
    elif case == 'no cell':
        ase.io.write('h2.xyz', Atoms('H2', positions=[(0, 0, 0), (0, 0, 0.74)]), format='xyz')
        name = 'h2.xyz'
    else:
        name = 'absent.cif'
    with pytest.raises(SystemExit) as error:
        main([name])
    assert str(error.value).startswith('Error')
    assert not (directory / 'coords.dat').exists()


@pytest.mark.parametrize('flag', ['T', 'F'])
@pytest.mark.parametrize('units', ['Bohr', 'Ang'])
def test_the_file_is_written_as_the_input_reads_it(directory, flag, units):
    write_input(directory, 'Na', 'Cl')
    with open(directory / 'Conquest_input', 'a') as handle:
        handle.write(f'General.DistanceUnits {units}\nIO.FractionalAtomicCoords {flag}\n')
    main(['nacl.cif'])
    # Read back by the parser that follows the input beside the file.
    lattice, positions, species = read_cell_and_positions(str(directory))
    original = ase.io.read('nacl.cif')
    assert lattice == pytest.approx(original.cell.array, abs=1e-9)
    assert positions == pytest.approx(original.get_scaled_positions(), abs=1e-9)
    assert species == original.get_chemical_symbols()


def test_a_cell_conquest_refuses_is_refused(directory):
    ase.io.write('primitive.cif', bulk('NaCl', 'rocksalt', a=5.64))
    with pytest.raises(SystemExit, match='orthorhombic'):
        main(['primitive.cif'])
    assert not (directory / 'coords.dat').exists()


def test_a_structure_without_a_cell_is_refused_with_its_reason(directory):
    """A plain XYZ file has no cell; the message spoke of a singular one."""
    ase.io.write('water.xyz', Atoms('OH2', positions=[(0, 0, 0), (1, 0, 0), (0, 1, 0)]),
                 format='xyz')
    with pytest.raises(SystemExit, match='no cell'):
        main(['water.xyz'])
    assert not (directory / 'coords.dat').exists()


def test_species_must_be_numbered_from_one(directory):
    write_input(directory, 'Na', 'Cl')
    text = (directory / 'Conquest_input').read_text()
    (directory / 'Conquest_input').write_text(text.replace('2 1.0 Cl', '3 1.0 Cl'))
    with pytest.raises(SystemExit, match='numbered from 1'):
        main(['nacl.cif'])


def test_two_species_of_one_element_are_refused(directory):
    """Nothing in the structure file says which sodium is which."""
    write_input(directory, 'NaU', 'NaD', 'Cl')
    with pytest.raises(SystemExit, match='several species of Na'):
        main(['nacl.cif'])
    assert not (directory / 'coords.dat').exists()
