"""A Conquest_input is read as CONQUEST reads it, however its keywords are spelt.

CONQUEST compares labels without case and without '.', '_' and '-' (``labeleq``
in src/input_module.f90): ``IO.Coordinates``, ``io.coordinates`` and
``iocoordinates`` are one input. The parsers used to look keywords up by their
documented spelling only, so an input written otherwise was misread in silence.
"""
import copy
import pickle

import pytest

from conquest_gui.check_input import collect_warnings
from conquest_tools.input_schema import (
    documented_spellings, load_default_inputs, packed_keyword,
)
from conquest_tools.io import combine_data, parse_conquest_input
from conquest_tools.units import BOHR_TO_ANGSTROM
from conquest_tools.io import bands, pdos
from conquest_tools.io.input import ConquestInput, flag_value, read_flag, species_labels
from conquest_tools.io.structure import (
    find_structure_file, parse_structure_file, read_cell_and_positions, read_species_mapping,
)

SPELLINGS = {
    'documented': lambda keyword: keyword,
    'lowercase': str.lower,
    'uppercase': str.upper,
    'without dots': lambda keyword: keyword.replace('.', '').lower(),
    'underscores': lambda keyword: keyword.replace('.', '_'),
}

KEYWORDS = {
    'IO.Coordinates': 'atoms.dat',
    'IO.FractionalAtomicCoords': 'F',
    'General.NumberOfSpecies': '2',
    'Diag.KspaceLines': 'T',
    'Diag.MPMesh': 'T',
    'Process.RotatePDOS': 'T',
}

# Cartesian positions in Bohr: read as fractional they would be far outside the cell.
COORDINATES = (
    "10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n2\n"
    "1.0 1.0 1.0 1 T T T\n5.0 5.0 5.0 2 T T T\n"
)


@pytest.fixture(params=SPELLINGS)
def spelling(request):
    return request.param


@pytest.fixture
def calculation(spelling, tmp_path):
    """A calculation whose input spells every keyword in one style."""
    spell = SPELLINGS[spelling]
    lines = [f'{spell(keyword)} {value}' for keyword, value in KEYWORDS.items()]
    lines += [f'%block {spell("ChemicalSpeciesLabel")}',
              '1 22.99 Na   # sodium', '2 35.45 Cl', '%endblock']
    (tmp_path / 'Conquest_input').write_text('\n'.join(lines) + '\n')
    (tmp_path / 'atoms.dat').write_text(COORDINATES)
    # CONQUEST's default name, holding another structure: it must not be read.
    (tmp_path / 'coords.dat').write_text(
        "5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n1\n0.0 0.0 0.0 1 T T T\n")
    return tmp_path


def test_keywords_are_found_under_their_documented_name(calculation, spelling):
    data = parse_conquest_input(str(calculation / 'Conquest_input'))
    spell = SPELLINGS[spelling]

    for keyword, value in KEYWORDS.items():
        assert keyword in data
        assert data[keyword] == data.get(keyword) == value
        # The spelling of the file is kept, for display and for the checker.
        assert spell(keyword) in list(data)
    assert len([key for key in data if not key.startswith(('%block', 'ChemicalSpecies.'))]) \
        == len(KEYWORDS)
    assert species_labels(data) == {'1': 'Na', '2': 'Cl'}
    assert data['ChemicalSpecies.Na.label_index'] == '1'


def test_cartesian_coordinates_are_not_read_as_fractional(calculation):
    structure = parse_structure_file(str(calculation / 'atoms.dat'))
    assert structure['coordinates_are_fractional'] is False

    lattice, positions, numbers = bands.read_structure(str(calculation))
    assert numbers == [11, 17]
    assert positions.ravel() == pytest.approx([0.1, 0.1, 0.1, 0.5, 0.5, 0.5])


def test_named_coordinate_file_is_the_one_read(calculation):
    directory = str(calculation)
    assert find_structure_file(directory) == str(calculation / 'atoms.dat')
    assert bands.read_lattice_vectors(directory)[0, 0] == pytest.approx(10.0 * BOHR_TO_ANGSTROM)


def test_species_are_labelled_by_every_reader(calculation):
    expected = ({'1': 'Na', '2': 'Cl'}, {1: '1', 2: '2'})
    directory = str(calculation)
    assert read_species_mapping(directory) == expected

    combined = combine_data(str(calculation / 'Conquest_input'),
                            str(calculation / 'atoms.dat'), [])
    assert combined['species_summary'] == {'Na': 1, 'Cl': 1}
    assert [atom['species_label'] for atom in combined['coords']['atoms']] == ['Na', 'Cl']
    assert read_cell_and_positions(directory)[2] == ['Na', 'Cl']


def test_logical_inputs_are_found(calculation):
    directory = str(calculation)
    # CONQUEST looks at Diag.KspaceLines only without a mesh.
    assert pdos.uses_kpoint_path(directory) is False
    assert pdos.uses_rotated_projection(directory) is True
    assert bands.uses_monkhorst_pack(str(calculation / 'Conquest_input')) is True


def test_input_checker_accepts_what_conquest_accepts(calculation, spelling):
    data = parse_conquest_input(str(calculation / 'Conquest_input'))
    warnings = collect_warnings(data, load_default_inputs())

    assert not [warning for warning in warnings if 'Unrecognized' in warning]
    if spelling == 'documented':
        assert warnings == []
        return
    # One style remark per name written otherwise, giving the documented one.
    block_respelt = SPELLINGS[spelling]('ChemicalSpeciesLabel') != 'ChemicalSpeciesLabel'
    assert len(warnings) == len(KEYWORDS) + block_respelt
    assert all('This works in CONQUEST' in warning for warning in warnings)
    assert any("canonical name is 'IO.Coordinates'" in warning for warning in warnings)
    assert block_respelt == any(
        "canonical name is 'ChemicalSpeciesLabel'" in warning for warning in warnings)


# Logical values.

TRUE_WORDS = ['T', 't', 'true', 'TRUE', '.true.', '.TRUE.', 'yes', 'Yes', 'y', 'Y']
FALSE_WORDS = ['F', 'f', 'false', 'FALSE', '.false.', '.FALSE.', 'no', 'No', 'n', 'N']


@pytest.mark.parametrize('word', TRUE_WORDS + [''])
def test_every_word_conquest_takes_for_true(tmp_path, word):
    """fdf_boolean also takes a keyword given alone for true."""
    (tmp_path / 'coords.dat').write_text(COORDINATES)
    (tmp_path / 'Conquest_input').write_text(
        f"Diag.KspaceLines {word}\nDiag.MPMesh F\n"
        f"Process.RotatePDOS {word}\nIO.FractionalAtomicCoords {word}\n")
    directory = str(tmp_path)

    assert flag_value(word) is True
    assert pdos.uses_kpoint_path(directory) is True
    assert pdos.uses_rotated_projection(directory) is True
    assert parse_structure_file(str(tmp_path / 'coords.dat'))['coordinates_are_fractional'] is True
    (tmp_path / 'Conquest_input').write_text(f'Diag.MPMesh {word}  # comment\n')
    assert bands.uses_monkhorst_pack(str(tmp_path / 'Conquest_input')) is True


@pytest.mark.parametrize('word', FALSE_WORDS)
def test_every_word_conquest_takes_for_false(tmp_path, word):
    """'no' and 'n' used to leave Cartesian coordinates read as fractional."""
    (tmp_path / 'Conquest_input').write_text(
        f"Diag.KspaceLines {word}\nDiag.MPMesh {word}\n"
        f"Process.RotatePDOS {word}\nIO.FractionalAtomicCoords {word}\n")
    (tmp_path / 'coords.dat').write_text(COORDINATES)
    directory = str(tmp_path)

    assert flag_value(word) is False
    assert pdos.uses_kpoint_path(directory) is False
    assert pdos.uses_rotated_projection(directory) is False
    assert bands.uses_monkhorst_pack(str(tmp_path / 'Conquest_input')) is False
    assert parse_structure_file(str(tmp_path / 'coords.dat'))['coordinates_are_fractional'] is False
    assert bands.parse_kpoint_lines(str(tmp_path / 'Conquest_input')) is None


def test_a_value_that_is_not_logical_leaves_the_default(tmp_path):
    """CONQUEST stops on it; a viewer keeps what the input would mean without it."""
    (tmp_path / 'Conquest_input').write_text(
        "Diag.KspaceLines maybe\nIO.FractionalAtomicCoords 1\n")
    data = parse_conquest_input(str(tmp_path / 'Conquest_input'))

    assert flag_value('maybe') is None and flag_value('1') is None
    assert read_flag(data, 'Diag.KspaceLines', False) is False
    assert read_flag(data, 'IO.FractionalAtomicCoords', True) is True
    assert read_flag(data, 'Diag.MPMesh', False) is False
    assert read_flag({}, 'Diag.MPMesh', True) is True


def test_k_point_path_is_read_when_the_flag_says_yes(tmp_path):
    (tmp_path / 'Conquest_input').write_text(
        "diag.kspacelines yes\nDiag.NumKptLines 1\nDiag.NumKpts 3\n"
        "%block Diag.KpointLines\n0.0 0.0 0.0\n0.5 0.0 0.0\n%endblock\n")

    assert bands.parse_kpoint_lines(str(tmp_path / 'Conquest_input')) is not None


# The mapping itself.

def test_packed_keyword_is_conquest_s_comparison():
    assert packed_keyword('IO.Coordinates') == packed_keyword('io_coordinates') \
        == packed_keyword('IO-COORDINATES') == 'iocoordinates'
    assert documented_spellings()['iocoordinates'] == 'IO.Coordinates'
    # Removed keywords are still recognised as input lines.
    assert documented_spellings()['iowritedos'] == 'IO.writeDOS'


def test_conquest_input_is_a_dict_that_keeps_the_written_spelling():
    data = ConquestInput({'io.coordinates': 'a.dat', 'Grid.GridCutoff': '80'})

    assert isinstance(data, dict)
    assert list(data) == ['io.coordinates', 'Grid.GridCutoff']
    assert dict(data) == {'io.coordinates': 'a.dat', 'Grid.GridCutoff': '80'}
    assert data['IO.Coordinates'] == data.get('IOCOORDINATES') == 'a.dat'
    assert data.get('IO.OutputFile', 'Conquest_out') == 'Conquest_out'
    assert 'grid_gridcutoff' in data and 'Grid.Cutoff' not in data
    with pytest.raises(KeyError):
        data['IO.OutputFile']

    # Setting a keyword that is there under another spelling replaces it.
    data['IO.Coordinates'] = 'b.dat'
    data.update({'GRID.GRIDCUTOFF': '100'})
    assert dict(data) == {'io.coordinates': 'b.dat', 'Grid.GridCutoff': '100'}
    assert data.setdefault('Io.Coordinates', 'c.dat') == 'b.dat'
    assert data.pop('IO.COORDINATES') == 'b.dat'
    assert 'io.coordinates' not in data
    del data['grid.gridcutoff']
    assert not data


@pytest.mark.parametrize('duplicate', [copy.copy, copy.deepcopy, ConquestInput.copy,
                                       lambda data: pickle.loads(pickle.dumps(data))])
def test_a_copy_of_conquest_input_still_ignores_spelling(duplicate):
    data = ConquestInput({'io.coordinates': 'a.dat'})
    copied = duplicate(data)
    assert type(copied) is ConquestInput and copied == data and copied is not data
    assert copied['IO.Coordinates'] == 'a.dat'


def test_species_keys_are_matched_as_written(tmp_path):
    """'Si_1' and 'Si1' are two species; only CONQUEST's keywords are packed."""
    (tmp_path / 'Conquest_input').write_text(
        "General.PAOFromFiles T\n"
        "%block ChemicalSpeciesLabel\n1 28.09 Si_1 one.ion\n2 28.09 Si1 two.ion\n%endblock\n")
    data = parse_conquest_input(str(tmp_path / 'Conquest_input'))

    assert data['ChemicalSpecies.Si_1.ion_file'] == 'one.ion'
    assert data['ChemicalSpecies.Si1.ion_file'] == 'two.ion'
    assert 'ChemicalSpecies.si_1.ion_file' not in data


def test_a_keyword_without_its_dot_is_an_input_line_only_if_known(tmp_path):
    (tmp_path / 'Conquest_input').write_text(
        "gridgridcutoff 80\nnotakeyword 1\nIO.NewIn1.7 T\nfdf-debug\n")
    data = parse_conquest_input(str(tmp_path / 'Conquest_input'))

    assert data.get('Grid.GridCutoff') == '80'
    assert 'notakeyword' not in data
    # A dotted name is kept even when unknown, as before, so that the checker
    # can report it.
    assert data['IO.NewIn1.7'] == 'T'
    assert 'fdf-debug' in data


def test_a_keyword_given_twice_under_two_spellings_is_one_entry(tmp_path):
    (tmp_path / 'Conquest_input').write_text(
        "IO.Coordinates first.dat\nio.coordinates second.dat\n")
    data = parse_conquest_input(str(tmp_path / 'Conquest_input'))

    # fdf_locate (src/input_module.f90) searches from the top of the file.
    assert dict(data) == {'IO.Coordinates': 'first.dat'}


# Which file holds the structure.

SILICON = "10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1 T T T\n"
SPECIES = "%block ChemicalSpeciesLabel\n1 28.09 Si\n%endblock\n"


def test_coordinate_file_defaults_to_coords_dat(tmp_path):
    """The viewers' assumption: CONQUEST itself stops without IO.Coordinates."""
    (tmp_path / 'Conquest_input').write_text(SPECIES)
    (tmp_path / 'coords.dat').write_text(SILICON)

    assert read_species_mapping(str(tmp_path)) == ({'1': 'Si'}, {1: '1'})


@pytest.mark.parametrize('present, found', [
    (['coords.dat', 'coords.in', 'trajectory.xyz'], 'coords.dat'),
    (['coords.in', 'trajectory.xyz'], 'coords.in'),
    (['trajectory.xyz', 'trajectory.xsf'], 'trajectory.xyz'),
    (['trajectory.xsf'], 'trajectory.xsf'),
    ([], None),
])
def test_structure_file_fallbacks_without_io_coordinates(tmp_path, present, found):
    (tmp_path / 'Conquest_input').write_text(SPECIES)
    for name in present:
        (tmp_path / name).write_text(SILICON)

    expected = None if found is None else str(tmp_path / found)
    assert find_structure_file(str(tmp_path)) == expected


def test_named_structure_file_comes_before_the_default(tmp_path):
    (tmp_path / 'Conquest_input').write_text("IO.Coordinates mine.dat\n" + SPECIES)
    for name in ('coords.dat', 'coords.in'):
        (tmp_path / name).write_text(SILICON)
    assert find_structure_file(str(tmp_path)) == str(tmp_path / 'coords.in')

    (tmp_path / 'mine.dat').write_text(SILICON)
    assert find_structure_file(str(tmp_path)) == str(tmp_path / 'mine.dat')


def test_directory_without_an_input_file_still_gives_the_atoms(tmp_path):
    (tmp_path / 'coords.dat').write_text(SILICON)
    assert read_species_mapping(str(tmp_path)) == ({'1': '1'}, {1: '1'})
    assert read_species_mapping(str(tmp_path / 'absent')) == ({}, {})


def test_unlabelled_species_are_named_by_their_index(tmp_path):
    """Without ChemicalSpeciesLabel the summary read 'Species  (as Species 1)'."""
    (tmp_path / 'Conquest_input').write_text("Grid.GridCutoff 80\n")
    (tmp_path / 'coords.dat').write_text(SILICON)
    combined = combine_data(str(tmp_path / 'Conquest_input'), str(tmp_path / 'coords.dat'), [])

    assert combined['species_summary'] == {'Species 1': 1}
    assert combined['coords']['atoms'][0]['species_label'] == 'X_1'


def test_species_block_is_read_without_general_number_of_species(tmp_path):
    (tmp_path / 'Conquest_input').write_text(
        "%block ChemicalSpeciesLabel\n1 15.99 O_SZP  # oxygen\n%endblock\n")
    (tmp_path / 'coords.dat').write_text(SILICON)
    combined = combine_data(str(tmp_path / 'Conquest_input'), str(tmp_path / 'coords.dat'), [])

    assert combined['species_summary'] == {'O (as O_SZP)': 1}


# The main window.

@pytest.fixture
def gui(qtbot, tmp_path, monkeypatch):
    # Keep load_config away from the real ~/.config.
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    from conquest_gui.gui import ConquestGUI

    from PySide6.QtCore import QCoreApplication, QEvent

    window = ConquestGUI()
    yield window
    # Close and delete while the QApplication still exists: a structure
    # viewer outliving it crashes the interpreter on exit.
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def test_main_window_loads_the_named_structure_and_lists_each_keyword_once(
        gui, calculation, spelling):
    gui.input_path_edit.setText(str(calculation / 'Conquest_input'))
    gui.load_data()

    assert gui.coords_path_edit.text() == str(calculation / 'atoms.dat')
    assert 'Total Atoms: 2' in gui.sys_info_text.toPlainText()

    rows = []
    for index in range(gui.params_tree.topLevelItemCount()):
        group = gui.params_tree.topLevelItem(index)
        for child in range(group.childCount()):
            item = group.child(child)
            name = item.text(0) if group.text(0) == 'Other' else f'{group.text(0)}.{item.text(0)}'
            rows.append((name, item.text(1), item.text(2)))

    # The default 'IO.Coordinates coords.dat' is not listed beside the input's own line.
    coordinates = [row for row in rows if packed_keyword(row[0]) == 'iocoordinates']
    source = 'User' if spelling == 'documented' else 'User (Wrong Case)'
    assert coordinates == [(SPELLINGS[spelling]('IO.Coordinates'), 'atoms.dat', source)]
    # A keyword that PostProcessCQ alone reads is one all the same.
    unrecognised = {row[0] for row in rows if row[2] == 'User (Unrecognized)'}
    assert unrecognised == set()
