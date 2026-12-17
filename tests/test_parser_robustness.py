"""Parsers should degrade gracefully on empty, truncated or malformed files.

A run killed mid-write, a job whose post-processing never ran, or a file that
is simply not what its name suggests must not raise an opaque numpy or index
error out of the viewers.
"""
from pathlib import Path

import numpy as np
import pytest

from conquest_tools.io import combine_data
from conquest_tools.io.bands import parse_eigenvalues, read_structure
from conquest_tools.io.input import parse_conquest_input
from conquest_tools.io.ion import parse_ion_file
from conquest_tools.io.structure import (
    parse_structure_file, read_cell_and_positions, read_species_mapping,
)
from conquest_tools.io.pdos import (
    load_all_pdos, parse_dos_file, parse_eigenvalues_file, parse_pdos_file,
)

DEGENERATE = {
    'empty': '',
    'whitespace': '   \n\n\t\n',
    'only_comments': '# nothing\n! nothing\n; nothing\n',
    'truncated_block': '%block ChemicalSpeciesLabel\n1 28 Si\n',
    'not_a_data_file': 'this is prose, not numbers\n',
    'too_few_lines': '1.0 0.0 0.0\n0.0 1.0 0.0\n',
}


@pytest.mark.parametrize('content', DEGENERATE.values(), ids=list(DEGENERATE))
def test_parsers_return_empty_results_rather_than_raising(tmp_path, content):
    for name in ('Conquest_input', 'coords.dat', 'DOS.dat',
                 'Atom0000001DOS_lm.dat', 'eigenvalues.dat', 'Si.ion'):
        (tmp_path / name).write_text(content)

    assert parse_conquest_input(str(tmp_path / 'Conquest_input')) is not None
    assert parse_structure_file(str(tmp_path / 'coords.dat'))['atoms'] == []
    with pytest.raises(ValueError, match='Si.ion'):
        parse_ion_file(str(tmp_path / 'Si.ion'))
    assert parse_dos_file(str(tmp_path / 'DOS.dat')) is not None
    assert parse_pdos_file(str(tmp_path / 'Atom0000001DOS_lm.dat')) is not None
    assert parse_eigenvalues_file(str(tmp_path / 'eigenvalues.dat')) == {}
    assert parse_eigenvalues(str(tmp_path / 'eigenvalues.dat')) is None
    assert read_species_mapping(str(tmp_path)) is not None
    assert load_all_pdos(str(tmp_path)) is not None
    assert read_structure(str(tmp_path)) == (None, None, None)


@pytest.mark.parametrize('content', DEGENERATE.values(), ids=list(DEGENERATE))
def test_unusable_coordinate_file_raises_a_clear_error(tmp_path, content):
    path = tmp_path / 'coords.dat'
    path.write_text(content)

    with pytest.raises(ValueError, match='no periodic cell'):
        read_cell_and_positions(str(tmp_path))


def test_zero_volume_cell_is_rejected(tmp_path):
    path = tmp_path / 'coords.dat'
    path.write_text("0 0 0\n0 0 0\n0 0 0\n1\n0.0 0.0 0.0 1\n")

    with pytest.raises(ValueError, match='no periodic cell'):
        read_cell_and_positions(str(tmp_path))


def test_a_dos_file_truncated_mid_write_keeps_its_complete_rows(tmp_path):
    """numpy refuses a ragged array; the short final row must just be dropped."""
    path = tmp_path / 'DOS.dat'
    path.write_text(
        "# Spin 1\n"
        "# Original Fermi-level:     -5.95647 eV\n"
        "  -2.0   1.0   0.0\n"
        "  -1.0   2.0   0.0\n"
        "   0.0\n"  # the job died here
    )

    data = parse_dos_file(str(path))

    assert np.allclose(data[1]['energy'], [-2.0, -1.0])
    assert np.allclose(data[1]['total'], [1.0, 2.0])


def test_a_projected_file_truncated_mid_write_keeps_its_complete_rows(tmp_path):
    path = tmp_path / 'Atom0000001DOS_l.dat'
    path.write_text(
        "# Spin 1\n"
        "# Energy(eV)   pDOS(/eV)\n"
        "  -2.0   1.0   0.5   0.5   0.0\n"
        "  -1.0   2.0   1.0   1.0   0.0\n"
        "   0.0   3.0   1.5\n"  # the job died here
    )

    data = parse_pdos_file(str(path))

    assert np.allclose(data[1]['energy'], [-2.0, -1.0])
    assert np.allclose(data[1]['s'], [0.5, 1.0])


ION_FILE = Path(__file__).parent / 'test_si_cubic' / 'Si.ion'


@pytest.mark.parametrize('last_line', [1000, 2181, 2600, 3260])
def test_an_ion_file_cut_short_is_an_error(tmp_path, last_line):
    """The orbitals before the cut used to pass for the whole basis."""
    lines = ION_FILE.read_text().splitlines(keepends=True)
    (tmp_path / 'Si.ion').write_text(''.join(lines[:last_line]))
    with pytest.raises(ValueError, match='Si.ion is not a complete ion file'):
        parse_ion_file(tmp_path / 'Si.ion')


def test_a_missing_ion_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_ion_file(tmp_path / 'Si.ion')


def test_a_projector_energy_that_touches_its_index(tmp_path):
    """write_module.f90 writes it with (2i3,f21.16); seen in a GTH Pt file."""
    text = ION_FILE.read_text().replace('  0  1  10.3379304972000003', '  0  1-176.3011661430956565')
    (tmp_path / 'Pt.ion').write_text(text)
    projector = parse_ion_file(tmp_path / 'Pt.ion').kbs[0]
    assert (projector['l'], projector['n']) == (0, 1)
    assert projector['energy'] == pytest.approx(-176.3011661430956565)


def test_the_main_window_data_name_an_unreadable_ion_file(tmp_path):
    (tmp_path / 'Si.ion').write_text('cut')
    data = combine_data(str(tmp_path / 'Conquest_input'), '', [str(tmp_path / 'Si.ion'), ION_FILE])
    assert list(data['ion_files']) == ['Si.ion']
    assert 'Si.ion' in data['errors'][0]


@pytest.mark.parametrize('section', ['# Vlocal', '# Core'])
def test_an_ion_file_cut_between_its_tables_is_an_error(tmp_path, section):
    text = ION_FILE.read_text()
    path = tmp_path / 'Si.ion'
    path.write_text(text[:text.index(section)])
    with pytest.raises(ValueError, match='Si.ion is not a complete ion file: it has no'):
        parse_ion_file(path)


def test_the_first_spelling_of_a_species_setting_counts(tmp_path):
    path = tmp_path / 'Conquest_input'
    path.write_text('%block ChemicalSpeciesLabel\n1 28 Si\n%endblock\n'
                    '%block Si\nAtom_LFD-Range 7\nAtom.LFDRange 8\n%endblock\n')
    assert parse_conquest_input(path)['ChemicalSpecies.Si.LFDRange'] == '7'


def test_the_main_window_data_name_a_missing_coordinate_file(tmp_path):
    (tmp_path / 'Conquest_input').write_text('IO.Coordinates absent.dat\n')
    data = combine_data(tmp_path / 'Conquest_input', str(tmp_path / 'absent.dat'), [])
    assert len(data['errors']) == 1 and 'absent.dat' in data['errors'][0]
