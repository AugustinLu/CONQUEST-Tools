"""FDF comment handling in Conquest_input parsing.

CONQUEST's own tokenizer (src/input_module.f90) treats '!', '#' and ';' as
comment characters and ignores them inside a quoted string.
"""
import textwrap

from conquest_tools.io.input import parse_conquest_input, species_labels, strip_comment
from conquest_tools.io.structure import read_species_mapping


def test_strip_comment_handles_every_fdf_comment_character():
    assert strip_comment('T ! trailing') == 'T '
    assert strip_comment('T # trailing') == 'T '
    assert strip_comment('T ; trailing') == 'T '
    assert strip_comment('T') == 'T'


def test_strip_comment_keeps_comment_characters_inside_strings():
    assert strip_comment('IO.Title "run #3 ! best"') == 'IO.Title "run #3 ! best"'
    assert strip_comment("IO.Title 'a;b' ! note") == "IO.Title 'a;b' "


def _write_input(tmp_path):
    path = tmp_path / 'Conquest_input'
    path.write_text(textwrap.dedent("""\
        IO.Coordinates coords.dat ! initial geometry
        Diag.KspaceLines T ! enable band structure lines
        Diag.MPMesh F ; not a mesh run
        General.NumberOfSpecies 2 # two species

        %block ChemicalSpeciesLabel
        # Spec, mass, label
        1  28.0855  Si
        2  15.999   O   ! oxygen
        %endblock ChemicalSpeciesLabel
        """))
    return path


def test_inline_comments_do_not_leak_into_values(tmp_path):
    data = parse_conquest_input(str(_write_input(tmp_path)))

    assert data['IO.Coordinates'] == 'coords.dat'
    assert data['Diag.KspaceLines'] == 'T'
    assert data['Diag.MPMesh'] == 'F'
    assert data['General.NumberOfSpecies'] == '2'


def test_comment_lines_inside_a_block_are_not_read_as_species(tmp_path):
    data = parse_conquest_input(str(_write_input(tmp_path)))

    assert data['ChemicalSpecies.Si.atomic_mass'] == '28.0855'
    assert data['ChemicalSpecies.O.ion_file'] == 'O.ion'
    # The '# Spec, mass, label' header must not become a phantom species.
    assert not [key for key in data if key.startswith('ChemicalSpecies.mass')]


def test_species_mapping_ignores_block_comments(tmp_path):
    _write_input(tmp_path)
    species_labels, _ = read_species_mapping(str(tmp_path))

    assert species_labels == {'1': 'Si', '2': 'O'}


def test_kpoint_line_block_survives_comments(tmp_path):
    """A commented line inside Diag.KpointLines used to discard the path."""
    from conquest_tools.io.bands import parse_kpoint_lines

    input_path = tmp_path / 'Conquest_input'
    input_path.write_text(textwrap.dedent("""\
        Diag.KspaceLines T   ! band structure run
        Diag.NumKptLines 2
        Diag.NumKpts 3
        %block Diag.KpointLines
        # Gamma to X
        0.0 0.0 0.0
        0.5 0.0 0.0
        # X to M
        0.5 0.0 0.0
        0.5 0.5 0.0
        %endblock Diag.KpointLines
        """))

    path = parse_kpoint_lines(str(input_path))

    assert path is not None
    # 3 points per line, sharing the X corner between the two lines.
    assert len(path['kpoints_fractional']) == 5
    assert path['segments'] == [(0, 2), (2, 4)]


def test_of_a_repeated_block_the_first_counts_however_it_is_spelled(tmp_path):
    (tmp_path / 'Conquest_input').write_text(textwrap.dedent("""\
        %block ChemicalSpeciesLabel
        1 28.0 Si
        %endblock
        %block chemical_species_label
        1 12.0 C
        %endblock
        %block Si
        atom.LFDRange 5.0
        Atom.LFDRange 9.0
        %endblock
        """))
    data = parse_conquest_input(str(tmp_path / 'Conquest_input'))
    assert species_labels(data) == {'1': 'Si'}
    assert data['ChemicalSpecies.Si.LFDRange'] == '5.0'


def test_equals_signs_and_quotes_are_read_as_conquest_reads_them(tmp_path):
    """'= F' was read as true, and quotes were kept in file names."""
    from conquest_tools.io.input import read_flag
    path = tmp_path / 'Conquest_input'
    path.write_text('IO.FractionalAtomicCoords = F\n'
                    'IO.Coordinates "my coords.dat"\n'
                    'Grid.GridCutoff=70\n'
                    'IO.Title Si: two  spaces ! comment\n')
    data = parse_conquest_input(str(path))
    assert read_flag(data, 'IO.FractionalAtomicCoords', True) is False
    assert data['IO.Coordinates'] == 'my coords.dat'
    assert data['Grid.GridCutoff'] == '70'
    assert data['IO.Title'] == 'Si: two  spaces'
