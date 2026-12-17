"""MakeIonFiles' default ``<element>CQ.ion`` naming must not hide the element.

The species label takes the ion file's stem, so a run made with the default
names has labels such as ``SiCQ`` and ``OCQ``. Those are not chemical symbols,
and the structure viewers must trim the ``CQ`` suffix before handing them to
ASE.
"""
import os
import shutil

import pytest
from ase import Atoms

from conquest_tools.io.combine import combine_data
from conquest_tools.io.input import clean_species_label

SI_CUBIC = os.path.join(os.path.dirname(__file__), 'test_si_cubic')


@pytest.mark.parametrize('label, element', [
    ('SiCQ', 'Si'),
    ('OCQ', 'O'),
    ('OCQ_1', 'O'),
    ('SiCQ2', 'Si'),
    ('O_SZP', 'O'),
    ('Si2', 'Si'),
    ('Si', 'Si'),
])
def test_clean_species_label_trims_the_cq_suffix(label, element):
    assert clean_species_label(label) == element


def test_structure_with_default_ion_names_builds_atoms(tmp_path):
    for name in ('Conquest_input', 'coords.dat'):
        shutil.copy(os.path.join(SI_CUBIC, name), tmp_path / name)
    conquest_input = (tmp_path / 'Conquest_input').read_text().replace(' 1 28.086 Si', ' 1 28.086 SiCQ')
    (tmp_path / 'Conquest_input').write_text(conquest_input)
    ion = tmp_path / 'SiCQ.ion'
    shutil.copy(os.path.join(SI_CUBIC, 'Si.ion'), ion)

    data = combine_data(str(tmp_path / 'Conquest_input'), str(tmp_path / 'coords.dat'), [str(ion)])

    labels = {atom['clean_label'] for atom in data['coords']['atoms']}
    assert labels == {'Si'}
    assert 'Si (as SiCQ)' in data['species_summary']
    symbols = [atom['clean_label'] for atom in data['coords']['atoms']]
    positions = [[0.0, 0.0, 0.0]] * len(symbols)
    assert len(Atoms(symbols=symbols, positions=positions)) == len(symbols)


@pytest.mark.parametrize('label, element', [
    ('NiU', 'Ni'), ('NiD', 'Ni'), ('Feup', 'Fe'), ('Fedn', 'Fe'), ('OU', 'O'),
    ('Ni_up', 'Ni'), ('NiCQ_1', 'Ni'),
    # An element in another case comes first, and what is no element stays.
    ('CU', 'Cu'), ('Nd', 'Nd'), ('Vac', 'Vac'), ('1', '1'),
])
def test_spin_labels_name_their_element(label, element):
    assert clean_species_label(label) == element
