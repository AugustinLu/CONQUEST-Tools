"""The calculator writes CONQUEST input as the manual spells it.

CONQUEST compares flags without case and without '.', '_' or '-', so
``iocoordinates`` works. People, the input checker and the viewers read the
file too, and they expect ``IO.Coordinates``.
"""
import re
import shlex
import sys

import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from conquest_tools.io.bands import read_structure
from conquest_gui.check_input import collect_warnings
from conquest_tools.input_schema import valid_scalar_keywords
from conquest_tools.io.input import parse_conquest_input
from conquest_tools.io.structure import read_species_mapping
from conquest_tools import Conquest
from conquest_tools.io import canonical_key, make_ion_files

ION = """Hamann
4.0 Valence
0 0 0 population
Radii: 7.0
"""


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "ions"
    root.mkdir()
    for species in ("O", "Si"):
        (root / f"{species}.ion").write_text(ION)
    return root


def structure():
    atoms = Atoms("OSi2", cell=[5, 5, 5], pbc=True,
                  scaled_positions=[[0.5, 0.5, 0.5], [0, 0, 0], [0.25, 0.25, 0.25]])
    atoms.set_initial_magnetic_moments([2, 0, 0])
    atoms.set_constraint(FixAtoms([0]))
    return atoms


def written_flags(text):
    """Flags outside and inside the species blocks, without the block lines."""
    return [line.split()[0] for line in text.splitlines()
            if line.strip() and not line.startswith(("#", "%"))
            and not re.match(r"[-+\d]", line.strip())]


def write(tmp_path, library, **parameters):
    calc = Conquest(directory=tmp_path / "run", pseudo_path=str(library), **parameters)
    calc.write_inputfiles(structure(), ["energy", "forces", "stress"])
    return (tmp_path / "run" / "Conquest_input").read_text()


def test_every_flag_has_its_documented_spelling(tmp_path, library):
    text = write(tmp_path, library, xc="PBESOL", kpts=(2, 2, 2),
                 **{"sc.kerkerprecondition": True, "ATOMMOVE.TYPEOFRUN": "static",
                    "io_iprint": 2, "basis": {"Si": {"atom.invsrange": 12.0}}})
    documented = valid_scalar_keywords()
    flags = written_flags(text)
    assert len(flags) > 25
    assert [flag for flag in flags if flag not in documented] == []
    for expected in ("IO.Coordinates", "minE.SCTolerance", "Diag.kT", "Diag.MPMeshX",
                     "SC.KerkerPreCondition", "Atom.InvSRange", "Atom.SpinNeUp"):
        assert expected in flags


def test_logical_values_are_written_as_conquest_documents_them(tmp_path, library):
    text = write(tmp_path, library)
    values = dict(line.split(None, 1) for line in text.splitlines()
                  if line.startswith(("IO.", "Spin.", "AtomMove.")))
    assert values["IO.FractionalAtomicCoords"].strip() == "T"
    assert values["AtomMove.FullStress"].strip() == "T"
    assert "True" not in text and "False" not in text


def test_a_flag_unknown_to_conquest_tools_keeps_the_spelling_it_was_given(tmp_path, library):
    text = write(tmp_path, library, **{"Future.NewFlag_2": 3})
    assert "Future.NewFlag_2 " in text
    assert canonical_key("io.coordinates") == "IO.Coordinates"
    assert canonical_key("Not.AFlag") == "Not.AFlag"


def test_basis_generator_input_has_its_documented_spelling(tmp_path, library):
    (library / "Si.in").write_text("oncvpsp input\n")
    (library / "Si.pot").write_text("pseudopotential\n")
    generator = shlex.join([sys.executable, "-c",
                            f'from pathlib import Path; Path("SiCQ.ion").write_text({ION!r})'])
    make_ion_files({"Si": {"gen_basis": True, "basis_size": "small"}}, ["Si"],
                   command=generator, directory=tmp_path / "gen", pseudo_path=str(library))
    flags = written_flags((tmp_path / "gen" / "Conquest_ion_input").read_text())
    assert flags == ["General.NumberOfSpecies", "Atom.PseudopotentialFile",
                     "Atom.VKBFile", "Atom.BasisSize"]


def test_the_viewers_and_the_input_checker_read_what_the_calculator_writes(tmp_path, library):
    write(tmp_path, library, xc="PBESOL", kpts=(2, 2, 2))
    directory = tmp_path / "run"
    data = parse_conquest_input(directory / "Conquest_input")
    assert data["IO.Coordinates"] == "OSi2.in"
    assert data["Diag.MPMesh"] == "T"
    assert collect_warnings(data) == []
    labels, atom_species = read_species_mapping(str(directory))
    assert labels == {"1": "O", "2": "Si"}
    assert atom_species == {1: "1", 2: "2", 3: "2"}
    lattice, positions, numbers = read_structure(str(directory))
    assert numbers == [8, 14, 14]
