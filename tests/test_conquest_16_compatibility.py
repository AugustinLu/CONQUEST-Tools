"""Compatibility checks for the CONQUEST 1.6 input and output formats."""

from datetime import date
from pathlib import Path

import numpy as np
import pytest

from conquest_gui import __version__, __release_date__
from conquest_tools.io.bands import parse_eigenvalues
from conquest_gui.check_input import collect_warnings
from conquest_tools.input_schema import BLOCK_KEYWORDS, valid_scalar_keywords
from conquest_tools.io.input import parse_conquest_input, parse_dft_plus_u_block


# The README is in English whatever the locale; Qt sets the locale from the environment.
MONTHS = ('January', 'February', 'March', 'April', 'May', 'June', 'July',
          'August', 'September', 'October', 'November', 'December')


def test_documented_release_matches_package_metadata():
    release_date = date.fromisoformat(__release_date__)
    readme = (Path(__file__).resolve().parents[1] / 'README.rst').read_text(encoding='utf-8')
    expected = (
        f'**Version {__version__} — released '
        f'{MONTHS[release_date.month - 1]} {release_date.day}, {release_date.year}.**'
    )
    assert expected in readme


def test_conquest_16_scalar_and_block_vocabulary():
    scalar = valid_scalar_keywords()
    assert {"DM.DFTplusU", "DM.WriteOccMat", "Diag.IntegerOccs",
            "Diag.AdjustEf", "Process.ExpandRange",
            "Process.RotatePDOS.NumAtoms"} <= scalar
    assert {"DFTplusU", "pDOSAxes", "pDOSEuler", "pDOSNeighbours",
            "pDOSAxisAngle"} <= BLOCK_KEYWORDS
    assert "IO.AtomCoordsXYZ" not in scalar
    assert "IO.writeDOS" not in scalar


def test_dft_plus_u_block_is_structured_and_not_mistaken_for_a_species(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""General.NumberOfSpecies 1
DM.DFTplusU T
%block ChemicalSpeciesLabel
1 55.845 Fe
%endblock
%block DFTplusU
# species n l zeta U (Ha)
1 3 2 1 7.72D-2
%endblock
%block Fe
Atom.SpinNeUp 9
Atom.SpinNeDn 7
%endblock
""")

    parsed = parse_conquest_input(str(path))

    assert parsed["DFTplusU.1.species"] == 1
    assert parsed["DFTplusU.1.n"] == 3
    assert parsed["DFTplusU.1.l"] == 2
    assert parsed["DFTplusU.1.zeta"] == 1
    assert parsed["DFTplusU.1.U"] == pytest.approx(0.0772)
    assert parsed["ChemicalSpecies.Fe.SpinNeUp"] == "9"
    assert not any(key.startswith("ChemicalSpecies.DFTplusU.") for key in parsed)
    assert collect_warnings(parsed) == []


def test_species_block_can_precede_label_declaration_and_ignore_case(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""%block fe
Atom.NumberOfSupports 9
%endblock
General.NumberOfSpecies 1
%block ChemicalSpeciesLabel
1 55.845 Fe
%endblock
""")

    parsed = parse_conquest_input(str(path))

    assert parsed["ChemicalSpecies.Fe.NumberOfSupports"] == "9"


def test_checker_accepts_new_16_postprocessing_inputs_and_blocks(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""Diag.IntegerOccs T
Diag.AdjustEf F
Process.Job pdos
Process.ExpandRange T
Process.RotatePDOS T
Process.RotatePDOSMode 3
Process.RotatePDOS.NumAtoms 1
Process.RotatePDOSAngle deg
%block pDOSAxisAngle
1 0 0 1 45
%endblock
""")

    assert collect_warnings(parse_conquest_input(str(path))) == []


def test_checker_reports_removed_16_keywords_and_bad_dft_plus_u(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""General.NumberOfSpecies 1
Basis.BasisSet blips
IO.AtomCoordsXYZ T
IO.writeDOS T
DM.DFTplusU T
%block ChemicalSpeciesLabel
1 55.845 Fe
%endblock
%block DFTplusU
2 3 2 0 not-a-number
%endblock
""")

    warnings = collect_warnings(parse_conquest_input(str(path)))

    assert any("Removed keyword 'IO.AtomCoordsXYZ'" in warning for warning in warnings)
    assert any("Removed keyword 'IO.writeDOS'" in warning for warning in warnings)
    assert any("DFTplusU line 1" in warning for warning in warnings)
    assert any("Basis.BasisSet is blips" in warning for warning in warnings)


def test_checker_reports_unknown_blocks(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""%block DFTpluzU
1 3 2 1 0.0772
%endblock
""")

    warnings = collect_warnings(parse_conquest_input(str(path)))

    assert any("Unrecognized block 'DFTpluzU'" in warning
               and "DFTplusU" in warning for warning in warnings)


def test_conquest_16_eigenvalue_occupancies_are_parsed(tmp_path):
    path = tmp_path / "eigenvalues.dat"
    path.write_text("""#        2 eigenvalues      1 kpoints
# Ef:      -0.2000000000
# Format: nk kx ky kz weight, followed by eigenvalues and occupancies
     1     0.00000     0.00000     0.00000     1.0000000000
     1     -0.5000000000   1.0000
     2      0.1000000000   0.0000
""")

    parsed = parse_eigenvalues(str(path))

    assert parsed["occupations"].shape == (1, 1, 2)
    assert parsed["occupations"][0, 0] == pytest.approx([1.0, 0.0])


def test_pre_16_eigenvalue_files_remain_supported(tmp_path):
    path = tmp_path / "eigenvalues.dat"
    path.write_text("""#        1 eigenvalues      1 kpoints
# Ef:       0.0000000000
# Format: nk kx ky kz weight, followed by eigenvalues
     1     0.00000     0.00000     0.00000     1.0000000000
     1      0.1000000000
""")

    parsed = parse_eigenvalues(str(path))

    assert np.isnan(parsed["occupations"]).all()
    assert pytest.approx(parsed["eigenvalues"][0, 0, 0]) == 0.1


def test_dft_plus_u_parser_retains_malformed_rows_for_diagnostics():
    rows = parse_dft_plus_u_block("1 3 2\n1 3 2 1 nope\n")
    assert len(rows) == 2
    assert all("error" in row for row in rows)


def test_commented_block_directives_are_not_activated(tmp_path):
    path = tmp_path / "Conquest_input"
    path.write_text("""# %block DFTplusU
# 1 3 2 1 0.0772
# %endblock
Diag.IntegerOccs T
""")

    parsed = parse_conquest_input(str(path))

    assert "%block DFTplusU" not in parsed
    assert not any(key.startswith("DFTplusU.") for key in parsed)
    assert collect_warnings(parsed) == []
