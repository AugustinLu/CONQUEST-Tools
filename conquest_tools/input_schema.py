"""CONQUEST 1.6 input vocabulary used by the parser and input checker.

``default_inputs.json`` is the set of values written by a minimal CONQUEST
run.  It is intentionally not the complete vocabulary: conditional inputs and
PostProcessCQ inputs are absent from that log.  Keep those names here so the
checker does not confuse "no unconditional default" with "not a keyword".

The lists below were audited against ``release-1.6`` at c51d923b, including
``src`` and ``tools/PostProcessing``.
"""

import functools
import json
import os


CONQUEST_VERSION = "1.6"

# Main-program inputs that do not appear in the default input log.
CONDITIONAL_KEYWORDS = {
    "IO.Blocks",
}

# Live scalar inputs read by tools/PostProcessing in CONQUEST 1.6 and not
# already present in default_inputs.json.  Defaults are often conditional on
# Process.Job or on another input value, so this is a set rather than a second
# defaults database.
POSTPROCESS_KEYWORDS = {
    "Atom.ValenceCharge",
    "Process.BandStrucAxis",
    "Process.ChargeStub",
    "Process.CoordFormat",
    "Process.Coordinates",
    "Process.ExpandRange",
    "Process.Job",
    "Process.max_DOS_E",
    "Process.max_wf_E",
    "Process.MaxZ",
    "Process.min_DOS_E",
    "Process.min_wf_E",
    "Process.MinZ",
    "Process.n_atoms_pDOS",
    "Process.n_DOS",
    "Process.noWF",
    "Process.OutputFormat",
    "Process.outputWF_by_kpoint",
    "Process.outputWF_real",
    "Process.pDOS_l_resolved",
    "Process.pDOS_lm_resolved",
    "Process.RepeatX",
    "Process.RepeatY",
    "Process.RepeatZ",
    "Process.RootFile",
    "Process.RotatePDOS",
    "Process.RotatePDOS.NumAtoms",
    "Process.RotatePDOSAngle",
    "Process.RotatePDOSDebug",
    "Process.RotatePDOSMode",
    "Process.SampleX",
    "Process.SampleY",
    "Process.SampleZ",
    "Process.sigma_DOS",
    "Process.TotalIntegratedDOS",
    "Process.WFRangeRelative",
    "Process.WriteForces",
    "Process.WriteSpinMoments",
    "STM.BiasVoltage",
    "STM.FermiOffset",
    "STM.Sigma",
}

# Literal blocks read by the CONQUEST executable and PostProcessCQ.  Species
# blocks and cDFT atom-list blocks are dynamic and are handled separately by
# the checker.
BLOCK_KEYWORDS = {
    "cDFT.AtomGroups",
    "ChemicalSpeciesLabel",
    "DFTplusU",
    "Diag.KpointLines",
    "Diag.Kpoints",
    "LFDTrialVector",
    "MD.CellNHCMass",
    "MD.NHCMass",
    "NeutralAtom.ProjectorNumbers",
    "pDOS_atoms",
    "pDOSAxes",
    "pDOSAxisAngle",
    "pDOSEuler",
    "pDOSNeighbours",
    "RigidBondsGroups",
    "WaveFunctionsOut",
    "WaveFunctionsProcess",
}

# Inputs accepted by older releases but not read by the 1.6 source.  The
# descriptions are deliberately actionable because silently accepting these
# is more dangerous than a generic typo warning.
REMOVED_KEYWORDS = {
    "IO.AtomCoordsXYZ": (
        "removed in CONQUEST 1.6; atomic coordinates in Conquest_out now use "
        "General.DistanceUnits"
    ),
    "IO.writeDOS": (
        "removed in CONQUEST 1.6; use IO.write_proj_DOS for projected "
        "wavefunction output and Process.Job dos/pdos in PostProcessCQ"
    ),
    "IO.PDOS_Angmom": (
        "obsolete; use Process.pDOS_l_resolved or "
        "Process.pDOS_lm_resolved in PostProcessCQ"
    ),
}


def load_default_inputs():
    """Return the packaged CONQUEST 1.6 defaults."""
    path = os.path.join(os.path.dirname(__file__), "default_inputs.json")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


_LABEL_PUNCTUATION = str.maketrans('', '', '._-')


def packed_keyword(key):
    """Form in which CONQUEST compares two labels.

    ``labeleq`` in ``src/input_module.f90`` ignores case and the characters
    ``.``, ``_`` and ``-``, so ``IO.Coordinates``, ``io.coordinates`` and
    ``iocoordinates`` are the same input.
    """
    return key.translate(_LABEL_PUNCTUATION).lower()


@functools.lru_cache(maxsize=None)
def documented_spellings():
    """``{packed form: documented spelling}`` of every scalar keyword.

    Removed keywords are included: CONQUEST no longer reads them, but a line
    that starts with one is still an input line and not something else.
    """
    names = set(valid_scalar_keywords()).union(REMOVED_KEYWORDS)
    return {packed_keyword(name): name for name in names}


def valid_scalar_keywords(defaults=None):
    """Return every live scalar keyword used by CONQUEST/PostProcessCQ 1.6."""
    if defaults is None:
        defaults = load_default_inputs()
    removed_lower = {key.lower() for key in REMOVED_KEYWORDS}
    return {
        key for key in set(defaults).union(CONDITIONAL_KEYWORDS, POSTPROCESS_KEYWORDS)
        if key.lower() not in removed_lower
    }


__all__ = [
    "BLOCK_KEYWORDS",
    "CONDITIONAL_KEYWORDS",
    "CONQUEST_VERSION",
    "POSTPROCESS_KEYWORDS",
    "REMOVED_KEYWORDS",
    "documented_spellings",
    "load_default_inputs",
    "packed_keyword",
    "valid_scalar_keywords",
]
