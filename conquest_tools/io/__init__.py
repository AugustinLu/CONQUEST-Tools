"""Readers and writers for the files of a CONQUEST calculation.

Two families share this package, and neither needs the GUI:

* the parsers behind the viewers and the command-line tools, one module per
  kind of file (``input``, ``structure``, ``ion``, ``out``, ``md``,
  ``eigenvalues``, ``pdos``, ``bands``, ``potential``);
* the ASE readers and writers in :mod:`conquest_tools.io.ase_io`, which the
  calculator uses and which ASE finds as the formats ``conquest``,
  ``conquest-input`` and ``conquest-out``.

The most used names of both are importable from here. ``pdos`` and ``bands``
are larger and are imported by name, e.g.
``from conquest_tools.io.bands import load_band_structure``.
"""

from .input import parse_conquest_input, parse_dft_plus_u_block, format_functional_type
from .structure import find_structure_file, parse_structure_file, read_cell_and_positions
from .ion import IonData, parse_ion_file, format_basis_set, get_basis_set_type
from .out import (parse_conquest_out_metrics, conquest_run_state,
                  RUN_FINISHED, RUN_ABORTED)
from .md import read_conquest_md_stats
from .combine import combine_data
from .potential import read_averaged_potential, AveragedPotential
from .ase_io import (
    canonical_key,
    conquest_err,
    cqip_line,
    get_basis_strings,
    get_fermi_level,
    get_fermi_level_from_text,
    get_fermi_levels,
    get_k_points,
    make_ion_files,
    normalize_parameters,
    parse_ion,
    read_bands,
    read_conquest,
    read_conquest_input,
    read_conquest_out,
    read_conquest_results,
    read_final_structure,
    setup_basis,
    sort_by_atomic_number,
    write_conquest,
    write_conquest_input,
    write_kpoints,
)

__all__ = [
    # Parsers
    'parse_conquest_input',
    'parse_dft_plus_u_block',
    'format_functional_type',
    'parse_structure_file',
    'find_structure_file',
    'read_cell_and_positions',
    'IonData',
    'parse_ion_file',
    'format_basis_set',
    'get_basis_set_type',
    'parse_conquest_out_metrics',
    'conquest_run_state',
    'RUN_FINISHED',
    'RUN_ABORTED',
    'read_conquest_md_stats',
    'combine_data',
    'read_averaged_potential',
    'AveragedPotential',
    # ASE readers and writers
    'canonical_key',
    'conquest_err',
    'cqip_line',
    'get_basis_strings',
    'get_fermi_level',
    'get_fermi_level_from_text',
    'get_fermi_levels',
    'get_k_points',
    'make_ion_files',
    'normalize_parameters',
    'parse_ion',
    'read_bands',
    'read_conquest',
    'read_conquest_input',
    'read_conquest_out',
    'read_conquest_results',
    'read_final_structure',
    'setup_basis',
    'sort_by_atomic_number',
    'write_conquest',
    'write_conquest_input',
    'write_kpoints',
]
