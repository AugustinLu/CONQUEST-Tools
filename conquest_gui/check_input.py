"""``conquest-input-check``: the keywords and blocks of a ``Conquest_input``."""

import argparse
import difflib
import os
import sys

from conquest_tools.input_schema import (
    BLOCK_KEYWORDS,
    CONQUEST_VERSION,
    REMOVED_KEYWORDS,
    load_default_inputs,
    packed_keyword,
    valid_scalar_keywords,
)
from conquest_tools.io.input import (
    parse_conquest_input, parse_dft_plus_u_block, read_flag, strip_comment,
)


def _dynamic_block_names(user_params):
    """Return species and cDFT block labels declared by this input."""
    names = {
        key.split('.')[1]
        for key in user_params
        if key.startswith('ChemicalSpecies.') and len(key.split('.')) >= 3
    }
    for line in str(user_params.get('%block cDFT.AtomGroups', '')).splitlines():
        fields = strip_comment(line).split()
        if len(fields) >= 4:
            names.add(fields[3])
    return names


def validate_dft_plus_u(user_params):
    """Return CONQUEST 1.6 DFT+U configuration warnings."""
    warnings = []
    enabled = read_flag(user_params, 'DM.DFTplusU', False)
    block = user_params.get('%block DFTplusU')

    if block is None:
        return ["DM.DFTplusU T requires %block DFTplusU."] if enabled else []
    if not enabled:
        warnings.append("%block DFTplusU is present but DM.DFTplusU is not enabled.")

    projectors = parse_dft_plus_u_block(block)
    if not projectors:
        warnings.append("%block DFTplusU contains no projector rows.")
        return warnings

    seen_species = set()
    declared_species = {
        int(value) for key, value in user_params.items()
        if key.startswith('ChemicalSpecies.') and key.endswith('.label_index')
        and str(value).lstrip('+-').isdigit()
    }
    try:
        number_of_species = int(user_params.get('General.NumberOfSpecies', 0))
    except (TypeError, ValueError):
        number_of_species = 0

    for projector in projectors:
        line = projector['line']
        if 'error' in projector:
            warnings.append("DFTplusU line %d: %s." % (line, projector['error']))
            continue
        species = projector['species']
        if species < 1:
            warnings.append("DFTplusU line %d: species index must be positive." % line)
        elif declared_species and species not in declared_species:
            warnings.append("DFTplusU line %d: species %d is not in ChemicalSpeciesLabel."
                            % (line, species))
        elif not declared_species and number_of_species and species > number_of_species:
            warnings.append("DFTplusU line %d: species %d exceeds General.NumberOfSpecies."
                            % (line, species))
        if species in seen_species:
            warnings.append("DFTplusU line %d: species %d is duplicated; CONQUEST 1.6 "
                            "stores one projector definition per species." % (line, species))
        seen_species.add(species)
        if projector['n'] < 1:
            warnings.append("DFTplusU line %d: n must be positive." % line)
        if projector['l'] < 0:
            warnings.append("DFTplusU line %d: l cannot be negative." % line)
        if projector['zeta'] < 1:
            warnings.append("DFTplusU line %d: zeta must be positive." % line)

    if str(user_params.get('Basis.BasisSet', 'PAOs')).strip().lower() == 'blips':
        warnings.append("CONQUEST 1.6 disables DFT+U when Basis.BasisSet is blips; use PAOs.")
    return warnings


def collect_warnings(user_params, default_params=None):
    """Return all keyword, block and DFT+U warnings for parsed input data."""
    if default_params is None:
        default_params = load_default_inputs()

    valid_keys = valid_scalar_keywords(default_params)
    # CONQUEST compares names without case and without '.', '_' and '-'.
    lower_valid_keys = {packed_keyword(key): key for key in valid_keys}
    removed_keys = {packed_keyword(key): (key, message)
                    for key, message in REMOVED_KEYWORDS.items()}
    block_names = set(BLOCK_KEYWORDS)
    block_names.update(_dynamic_block_names(user_params))
    lower_block_names = {packed_keyword(key): key for key in block_names}
    warnings = []

    for key in user_params:
        if key.startswith('ChemicalSpecies.') or key.startswith('DFTplusU.'):
            continue
        if key.startswith('%block '):
            block_name = key[len('%block '):]
            if block_name in block_names:
                continue
            if packed_keyword(block_name) in lower_block_names:
                warnings.append(
                    "You wrote block '%s'. This works in CONQUEST, but the canonical "
                    "name is '%s'." % (block_name, lower_block_names[packed_keyword(block_name)]))
            else:
                match = difflib.get_close_matches(block_name, block_names, n=1, cutoff=0.6)
                suggestion = " Did you mean '%s'?" % match[0] if match else ''
                warnings.append("Unrecognized block '%s'.%s" % (block_name, suggestion))
            continue

        if key in valid_keys:
            continue
        if packed_keyword(key) in removed_keys:
            canonical, message = removed_keys[packed_keyword(key)]
            warnings.append("Removed keyword '%s': %s." % (canonical, message))
        elif packed_keyword(key) in lower_valid_keys:
            warnings.append(
                "You wrote '%s'. This works in CONQUEST, but the canonical name is '%s'."
                % (key, lower_valid_keys[packed_keyword(key)]))
        else:
            match = difflib.get_close_matches(key, valid_keys, n=1, cutoff=0.6)
            suggestion = " Did you mean '%s'?" % match[0] if match else ''
            warnings.append("Unrecognized keyword '%s'.%s" % (key, suggestion))

    warnings.extend(validate_dft_plus_u(user_params))
    return warnings


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="conquest-input-check",
        description="Check a Conquest_input for unrecognized, removed or "
                    "unusually spelled keywords.")
    parser.add_argument("input_file", nargs='?', default="Conquest_input",
                        help="Conquest input file (default: Conquest_input)")
    args = parser.parse_args(argv)
    if not os.path.isfile(args.input_file):
        sys.exit(f"Error: could not find input file '{args.input_file}'")

    warnings = collect_warnings(parse_conquest_input(args.input_file))
    print(f"Checking '{args.input_file}' for CONQUEST {CONQUEST_VERSION}...")
    for warning in warnings:
        print("Warning: " + warning)
    if warnings:
        print("\nNote: CONQUEST ignores capitalization, but canonical "
              "capitalization is recommended.")
    else:
        print(f"No CONQUEST {CONQUEST_VERSION} compatibility issues found. Looks good!")


if __name__ == "__main__":
    main()
