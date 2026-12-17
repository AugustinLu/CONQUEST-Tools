"""What the main window says about the input: the summary and the table.

Plain functions on parsed data, so that they can be used and tested without a
window.
"""

import os

from conquest_tools.input_schema import packed_keyword, valid_scalar_keywords
from conquest_tools.io import format_basis_set, format_functional_type, get_basis_set_type
from conquest_tools.io.input import flag_value

#: Colour of a row of the parameter table, by where its value comes from.
SOURCE_COLORS = {
    'User': 'blue',
    'User (Default)': 'purple',
    'User (Wrong Case)': '#CCCC00',
    'User (Unrecognized)': 'red',
    'User (Invalid)': 'red',
    'Default': 'gray',
}


def _short_number(value):
    """A real number with six significant digits; anything else as it is."""
    text = str(value)
    if '.' in text or 'E' in text.upper():
        try:
            return f'{float(text):.6g}'
        except ValueError:
            pass
    return text


def parameter_source(key, user, defaults):
    """Whether a value is the user's or a default, and what is odd about it."""
    if key not in user:
        return 'Default'
    if key in defaults:
        same = str(user[key]).strip() == str(defaults[key]).strip()
        return 'User (Default)' if same else 'User'
    if key.startswith('DFTplusU.'):
        # A row of %block DFTplusU, which the parser lays out as
        # DFTplusU.<row>.<field>: values of the input, not keywords.
        return 'User (Invalid)' if key.endswith('.error') else 'User'
    known = valid_scalar_keywords(defaults)
    if key.startswith('ChemicalSpecies.') or key in known:
        return 'User'
    if packed_keyword(key) in {packed_keyword(name) for name in known}:
        # CONQUEST reads it: only case and '.', '_', '-' differ.
        return 'User (Wrong Case)'
    return 'User (Unrecognized)'


def parameter_groups(user, defaults):
    """Every parameter, as ``{group: [(name, value, source), ...]}``.

    The group is the part of the keyword before its first dot.  A default
    that the input sets under another spelling is listed once, as the input
    wrote it.  The species properties are in groups named
    ``ChemicalSpecies.<label>``.
    """
    groups = {}
    for key in {*user, *(key for key in defaults if key not in user)}:
        if key.startswith('%block'):
            continue
        if key.startswith('ChemicalSpecies.'):
            _, label, name = key.split('.', 2)
            group = f'ChemicalSpecies.{label}'
        elif '.' in key:
            group, name = key.split('.', 1)
        else:
            group, name = 'Other', key
        value = user[key] if key in user else defaults[key]
        groups.setdefault(group, []).append(
            (name, _short_number(value), parameter_source(key, user, defaults)))
    return {group: sorted(groups[group]) for group in sorted(groups)}


def functional_label(data):
    """The exchange-correlation functional the run uses."""
    number = str(data['input'].get('General.FunctionalType', '0')).strip()
    # A nonzero input functional takes priority in CONQUEST, including runs
    # with General.DifferentFunctional and different ion-file labels.
    if number in ('', '0'):
        if data['ion_files']:
            ion = next(iter(data['ion_files'].values()))
            return format_functional_type(ion.xc_functional)
        return 'the one of the ion files'
    return format_functional_type(number)


def system_information(data, defaults):
    """The text of the System Information box."""
    user = data['input']

    def setting(key, missing='Unknown'):
        return user.get(key, defaults.get(key, missing))

    if flag_value(setting('Diag.MPMesh', 'F')):
        mesh = 'x'.join(str(setting('Diag.MPMesh' + axis, '1')) for axis in 'XYZ')
        centred = flag_value(setting('Diag.GammaCentred', 'F'))
        kpoints = f"Grid: {mesh} ({'Gamma-centered' if centred else 'Shifted'})"
    elif flag_value(setting('Diag.KspaceLines', 'F')):
        kpoints = f"s: {setting('Diag.NumKptLines', '1')} lines of {setting('Diag.NumKpts', '2')}"
    else:
        kpoints = f"s: {setting('Diag.NumKpts', '1')}, listed in the input or Gamma"
    lines = []
    if data['errors']:
        lines += ['--- Files Not Read ---', *data['errors'], '']
    lines += ['--- System Information ---',
             f"Total Atoms: {data['coords'].get('total_atoms', 'N/A')}"]
    if data['species_summary']:
        lines.append('Species: ' + ', '.join(
            f'{name}: {count}' for name, count in data['species_summary'].items()))
    lines += ['', '--- Calculation Parameters ---',
              f"Grid Cutoff: {setting('Grid.GridCutoff')} Ha",
              f'XC Functional: {functional_label(data)}',
              f'K-Point {kpoints}'.replace('Point s:', 'Points:'),
              f"SCF Tolerance: {setting('minE.SCTolerance')}"]

    labels = sorted(key.split('.', 2)[1] for key in user
                    if key.startswith('ChemicalSpecies.') and key.endswith('.label_index'))
    if labels:
        lines += ['', '--- Atomic Details ---']
    for label in labels:
        prefix = f'ChemicalSpecies.{label}.'
        # Two species of one element can have different ion files.
        ion_name = user.get(prefix + 'ion_file', label + '.ion')
        ion = data['ion_files'].get(os.path.basename(ion_name))
        lines.append(
            f"{label}: Mass={user.get(prefix + 'atomic_mass', 'Unknown')}, "
            f"LFD Range={user.get(prefix + 'LFDRange', 'N/A')}, "
            f"Basis={get_basis_set_type(ion) if ion else 'Unknown'}, "
            f"Ion={ion_name}")

    if data['ion_files']:
        lines += ['', '--- Basis Sets ---']
        lines += [format_basis_set(ion) for ion in data['ion_files'].values()]
    return '\n'.join(lines) + '\n'
