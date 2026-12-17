"""Everything the main window shows of a calculation, read in one go."""

import os

from .input import clean_species_label, parse_conquest_input, species_labels
from .ion import parse_ion_file
from .structure import empty_structure, parse_structure_file


def _species_name(index, labels):
    """How the summary names a species: ``Si (as SiCQ)``, or ``Species 2``."""
    if index not in labels:
        # A bare index, or the chemical symbol of an XSF or XYZ file.
        return f'Species {index}' if str(index).isdigit() else str(index)
    label = labels[index]
    element = clean_species_label(label)
    return label if element == label else f'{element} (as {label})'


def combine_data(conquest_input_path, coords_path, ion_paths):
    """Parse the files of a calculation into one dict.

    ``input`` holds the settings, ``coords`` the structure, with the label and
    the element of every atom, ``species_summary`` the number of atoms of each
    species and ``ion_files`` the ion files, by file name.  Without a coordinate
    file there are no atoms.  Nor are there with one that does not exist or
    cannot be read, and ``errors`` says why, as for an ion file that cannot.
    """
    input_data = parse_conquest_input(conquest_input_path)
    errors = []
    coords = empty_structure()
    if coords_path:
        try:
            coords = parse_structure_file(coords_path, input_data,
                                          os.path.dirname(conquest_input_path))
        except (OSError, ValueError) as error:
            errors.append(str(error))

    labels = species_labels(input_data)
    for atom in coords['atoms']:
        index = atom['species_index']
        label = labels.get(index, f'X_{index}' if str(index).isdigit() else str(index))
        atom['species_label'] = label
        atom['clean_label'] = clean_species_label(label)

    ion_files = {}
    for path in ion_paths:
        try:
            ion_files[os.path.basename(path)] = parse_ion_file(path)
        except (OSError, ValueError) as error:
            errors.append(str(error))

    return {
        'input': input_data,
        'coords': coords,
        'species_summary': {_species_name(index, labels): count
                            for index, count in coords['species_counts'].items()},
        'ion_files': ion_files,
        'errors': errors,
    }
