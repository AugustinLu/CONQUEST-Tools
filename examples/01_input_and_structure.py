"""Read a Conquest_input and its structure, and write the structure back.

    python examples/01_input_and_structure.py [calculation_directory]

Shows the keywords of the input as CONQUEST reads them (spelling and case do
not matter), the structure as an ASE ``Atoms`` (in Angstrom), and writes a
copy of the coordinate file through ASE's ``conquest`` format.
"""

import argparse
import os

import ase.io

from conquest_tools.io import parse_conquest_input
from conquest_tools.io.input import (
    clean_species_label, distance_units, read_flag, species_labels,
)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='coords_copy.dat',
                        help='where to write the copy of the coordinates')
    args = parser.parse_args(argv)

    input_path = os.path.join(args.directory, 'Conquest_input')
    if not os.path.isfile(input_path):
        raise SystemExit('No Conquest_input in %s' % args.directory)
    keywords = parse_conquest_input(input_path)

    # Lookups ignore case and the '.', '_' and '-' separators, as CONQUEST does.
    print('Title:          ', keywords.get('io.title'))
    print('Run type:       ', keywords.get('AtomMove.TypeOfRun'))
    print('Grid cutoff:    ', keywords.get('Grid.GridCutoff'), 'Ha')
    print('k-point mesh:   ', *(keywords.get('Diag.MPMesh' + axis)
                                for axis in 'XYZ'))

    # The 'conquest-input' format reads the coordinate file the input names,
    # with the species labels of %block ChemicalSpeciesLabel.
    atoms = ase.io.read(input_path, format='conquest-input')
    print()
    print(atoms)
    print('Cell lengths (Angstrom):', atoms.cell.lengths().round(4))
    print('Lowest and highest atom along z (Angstrom): %.3f %.3f'
          % (atoms.positions[:, 2].min(), atoms.positions[:, 2].max()))

    # Write it back in CONQUEST's own format, with the units and the kind of
    # coordinates that the input announces.  Without atomic_order the writer numbers the species by atomic number,
    # which need not be the order of the input's ChemicalSpeciesLabel block;
    # pass that order so the copy can be used with the same input.
    labels = species_labels(keywords)
    order = [clean_species_label(labels[index])
             for index in sorted(labels, key=int)]
    # Two species of one element (NiU and NiD) cannot be told apart in an ASE
    # structure, and the writer refuses them.
    try:
        ase.io.write(args.output, atoms, format='conquest', atomic_order=order,
                     fractional=read_flag(keywords, 'IO.FractionalAtomicCoords', True),
                     units=distance_units(keywords.get('General.DistanceUnits') or 'Bohr'))
    except ValueError as error:
        raise SystemExit('Cannot write %s: %s' % (args.output, error))
    print('\nWrote', args.output, 'with species', order)


if __name__ == '__main__':
    main()
