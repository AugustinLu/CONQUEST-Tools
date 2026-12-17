"""``conquest-structure-convert``: any structure ASE reads, as a coordinate file."""

import argparse
import io
import os
import sys

import ase.io
import numpy as np

from conquest_tools.io import parse_conquest_input, write_conquest
from conquest_tools.io.input import (
    clean_species_label, distance_units, read_flag, species_labels,
)


def species_order(atoms, input_data):
    """Elements in the order of their CONQUEST species index.

    The order is that of ``ChemicalSpeciesLabel`` in the input, whose labels
    may be ones such as ``SiCQ`` or ``O_1``, and alphabetical without that
    block.
    """
    labels = species_labels(input_data)
    if not labels:
        return sorted(set(atoms.get_chemical_symbols()))
    if sorted(labels) != sorted(str(index) for index in range(1, len(labels) + 1)):
        raise ValueError('the species of ChemicalSpeciesLabel are not numbered from 1 '
                         f'to {len(labels)}')
    return [clean_species_label(labels[index]) for index in sorted(labels, key=int)]


def check_cell(atoms):
    """Refuse a cell that CONQUEST refuses (io_module.f90)."""
    if atoms.cell.rank != 3:
        raise ValueError('the file gives no cell (a plain XYZ file has none); use a CIF, '
                         'or an extended XYZ with Lattice="ax ay az bx by bz cx cy cz"')
    cell = np.asarray(atoms.cell)
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-8:
        raise ValueError('the cell is not orthorhombic with its vectors along x, y and z, '
                         'the only cell CONQUEST supports; use a conventional cell or a '
                         'supercell that is')


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="conquest-structure-convert",
        description="Convert a structure file to CONQUEST's coordinate format.")
    parser.add_argument("input_file",
                        help="Structure file in any format ASE reads (.cif, .xyz, ...)")
    parser.add_argument("-o", "--output", default="coords.dat",
                        help="Coordinate file to write (default: coords.dat)")
    parser.add_argument("--cartesian", action="store_true",
                        help="Write Cartesian coordinates, whatever the input file says "
                             "(default: as its IO.FractionalAtomicCoords)")
    parser.add_argument("--conquest-input", default="Conquest_input",
                        help="Input file that gives the species order, the units and the "
                             "kind of coordinates (default: Conquest_input; alphabetical "
                             "order, Bohr and fractional when it is absent)")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.input_file):
        sys.exit(f"Error: input file '{args.input_file}' not found.")
    try:
        atoms = ase.io.read(args.input_file)
    except Exception as error:  # ASE raises many types for a file it cannot read.
        sys.exit(f"Error: ASE cannot read '{args.input_file}': {error}")

    input_data = parse_conquest_input(args.conquest_input)
    try:
        check_cell(atoms)
        order = species_order(atoms, input_data)
        units = distance_units(input_data.get('General.DistanceUnits') or 'Bohr')
    except ValueError as error:
        sys.exit(f"Error: {error}.")
    input_is_fractional = read_flag(input_data, 'IO.FractionalAtomicCoords', True)
    fractional = input_is_fractional and not args.cartesian

    absent = sorted(set(atoms.get_chemical_symbols()) - set(order))
    if absent:
        sys.exit(f"Error: {', '.join(absent)} is not among the species of "
                 f"'{args.conquest_input}' ({', '.join(order)}).")
    repeated = sorted({element for element in atoms.get_chemical_symbols()
                       if order.count(element) > 1})
    if repeated:
        sys.exit(f"Error: '{args.conquest_input}' has several species of "
                 f"{', '.join(repeated)}, and '{args.input_file}' does not say which atom "
                 "is of which. Use an input with one species of each element, then edit "
                 "the species column of the coordinate file.")

    # Written in memory first, so that an error leaves no partial file.
    text = io.StringIO()
    try:
        write_conquest(text, atoms, atomic_order=order, fractional=fractional,
                        units=units)
    except ValueError as error:
        sys.exit(f"Error: {error}")
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(text.getvalue())

    kind = 'fractional' if fractional else 'Cartesian'
    print(f"Wrote '{args.output}' ({len(atoms)} atoms, {kind} coordinates, "
          f"lengths in {units.capitalize()}, species "
          + ", ".join(f"{index} = {element}" for index, element in enumerate(order, 1)) + ").")
    if input_is_fractional and not fractional:
        # CONQUEST defaults IO.FractionalAtomicCoords to T, so without this
        # keyword it reads the columns as fractions of the cell.
        print("Add 'IO.FractionalAtomicCoords F' to your Conquest_input, or CONQUEST "
              "will read these Cartesian coordinates as fractional ones.")


if __name__ == "__main__":
    main()
