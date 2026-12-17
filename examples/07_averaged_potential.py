"""Planar-averaged potential of a slab and its vacuum level.

    python examples/07_averaged_potential.py [calculation_directory]
        [-o potential.png]

Reads ``AveragedPotential.dat`` (``SC.OutputAveragePotential T``), converts
the grid index to a position along the surface normal (``SC.SurfaceNormal``,
default z), and estimates the vacuum level on each side of the slab as the
mean potential where the density vanishes.  The potential is the one
CONQUEST writes, converted to eV, including the dipole correction when
``SC.SurfaceDipoleCorrection T`` applied one.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ase.units import Hartree

from conquest_tools.io import (parse_conquest_input, read_averaged_potential,
                               read_cell_and_positions)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab')


def low_density_regions(density, fraction=1e-6):
    """Index ranges of the periodic runs of points with almost no density."""
    empty = np.asarray(density) < fraction * np.max(density)
    if empty.all() or not empty.any():
        return []
    # Start at a filled point so that a run across the cell boundary is one.
    start = int(np.argmin(empty))
    order = np.roll(np.arange(empty.size), -start)
    regions, current = [], []
    for index in order:
        if empty[index]:
            current.append(index)
        elif current:
            regions.append(np.array(current))
            current = []
    if current:
        regions.append(np.array(current))
    return regions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='potential.png')
    args = parser.parse_args(argv)

    path = os.path.join(args.directory, 'AveragedPotential.dat')
    if not os.path.isfile(path):
        raise SystemExit('No AveragedPotential.dat in %s: the run needs '
                         'SC.OutputAveragePotential T.' % args.directory)
    profile = read_averaged_potential(path)
    print('%d grid points, dipole correction: %s'
          % (profile.npoints, profile.has_dipole_correction))

    # The file gives grid indices along SC.SurfaceNormal.  CONQUEST cells are
    # orthorhombic, so that axis has the length of the matching cell vector.
    input_path = os.path.join(args.directory, 'Conquest_input')
    if not os.path.isfile(input_path):
        raise SystemExit('No Conquest_input in %s: the axis and the units of '
                         'the profile come from it.' % args.directory)
    keywords = parse_conquest_input(input_path)
    normal = str(keywords.get('SC.SurfaceNormal', 'z')).strip().lower()
    if normal not in ('x', 'y', 'z'):
        raise SystemExit('Unexpected SC.SurfaceNormal %r' % normal)
    axis = 'xyz'.index(normal)
    # CONQUEST writes the file at the end of the run, so the cell is the final
    # one of a relaxation (coord_next.dat), in Angstrom here.
    try:
        cell, _, _ = read_cell_and_positions(args.directory)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
    if not np.allclose(cell, np.diag(np.diag(cell))):
        raise SystemExit('This example assumes an orthorhombic cell.')
    length = cell[axis, axis]
    position = (np.asarray(profile.point) - 1) * length / profile.npoints

    potential = np.asarray(profile.potential) * Hartree          # eV
    density = np.asarray(profile.density)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(position, potential, 'C0', label='potential')
    regions = []
    for region in low_density_regions(density):
        # A dipole correction puts a step in the vacuum: split the region
        # there, so that each face of the slab gets its own level.
        steps = np.abs(np.diff(potential[region]))
        if steps.size and steps.max() > 0.05:
            cut = int(np.argmax(steps)) + 1
            regions.extend([region[:cut], region[cut:]])
        else:
            regions.append(region)
    if not regions:
        print('No point with vanishing density: no vacuum region.')
    for number, region in enumerate(regions, 1):
        level = potential[region].mean()
        spread = np.ptp(potential[region])
        # A region may run across the cell boundary: give its two ends.
        print('Vacuum region %d: from %.1f to %.1f A, %d points, level '
              '%.3f eV (spread %.4f eV)'
              % (number, position[region[0]], position[region[-1]],
                 region.size, level, spread))
        ax.plot(position[region], np.full(region.size, level), 'k:', lw=1)
    if len(regions) == 2:
        print('Step between the two vacuum levels: %.3f eV'
              % abs(potential[regions[0]].mean() - potential[regions[1]].mean()))
    ax.set_xlabel('%s (Angstrom)' % normal)
    ax.set_ylabel('V (eV)', color='C0')
    twin = ax.twinx()
    twin.plot(position, density, 'C1', lw=1, label='density')
    twin.set_ylabel('density (e/Bohr$^3$)', color='C1')
    ax.set_title('Planar-averaged potential and density')
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
