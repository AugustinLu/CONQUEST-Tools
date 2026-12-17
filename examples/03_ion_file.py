"""Read a CONQUEST .ion file and plot its pseudo-atomic orbitals.

    python examples/03_ion_file.py [path/to/element.ion] [-o paos.png]

Prints the basis set and pseudopotential summary, then plots every PAO.  The
radial functions in the file are R(r)/r^l, so they are multiplied by r^l
here to give the orbital itself.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conquest_tools.io import format_basis_set, get_basis_set_type, parse_ion_file

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab', 'Si.ion')
SHELL = 'spdfgh'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('ion_file', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='paos.png')
    args = parser.parse_args(argv)

    # It raises for a missing file and for one that is cut short.
    try:
        ion = parse_ion_file(args.ion_file)
    except (OSError, ValueError) as error:
        raise SystemExit('Cannot read the ion file: %s' % error)
    print('Element %s, mass %s, valence charge %s'
          % (ion.symbol, ion.mass, ion.valence_charge))
    print('Basis set type:', get_basis_set_type(ion))
    print(format_basis_set(ion))

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for pao in ion.paos:
        r = np.asarray(pao['r'])
        f = np.asarray(pao['f']) * r ** pao['l']
        label = '%d%s, zeta %d%s' % (pao['n'], SHELL[pao['l']], pao['z'],
                                     ' (polarisation)' if pao['is_pol'] else '')
        ax.plot(r, f, label=label)
    ax.axhline(0, color='0.6', lw=0.8)
    ax.set_xlabel('r (Bohr)')
    ax.set_ylabel('R(r)')
    ax.set_title('PAOs of %s' % ion.symbol)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
