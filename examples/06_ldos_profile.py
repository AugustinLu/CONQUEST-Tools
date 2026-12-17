"""Local DOS profile across a slab, with plain Matplotlib.

    python examples/06_ldos_profile.py [calculation_directory] [-o ldos.png]
        [--sigma-z 1.0] [--threshold 0.2]

Spreads each atom's projected DOS over a Gaussian along the normal of the
(0 0 1) planes, which gives a map of the states against depth and energy.
``conquest-ldos`` draws the same map with the structure on top; this script
shows the numbers behind it.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conquest_tools.ldos import compute_ldos, load_atomic_pdos, plane_coordinates

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab')


def vacuum_shift(z, period):
    """Origin shift (fraction of the period) that puts the vacuum at the edges.

    Positions along the profile are folded into one period, so a slab that
    crosses the cell boundary would appear split in two.  Moving the origin
    to the middle of the widest gap between atoms keeps the slab in one piece.
    """
    z = np.sort(z)
    gaps = np.diff(np.append(z, z[0] + period))
    widest = int(np.argmax(gaps))
    middle = z[widest] + gaps[widest] / 2
    return (1.0 - middle / period) % 1.0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='ldos.png')
    parser.add_argument('--sigma-z', type=float, default=1.0,
                        help='spatial Gaussian width in Angstrom')
    parser.add_argument('--threshold', type=float, default=0.2,
                        help='LDOS level of the local band edges, as a '
                             'fraction of the largest average')
    args = parser.parse_args(argv)

    try:
        data = load_atomic_pdos(args.directory)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print('%d atoms, species %s; energy broadening applied %.3f eV'
          % (data.n_atoms, ', '.join(data.species_labels),
             data.default_energy_sigma))

    atoms_z, period = plane_coordinates(data.fractional, data.lattice, 'c')
    shift = vacuum_shift(atoms_z, period)
    profile = compute_ldos(data, direction='c', sigma_z=args.sigma_z,
                           energy_window=(-6.0, 2.5), shift=shift)
    # profile.total: (n_positions, n_energies) in states/eV/Angstrom.
    print('Period %.3f A, %d positions x %d energies'
          % (profile.period, profile.positions.size, profile.energy.size))

    # The atoms' positions along the profile axis, with the same origin, give
    # the slab's extent; take its middle third, away from the surfaces.
    atoms_z, _ = plane_coordinates(data.fractional, data.lattice, 'c', shift)
    third = np.ptp(atoms_z) / 3
    middle = (atoms_z.min() + third, atoms_z.max() - third)

    # Local band edges: where the LDOS exceeds a fraction (threshold) of the
    # largest cell-averaged value.  They move with the threshold and both
    # broadenings, so compare them between regions, not with experiment.
    valence, conduction = profile.band_edges(threshold=args.threshold)
    surface = np.argmin(abs(profile.positions - atoms_z.min()))
    centre = np.argmin(abs(profile.positions - np.mean(middle)))
    for name, row in (('outer layer', surface), ('slab centre', centre)):
        print('%s (%.1f A): valence edge %.2f eV, conduction edge %.2f eV'
              % (name, profile.positions[row], valence[row], conduction[row]))
    print('(threshold %g)' % args.threshold)

    slice_dos = profile.layer_dos(middle)['Total']
    cell_dos = profile.layer_dos()['Total']

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(8, 3.8), gridspec_kw={'width_ratios': [3, 1]},
        sharey=True)
    left.pcolormesh(profile.positions, profile.energy, profile.total.T,
                    shading='auto', cmap='magma')
    left.plot(profile.positions, valence, 'c-', lw=1, label='local edges')
    left.plot(profile.positions, conduction, 'c-', lw=1)
    for edge in middle:
        left.axvline(edge, color='w', ls=':', lw=1)
    left.axhline(0, color='w', ls='--', lw=0.8)
    left.set_xlabel(profile.axis_label)
    left.set_ylabel('E - E$_F$ (eV)')
    left.legend(loc='upper left', fontsize=8)
    left.set_title('LDOS profile, sigma_z = %g A' % args.sigma_z)

    right.plot(cell_dos, profile.energy, 'k', lw=1, label='cell')
    right.plot(slice_dos, profile.energy, 'C1', lw=1.2, label='middle third')
    right.set_xlabel('DOS (states/eV)')
    right.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
