"""Plot a projected ("fat") band structure without the GUI.

    python examples/04_band_structure.py [calculation_directory] [-o bands.png]
        [--orbital p] [--spin 0]

Needs ``eigenvalues.dat`` from a run along k-point lines
(``Diag.KspaceLines T``); the projection also needs the ``Process*WF.dat``
and ``ProcessSij*WF.dat`` files (``IO.outputWF T``, ``IO.write_proj_DOS T``).
The default is the 8-atom silicon cell the tests use, along
Gamma-X-M-Gamma-R.  That fixture is run self-consistently on the path and
wrote coefficients only within 0.06 Ha of the Fermi level, so it shows the
tools, not a publishable band structure.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conquest_tools.io.bands import load_band_structure

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, os.pardir, 'tests', 'test_si_cubic')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='bands.png')
    parser.add_argument('--orbital', default='p', choices=['s', 'p', 'd', 'f'],
                        help='angular momentum whose weight colours the bands')
    parser.add_argument('--spin', type=int, default=0, choices=[0, 1],
                        help='spin channel of a spin-polarised run')
    args = parser.parse_args(argv)

    try:
        bands = load_band_structure(args.directory)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    if not bands.is_kpoint_path:
        raise SystemExit('%s sampled a k-point mesh, not lines: plot its DOS '
                         '(05_pdos.py) instead.' % args.directory)
    if args.spin >= bands.n_spins:
        raise SystemExit('This run has one spin channel; leave out --spin.')
    spin = args.spin
    print('k-points: %d, bands: %d, spins: %d'
          % (len(bands.kpath), bands.energies.shape[2], bands.n_spins))
    print('Fermi level: %.4f eV' % bands.fermi_level[min(spin, bands.fermi_level.size - 1)])

    fig, ax = plt.subplots(figsize=(5, 4))
    # Every band as a grey line, energies relative to the Fermi level.  Each
    # segment of the path is drawn on its own, so that two lines that do not
    # meet in k-space are not joined.
    energies = bands.energies_relative(spin=spin)
    for start, end in bands.segments:
        ax.plot(bands.kpath[start:end + 1], energies[start:end + 1],
                color='0.75', lw=1)

    if bands.has_projections:
        # Mulliken weight of one angular momentum, for the bands CONQUEST
        # wrote coefficients for: shape (n_kpoints, n_projected_bands).
        # Mulliken shares can be slightly negative; the marker size cannot.
        weight = bands.get_weights(mode='orbital', target=args.orbital, spin=spin)
        size = 60 * np.clip(np.nan_to_num(weight), 0, None)
        energy = bands.projected_energies(spin=spin)
        for band in range(energy.shape[1]):
            points = ax.scatter(bands.kpath, energy[:, band], s=size[:, band],
                                c=weight[:, band], cmap='viridis',
                                vmin=0, vmax=1, zorder=3)
        fig.colorbar(points, ax=ax, label='%s weight' % args.orbital)
    else:
        print('No wavefunction files: plain bands only '
              '(set IO.outputWF T and IO.write_proj_DOS T to colour them).')

    for x, label in bands.ticks:
        ax.axvline(x, color='0.85', lw=0.8)
    ax.set_xticks([x for x, _ in bands.ticks])
    ax.set_xticklabels([label for _, label in bands.ticks])
    ax.axhline(0, color='k', ls='--', lw=0.8)
    ax.set_xlim(bands.kpath[0], bands.kpath[-1])
    ax.set_ylim(-13, 6)
    ax.set_ylabel('E - E$_F$ (eV)')
    title = 'Band structure, %s character' % args.orbital
    if bands.n_spins == 2:
        title += ', spin %s' % ('up', 'down')[spin]
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
