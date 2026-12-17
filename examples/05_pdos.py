"""Projected density of states from the wavefunction coefficients.

    python examples/05_pdos.py [calculation_directory] [-o pdos.png]
        [--sigma 0.1]

Uses a Monkhorst-Pack run that wrote ``Process*WF.dat`` and
``ProcessSij*WF.dat``; PostProcessCQ is not needed.  The DOS is split by
angular momentum and Gaussian broadened.  A non-spin-polarised run counts
both spins, so the total integrates to two states per band; a spin-polarised
run is drawn with spin up above the axis and spin down below it.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conquest_tools.io.bands import load_band_structure

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab')

# np.trapz was renamed np.trapezoid in NumPy 2.0.
integrate = getattr(np, 'trapezoid', None) or np.trapz


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='pdos.png')
    parser.add_argument('--sigma', type=float, default=0.1,
                        help='Gaussian broadening in eV')
    args = parser.parse_args(argv)

    try:
        bands = load_band_structure(args.directory)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
    if not bands.is_brillouin_zone_sample():
        raise SystemExit('%s is a band-structure path, not a k-point mesh: '
                         'it gives no density of states.' % args.directory)
    if not bands.has_projections:
        raise SystemExit('No projection in %s: the run needs IO.outputWF T and '
                         'IO.write_proj_DOS T, and the .ion files beside it.'
                         % args.directory)

    # Energies relative to the Fermi level.  The projected curves cover only
    # the bands within the IO.min_wf_E / IO.max_wf_E window of the run
    # (-6.8 to +2.7 eV for the example data); the total covers every band.
    # The grid returned extends a few sigma beyond the window.
    low, high = -6.0, 2.5

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for spin in range(bands.n_spins):
        grid, curves = bands.density_of_states(
            sigma=args.sigma, grouping='angular_momentum', window=(low, high),
            spin=spin)
        occupied = (grid >= low) & (grid <= 0)
        sign = -1 if spin == 1 else 1
        channel = '' if bands.n_spins == 1 else ('up', 'down')[spin]
        for number, (name, curve) in enumerate(curves.items()):
            style = (dict(color='k', lw=1.5) if name == 'Total'
                     else dict(color='C%d' % number, lw=1.2))
            ax.plot(grid, sign * curve, label=name if spin == 0 else None,
                    **style)
            print('%-6s %-4s %6.2f states between %g and 0 eV'
                  % (name, channel,
                     integrate(curve[occupied], grid[occupied]), low))
    ax.axvline(0, color='k', ls='--', lw=0.8)
    if bands.n_spins == 2:
        ax.axhline(0, color='k', lw=0.6)
    ax.set_xlim(low, high)
    ax.set_xlabel('E - E$_F$ (eV)')
    ax.set_ylabel('DOS (states/eV)')
    ax.set_title('DOS by angular momentum, sigma = %g eV' % args.sigma)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
