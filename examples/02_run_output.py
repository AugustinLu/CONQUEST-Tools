"""Read the results and the SCF convergence of a Conquest_out.

    python examples/02_run_output.py [calculation_directory] [-o scf.png]

Tells whether the run finished, prints its energies, and plots the residual of
every SCF iteration, as the monitoring panel of the GUI does.  For a
relaxation or MD run the SCF cycles of all steps follow each other.
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from conquest_tools.io import (conquest_err, conquest_run_state,
                               parse_conquest_input,
                               parse_conquest_out_metrics,
                               read_conquest_results)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, 'data', 'si001_slab')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', nargs='?', default=DEFAULT)
    parser.add_argument('-o', '--output', default='scf.png')
    args = parser.parse_args(argv)

    # CONQUEST writes to the file IO.OutputFile names, Conquest_out by default.
    keywords = parse_conquest_input(os.path.join(args.directory, 'Conquest_input'))
    name = str(keywords.get('IO.OutputFile') or 'Conquest_out').strip()
    out = os.path.join(args.directory, name)
    if not os.path.isfile(out):
        raise SystemExit('No %s in %s' % (name, args.directory))

    # 'finished', 'aborted' or None (still running, or no end marker yet).
    print('Run state:', conquest_run_state(out))

    # Energies in eV, as ASE gives them.  A static run at IO.Iprint 1 prints
    # no forces, so they are not required here.
    try:
        results = read_conquest_results(out, require_forces=False)
    except conquest_err as error:
        print('No final energy yet:', error)
    else:
        print('DFT total energy: %.6f eV' % results['energy'])
        if 'free_energy' in results:
            print('Free energy:      %.6f eV' % results['free_energy'])

    # The parsed lines behind the GUI's monitoring panel; which lines depend
    # on the run type ('static', 'cg', 'sqnm' or 'md').
    run_type = str(keywords.get('AtomMove.TypeOfRun', 'static')).lower()
    metrics = parse_conquest_out_metrics(out, 'static')
    for key, value in metrics.get('summary', {}).items():
        print('%-22s %s' % (key, value))
    if not metrics.get('scf_residuals'):
        raise SystemExit('No SCF residuals in %s: IO.Iprint may be too low.' % out)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogy(range(1, len(metrics['scf_residuals']) + 1),
                metrics['scf_residuals'], 'o-')
    ax.set_xlabel('SCF iteration' if run_type == 'static'
                  else 'SCF iteration, all %s steps in turn' % run_type)
    ax.set_ylabel(metrics['scf_residual_label'])
    ax.set_title('SCF convergence (%s run)' % run_type)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print('\nWrote', args.output)


if __name__ == '__main__':
    main()
