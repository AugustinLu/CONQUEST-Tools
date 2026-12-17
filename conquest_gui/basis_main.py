"""``conquest-basis``: the basis functions and potentials of ion files.

With ``--save`` it writes the plots and exits without creating any Qt object,
so it runs on a machine without a display.
"""

import argparse
import os
import sys

from conquest_tools.io.ion import parse_ion_file


def build_parser():
    parser = argparse.ArgumentParser(
        prog="conquest-basis",
        description="Plot the PAOs, projectors and potentials of CONQUEST ion files.")
    parser.add_argument("ion_files", nargs="*", help="Ion files to analyze")
    parser.add_argument("--save", action="store_true",
                        help="Save the plots in the current directory and exit")
    parser.add_argument("--raw-pao", action="store_true",
                        help="With --save, plot the stored PAO table f(r) without the "
                             "r**l factor (the Gaussian-fitting form used in the "
                             "CONQUEST tutorials)")
    return parser


def save_plots(path, raw_pao=False):
    """Write the plots of one ion file; returns the names of the files."""
    from .basis_plot import draw_kbs, draw_paos, draw_potentials, save_figure

    ion = parse_ion_file(path)
    stem = os.path.splitext(os.path.basename(path))[0]
    written = []
    if ion.paos:
        save_figure(draw_paos, f"{stem}_PAOs.png", ion.paos, raw=raw_pao)
        written.append(f"{stem}_PAOs.png")
    if ion.kbs:
        save_figure(draw_kbs, f"{stem}_KBs.png", ion.kbs)
        written.append(f"{stem}_KBs.png")
    if ion.vna or ion.vlocal or ion.core:
        save_figure(draw_potentials, f"{stem}_Potentials.png", ion.vna, ion.vlocal, ion.core)
        written.append(f"{stem}_Potentials.png")
    return written


def main(argv=None):
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    missing = [path for path in args.ion_files if not os.path.isfile(path)]
    for path in missing:
        print(f"File not found: {path}", file=sys.stderr)

    if args.save:
        if unknown:
            parser.error("unrecognized arguments: " + " ".join(unknown))
        if not args.ion_files:
            parser.error("--save needs at least one ion file")
        failed = bool(missing)
        for path in args.ion_files:
            if path in missing:
                continue
            try:
                written = save_plots(path, args.raw_pao)
            except ValueError as error:
                print(error, file=sys.stderr)
                failed = True
                continue
            for name in written:
                print(f"Wrote {name}")
        return int(failed)

    from ._app import application
    from .basis_gui import ConquestBasisGUI

    app = application(parser, unknown)
    window = ConquestBasisGUI()
    for path in args.ion_files:
        if path not in missing:
            window.add_ion_tab(path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
