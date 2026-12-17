"""``conquest-pdos``: total and projected densities of states of CONQUEST."""

import argparse
import os
import sys

from ._app import application
from .pdos_gui import PDOSGUI


def main(argv=None):
    parser = argparse.ArgumentParser(prog="conquest-pdos", description="Total and projected densities of states of CONQUEST.")
    parser.add_argument("directory", nargs="?", default=None,
                        help="Calculation directory to load on start-up")
    parser.add_argument("--broadening", type=float, default=None,
                        help="Gaussian broadening sigma in eV (default: 0, or 0.1 for a "
                             "DOS made of individual states)")
    args, unknown = parser.parse_known_args(argv)
    if args.directory and not os.path.isdir(args.directory):
        parser.error(f"not a directory: {args.directory}")

    app = application(parser, unknown)
    window = PDOSGUI(initial_broadening=args.broadening)
    window.show()
    if args.directory:
        window.load_directory_path(args.directory)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
