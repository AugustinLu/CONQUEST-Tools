"""``conquest-bands``: band structures of CONQUEST, with their orbital projections."""

import argparse
import os
import sys

from ._app import application
from .bands_gui import BandStructureWindow


def main(argv=None):
    parser = argparse.ArgumentParser(prog="conquest-bands", description="Band structures of CONQUEST, with their orbital projections.")
    parser.add_argument("directory", nargs="?", default=None,
                        help="Calculation directory to load on start-up")
    args, unknown = parser.parse_known_args(argv)
    if args.directory and not os.path.isdir(args.directory):
        parser.error(f"not a directory: {args.directory}")

    app = application(parser, unknown)
    window = BandStructureWindow()
    window.show()
    if args.directory:
        window.load_directory_path(args.directory)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
