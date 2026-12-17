"""``conquest-gui``: the main window."""

import argparse
import sys

from ._app import application
from .gui import ConquestGUI


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="conquest-gui",
        description="Prepare, run and follow CONQUEST calculations.")
    _, unknown = parser.parse_known_args(argv)
    app = application(parser, unknown)
    window = ConquestGUI()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
