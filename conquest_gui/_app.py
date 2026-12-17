"""The Qt application of the commands."""

import sys

from PySide6.QtWidgets import QApplication


def application(parser, arguments):
    """The application, given the arguments ``parser`` does not know.

    Qt takes its own (``-platform``, ``-style``...) out of them; what is left
    is a mistake, and ends the command with the usual message.
    """
    app = QApplication.instance() or QApplication([sys.argv[0], *arguments])
    left = app.arguments()[1:]
    unknown = [argument for argument in arguments if argument in left]
    if unknown:
        parser.error('unrecognized arguments: ' + ' '.join(unknown))
    return app
