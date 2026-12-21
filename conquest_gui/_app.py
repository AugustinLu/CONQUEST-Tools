"""The Qt application of the commands."""

import os
import sys

import PySide6
from PySide6.QtWidgets import QApplication


def conda_webengine_files(prefix=sys.base_prefix, pyside=os.path.dirname(PySide6.__file__)):
    """Where conda-forge keeps the files of Qt WebEngine on Windows.

    Returns the environment variables that name them, empty when Qt is not of
    that kind: pip's PySide6 has them all in its own folder.  conda-forge
    spreads them over ``Library``, where the process that draws a page does
    not find them by itself and crashes.
    """
    library = os.path.join(prefix, 'Library')
    if (os.path.isfile(os.path.join(pyside, 'QtWebEngineProcess.exe'))
            or not os.path.isfile(os.path.join(library, 'lib', 'qt6', 'QtWebEngineProcess.exe'))):
        return {}
    share = os.path.join(library, 'share', 'qt6')
    folders = {'QTWEBENGINE_RESOURCES_PATH': os.path.join(share, 'resources'),
               'QTWEBENGINE_LOCALES_PATH': os.path.join(share, 'translations',
                                                        'qtwebengine_locales')}
    return {name: folder for name, folder in folders.items() if os.path.isdir(folder)}


def application(parser, arguments):
    """The application, given the arguments ``parser`` does not know.

    Qt takes its own (``-platform``, ``-style``...) out of them; what is left
    is a mistake, and ends the command with the usual message.
    """
    for name, folder in conda_webengine_files().items():
        os.environ.setdefault(name, folder)
    app = QApplication.instance() or QApplication([sys.argv[0], *arguments])
    left = app.arguments()[1:]
    unknown = [argument for argument in arguments if argument in left]
    if unknown:
        parser.error('unrecognized arguments: ' + ' '.join(unknown))
    return app
