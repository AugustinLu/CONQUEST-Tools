"""Console commands of the GUI and the viewers.

CONQUEST-tools can be installed without its graphical dependencies, and on
some older systems they install but cannot be loaded. These wrappers say so
in one message instead of a traceback; the calculator and the text tools do
not go through them.
"""
import importlib
import sys

GUI_PACKAGES = {"PySide6", "shiboken6", "pyqtgraph", "py3Dmol", "matplotlib", "psutil"}

NOT_INSTALLED = """\
This command needs {package}, which is not installed: CONQUEST-tools was
installed without the dependencies of its GUI and viewers. To add them, run

    python -m pip install PySide6 pyqtgraph py3Dmol matplotlib psutil pyarrow

The ASE calculator (conquest_tools), conquest-input-check and
conquest-structure-convert work without them.
"""

NOT_LOADABLE = """\
This command needs {package}, which is installed but cannot be loaded on this
system:

    {error}

This happens on systems older than the ones {package} is built for. The ASE
calculator (conquest_tools), conquest-input-check and
conquest-structure-convert do not need it and work here.
"""


def run(module_name):
    try:
        return importlib.import_module(module_name).main()
    except ImportError as error:
        package = (error.name or "").split(".")[0]
        if package not in GUI_PACKAGES:
            raise
        if isinstance(error, ModuleNotFoundError):
            sys.exit(NOT_INSTALLED.format(package=package))
        sys.exit(NOT_LOADABLE.format(package=package, error=error))


def gui():
    return run("conquest_gui.main")


def pdos():
    return run("conquest_gui.pdos_main")


def ldos():
    return run("conquest_gui.ldos_main")


def bands():
    return run("conquest_gui.bands_main")


def basis():
    return run("conquest_gui.basis_main")


def potential():
    return run("conquest_gui.potential_gui")
