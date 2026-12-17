"""CONQUEST-tools: the ASE calculator and the file parsers for CONQUEST.

    from conquest_tools import ConquestCalculator, ConquestProfile
    from conquest_tools.io import parse_conquest_input

This package imports only ASE and NumPy. The GUI and the viewers are in
``conquest_gui``, which is built on this package; nothing here imports it.
"""

from conquest_tools._version import __release_date__, __version__
from conquest_tools.calculator import (
    Conquest,
    ConquestCalculator,
    ConquestProfile,
    ConquestTemplate,
)

__all__ = [
    'Conquest',
    'ConquestCalculator',
    'ConquestProfile',
    'ConquestTemplate',
    '__release_date__',
    '__version__',
]
