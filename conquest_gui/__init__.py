"""CONQUEST-tools: the GUI and the viewers for CONQUEST calculations.

The parsers and the ASE calculator they are built on are in
``conquest_tools``, which does not import this package.
"""

from conquest_tools._version import __release_date__, __version__

__all__ = ["__version__", "__release_date__"]
