"""Conversion factors from CONQUEST's atomic units.

CONQUEST writes energies in Hartree and lengths in Bohr; the viewers and the
profiles work in eV and Angstrom.  The factors are the ones CONQUEST itself
uses: the CODATA 2014 values, in ``units.module.f90`` and in ``ase.units``.
"""

from ase.units import Bohr as BOHR_TO_ANGSTROM
from ase.units import Hartree as HARTREE_TO_EV

__all__ = ['BOHR_TO_ANGSTROM', 'HARTREE_TO_EV']
