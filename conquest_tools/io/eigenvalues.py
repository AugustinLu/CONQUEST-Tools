"""Reader for ``eigenvalues.dat``, shared by the band and the DOS parsers."""

import os
import re

import numpy as np

from ..units import BOHR_TO_ANGSTROM
from ._text import fortran_float, read_text


def parse_eigenvalues(filepath):
    """Read ``eigenvalues.dat``.

    CONQUEST writes k-points already converted to Cartesian reciprocal
    coordinates in bohr^-1 (``two*pi*frac/rcell`` in
    ``src/initial_read_module.f90``); they are returned here in inverse
    Angstrom.  Eigenvalues and Fermi levels stay in Hartree.  CONQUEST 1.6
    adds an occupancy column to every eigenvalue row; older two-column files
    remain supported and return ``NaN`` occupancies.

    Returns ``None`` for a file that is absent, incomplete or something else.
    """
    if not os.path.exists(filepath):
        return None

    lines = [line for line in read_text(filepath).splitlines() if line.strip()]
    header = re.search(r'^\s*#\s*(\d+)\s+eigenvalues\s+(\d+)\s+kpoints',
                       '\n'.join(lines), re.IGNORECASE | re.MULTILINE)
    if header is None:
        return None
    n_bands, n_kpoints = int(header.group(1)), int(header.group(2))

    fermi_line = next((line for line in lines if re.match(r'\s*#\s*Ef\s*:', line, re.IGNORECASE)), None)
    if fermi_line is None:
        return None
    fermi = [fortran_float(value) for value in
             re.findall(r'[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?', fermi_line.split(':', 1)[1])]
    if not fermi:
        return None
    n_spins = len(fermi)

    data_lines = [line for line in lines if not line.lstrip().startswith('#')]
    kpoints = np.zeros((n_kpoints, 3))
    weights = np.zeros(n_kpoints)
    eigenvalues = np.zeros((n_spins, n_kpoints, n_bands))
    occupations = np.full((n_spins, n_kpoints, n_bands), np.nan)

    index = 0
    try:
        for spin in range(n_spins):
            for kpoint in range(n_kpoints):
                parts = data_lines[index].split()
                index += 1
                point = [fortran_float(value) for value in parts[1:5]]
                if int(parts[0]) != kpoint + 1 or len(point) != 4:
                    return None
                # The k-points are repeated for the second spin.
                if spin and point != [*kpoints[kpoint], weights[kpoint]]:
                    return None
                kpoints[kpoint], weights[kpoint] = point[:3], point[3]
                for band in range(n_bands):
                    parts = data_lines[index].split()
                    index += 1
                    if int(parts[0]) != band + 1:
                        return None
                    eigenvalues[spin, kpoint, band] = fortran_float(parts[1])
                    if len(parts) >= 3:
                        occupations[spin, kpoint, band] = fortran_float(parts[2])
    except (IndexError, ValueError):
        return None

    return {
        'n_bands': n_bands,
        'n_kpoints': n_kpoints,
        'n_spins': n_spins,
        'fermi_level': np.array(fermi),
        'kpoints_cartesian': kpoints / BOHR_TO_ANGSTROM,
        'kpoint_weights': weights,
        'eigenvalues': eigenvalues,
        'occupations': occupations,
    }
