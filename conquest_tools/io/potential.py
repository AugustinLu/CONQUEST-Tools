"""Reader and small analysis helpers for CONQUEST's averaged potential file."""

import os
import re

import numpy as np


class AveragedPotential:
    """Planar-averaged quantities written by ``SC.OutputAveragePotential``."""

    def __init__(self, point, potential, density, dipole=None):
        self.point = np.asarray(point, dtype=float)
        self.potential = np.asarray(potential, dtype=float)
        self.density = np.asarray(density, dtype=float)
        self.dipole = None if dipole is None else np.asarray(dipole, dtype=float)

    @property
    def has_dipole_correction(self):
        return self.dipole is not None

    @property
    def corrected_potential(self):
        """The potential column, which includes the applied correction."""
        return self.potential

    @property
    def uncorrected_potential(self):
        """Reconstruct the potential before the separately printed correction."""
        if self.dipole is None:
            return self.potential
        return self.potential - self.dipole

    @property
    def npoints(self):
        return self.point.size


def read_averaged_potential(filepath):
    """Read a 3- or 4-column ``AveragedPotential.dat`` file.

    CONQUEST writes point number, potential and density, with a fourth
    dipole-potential column when ``SC.SurfaceDipoleCorrection T`` is active.
    Fortran ``D`` exponents and blank/comment lines are accepted.
    """
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"Averaged potential file not found: {filepath}")

    rows = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            clean = line.strip()
            if not clean or clean.startswith("#"):
                continue
            fields = clean.split()
            if len(fields) not in (3, 4):
                raise ValueError(
                    f"Expected 3 or 4 columns in averaged potential at line {line_number}")
            try:
                values = [float(re.sub(r"[dD]", "E", field)) for field in fields]
            except ValueError:
                raise ValueError(f"Invalid averaged potential row at line {line_number}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite averaged potential value at line {line_number}")
            rows.append(values)

    if not rows:
        raise ValueError(f"No data rows found in {filepath}")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Averaged potential rows do not have a consistent column count")

    values = np.asarray(rows, dtype=float)
    if not np.array_equal(values[:, 0], np.arange(1, len(rows) + 1)):
        raise ValueError("Averaged potential grid points must be consecutive starting at 1")
    return AveragedPotential(
        values[:, 0], values[:, 1], values[:, 2],
        values[:, 3] if values.shape[1] >= 4 else None,
    )
