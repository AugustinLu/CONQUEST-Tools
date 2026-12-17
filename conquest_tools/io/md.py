"""Reader for ``md.stats``, the per-step record of a molecular dynamics run."""

import math
import os

from ._text import fortran_float, read_text

# Header names of md_model_module.f90 and the names they get here.
_COLUMNS = {
    'step': 'steps',
    'pe': 'potential_energy',
    'ke': 'kinetic_energy',
    'thermostat': 'thermostat_energy',
    'barostat': 'barostat_energy',
    'pv': 'pv',
    "h'": 'conserved_energy',
    't': 'temperature',
    'p': 'pressure',
    'v': 'volume',
}

# The columns depend on the ensemble, and their number tells which it is.  A
# restart appends its rows without a header, so the rows have to say it.
_LAYOUTS = {len(columns): columns for columns in (
    ('step', 'pe', 'ke', "h'", 't', 'p'),                                      # nve
    ('step', 'pe', 'ke', 'thermostat', "h'", 't', 'p'),                        # nvt
    ('step', 'pe', 'ke', 'barostat', 'pv', "h'", 't', 'p', 'v'),               # nph
    ('step', 'pe', 'ke', 'thermostat', 'barostat', 'pv', "h'", 't', 'p', 'v'),  # npt
)}


def read_conquest_md_stats(filepath):
    """The columns of ``md.stats``, as lists of one value per step.

    The keys are ``steps``, ``potential_energy``, ``kinetic_energy``,
    ``conserved_energy``, ``temperature`` and ``pressure``, with
    ``thermostat_energy``, ``barostat_energy``, ``pv`` and ``volume`` when the
    ensemble has them.  Energies are in Hartree, temperatures in K, the
    pressure in GPa and the volume in Bohr^3, as CONQUEST writes them.

    ``conserved_energy`` is CONQUEST's ``H'``, the constant of motion: the
    total energy plus what the thermostat and the barostat hold, and ``pV`` at
    constant pressure.  It is not the total energy, which is
    ``potential_energy + kinetic_energy``.

    A file that is absent, or has no complete row yet, gives empty lists.  A
    row that is still being written is left out.  When a restart changed the
    ensemble, a column that some rows do not have is ``nan`` for them.
    """
    rows = []
    if os.path.exists(filepath):
        # What follows the last line end is still being written.
        for line in read_text(filepath).split('\n')[:-1]:
            fields = line.split()
            if len(fields) not in _LAYOUTS or fields[0].lower() == 'step':
                continue
            try:
                values = [fortran_float(field) for field in fields]
            except ValueError:
                continue
            rows.append(dict(zip(_LAYOUTS[len(fields)], values)))

    present = [name for name in _COLUMNS
               if (any(name in row for row in rows) if rows else name in _LAYOUTS[6])]
    data = {_COLUMNS[name]: [row.get(name, math.nan) for row in rows] for name in present}
    data['steps'] = [int(step) for step in data['steps']]
    return data
