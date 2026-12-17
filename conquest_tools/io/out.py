"""What the main window follows in ``Conquest_out`` while a run is going.

:mod:`conquest_tools.io.ase_io` reads the final results of a finished run, for
the calculator; this module reads the history, and tolerates an output that is
still being written.
"""

import os
import re

from ..units import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from ._text import fortran_float, read_text
from .md import read_conquest_md_stats

RUN_FINISHED = 'finished'
RUN_ABORTED = 'aborted'

_NUMBER = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'


# end_comms writes this as the very last line of a completed run.
_FINISHED_MARKER = 'Total run time was:'
# cq_abort writes this before MPI_Abort.
_ABORTED_MARKER = 'Error in process'


def conquest_run_state(filepath, tail_bytes=16384):
    """Whether the CONQUEST run writing ``filepath`` has ended.

    Returns ``RUN_FINISHED`` once the closing run-time line is present,
    ``RUN_ABORTED`` when CONQUEST reported a fatal error, and ``None``
    otherwise (still running, killed from outside, or no file).  Only the end
    of the file is read, so this stays cheap on long MD logs.
    """
    try:
        with open(filepath, 'rb') as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - tail_bytes))
            tail = f.read().decode('utf-8', errors='replace')
    except OSError:
        return None

    if _FINISHED_MARKER in tail:
        return RUN_FINISHED
    if _ABORTED_MARKER in tail:
        return RUN_ABORTED
    return None


# In Hartree and Bohr, the units CONQUEST prints after a number
# (General.EnergyUnits, General.DistanceUnits).  No unit means atomic units.
_ENERGY_UNITS = {'': 1.0, 'ha': 1.0, 'ry': 0.5, 'ev': 1.0 / HARTREE_TO_EV}
_LENGTH_UNITS = {'': 1.0, 'a0': 1.0, 'a': 1.0 / BOHR_TO_ANGSTROM}
_ENERGY = rf'({_NUMBER})[ \t]*(Ha|Ry|eV|)(?![\w.])'
_FORCE = rf'({_NUMBER})[ \t]*(?:(Ha|Ry|eV)/(a0|A)|)(?![\w./])'

#: Values of AtomMove.TypeOfRun for which CONQUEST relaxes the structure.
#: ``pulay`` is another name of ``sqnm`` (initial_read_module.f90).
RELAXATION_RUNS = ('cg', 'sqnm', 'lbfgs', 'pulay')


def run_type_of(input_data):
    """``AtomMove.TypeOfRun`` in lower case; CONQUEST's default is ``static``."""
    return str(input_data.get('AtomMove.TypeOfRun') or 'static').strip().lower()


def parse_conquest_out_metrics(filepath, run_type, directory=None):
    """The history of a run: what the dashboard of the main window plots.

    ``run_type`` is a value of ``AtomMove.TypeOfRun``.  Every run has a
    ``summary``, its latest results as text.  A static run adds its SCF
    residuals (``scf_*``), a relaxation its energies, forces and stresses
    (``geometry_*``), and a molecular dynamics run the columns of ``md.stats``
    under ``md``, see :func:`~conquest_tools.io.md.read_conquest_md_stats`;
    without that file, the few of them the output itself has.  ``md.stats`` is
    looked for in ``directory``, where CONQUEST ran: that of ``filepath`` unless
    ``IO.OutputFile`` names another.
    A file that does not exist gives an empty dict.
    """
    if not os.path.exists(filepath):
        return {}
    text = read_text(filepath)
    data = {'summary': _parse_output_summary(text)}
    if run_type == 'static':
        data.update(_parse_scf_metrics(text))
    elif run_type in RELAXATION_RUNS:
        data.update(_parse_geometry_metrics(text))
    elif run_type == 'md':
        data['md'] = read_conquest_md_stats(
            os.path.join(os.path.dirname(filepath) if directory is None else directory,
                         'md.stats'))
        if not data['md']['steps']:
            data['md'] = _parse_md_metrics(text)
    return data


def _hartree(value, unit):
    return fortran_float(value) * _ENERGY_UNITS[unit.lower()]


def _hartree_per_bohr(value, energy_unit, length_unit):
    return (fortran_float(value) * _ENERGY_UNITS[(energy_unit or '').lower()]
            / _LENGTH_UNITS[(length_unit or '').lower()])


def _parse_scf_metrics(text):
    """The residual of every SCF iteration, and what kind of residual it is."""
    matches = re.findall(
        rf"PulayMixSC:[ \t]+Pulay iteration[ \t]+(\d+)[ \t]+"
        rf"(RMS )?residual:[ \t]+({_NUMBER})[ \t]*$", text, re.MULTILINE)
    only_rms = bool(matches) and all(rms for _, rms, _ in matches)
    return {
        'scf_iterations': [int(iteration) for iteration, _, _ in matches],
        'scf_residuals': [fortran_float(residual) for _, _, residual in matches],
        'scf_residual_label': 'RMS Residual' if only_rms else 'Residual',
    }


def _parse_md_metrics(text):
    """The energies and temperatures of the ``MD step`` records."""
    records = re.findall(
        rf"MD step:[ \t]+(\d+)[ \t]+KE:[ \t]+{_ENERGY}[ \t]+"
        rf"IntEnergy:[ \t]+{_ENERGY}[ \t]+TotalEnergy:.*"
        rf"(?:\n[ \t]*Ionic temperature[ \t]*:[ \t]+({_NUMBER})[ \t]+K)?", text)
    data = {
        'steps': [int(record[0]) for record in records],
        'kinetic_energy': [_hartree(*record[1:3]) for record in records],
        'potential_energy': [_hartree(*record[3:5]) for record in records],
    }
    if records and all(record[5] for record in records):
        data['temperature'] = [fortran_float(record[5]) for record in records]
    return data


def _parse_geometry_metrics(text):
    """Read each geometry record once; force and stress can occur separately.

    Energies are returned in Ha, forces in Ha/a0 and stresses in GPa.  The
    records of ``lbfgs`` (control.f90) have no units: they are in Ha and Ha/a0.

    Use a continuous step index because cell/position optimization phases may
    restart their printed iteration numbers.
    """
    data = {key: [] for key in (
        'geometry_iterations', 'geometry_energies', 'geometry_forces', 'geometry_forces_x',
        'geometry_forces_y', 'geometry_stresses_x', 'geometry_stresses_y')}
    structured = False
    for line in text.splitlines(keepends=True):
        if not re.search(r"GeomOpt [+-] Iter:[ \t]+\d+\b", line):
            continue
        structured = True
        # A line being written must not contribute an incomplete record.
        energy = re.search(rf"\b[EH]:[ \t]*{_ENERGY}", line)
        force = re.search(rf"MaxF:[ \t]*{_FORCE}", line)
        if not line.endswith('\n') or not energy or not ('MaxStr:' in line or force):
            continue
        # cell_sqnm prints a stress without units, which is not one.
        stress = re.search(rf"Max(?:Str|S):[ \t]*({_NUMBER})[ \t]+GPa\b", line)
        step = len(data['geometry_iterations'])
        data['geometry_iterations'].append(step)
        # The records with MaxS print the enthalpy in Ha, whatever the unit
        # that follows it (control.f90, full_double_loop).
        data['geometry_energies'].append(
            fortran_float(energy.group(1)) if 'MaxS:' in line else _hartree(*energy.groups()))
        if force:
            value = _hartree_per_bohr(*force.groups())
            data['geometry_forces'].append(value)
            data['geometry_forces_x'].append(step)
            data['geometry_forces_y'].append(value)
        if stress:
            data['geometry_stresses_x'].append(step)
            data['geometry_stresses_y'].append(fortran_float(stress.group(1)))

    if not structured:
        # Preserve the older low-print formats, without mixing them into
        # structured records (which would duplicate optimization steps).
        forces = [_hartree_per_bohr(*record) for record in re.findall(
            rf"force:[ \t]+Maximum force[ \t]*:[ \t]*({_NUMBER})"
            rf"[ \t]*\((Ha|Ry|eV)/(a0|A)[ \t]*\)", text)]
        energy_patterns = (
            rf"(?:CG|Opt) step:[ \t]*\d+[^\n]*?TotalEnergy:[ \t]*({_NUMBER})[ \t]+(Ha|Ry|eV)\b",
            rf"\bH:[ \t]*({_NUMBER})[ \t]+(Ha|Ry|eV)\b",
            rf"Total energy[ \t]*\(Ha\)[ \t]*=[ \t]*({_NUMBER})()[ \t]*$",
        )
        energies = []
        for pattern in energy_patterns:
            energies = [_hartree(*record) for record in re.findall(pattern, text, re.MULTILINE)]
            if energies:
                break
        count = min(len(forces), len(energies))
        data['geometry_iterations'] = list(range(1, count + 1))
        data['geometry_energies'] = energies[:count]
        data['geometry_forces'] = forces[:count]
        data['geometry_forces_x'] = list(data['geometry_iterations'])
        data['geometry_forces_y'] = list(data['geometry_forces'])
    return data


def _parse_output_summary(text):
    """Latest scalar results, including the output available at IO.Iprint 0.

    Keep the printed precision and units; these are snapshots rather than an
    iteration history, and must not be turned into convergence curves.
    """
    number = _NUMBER
    patterns = {
        'scf_convergence': rf"Reached SCF (?:tolerance|residual) of[ \t]+({number})[ \t]+after[ \t]+(\d+)[ \t]+iterations",
        'harris_foulkes_energy': rf"Harris-Foulkes energy[ \t]*[:=][ \t]*({number})[ \t]+(\S+)",
        'dft_total_energy': rf"DFT total energy[ \t]*[:=][ \t]*({number})[ \t]+(\S+)",
        'fermi_level': rf"Fermi level[ \t]*[:=][ \t]*({number})[ \t]+(\S+)",
        'max_force': rf"Maximum force[ \t]*:[ \t]*({number})[ \t]*\(([^)\r\n]+)\)",
        'runtime': rf"Total run time was:[ \t]*({number})[ \t]+(seconds)",
        'peak_memory': rf"Max total mem use is[ \t]*({number})[ \t]+(\S+)",
    }
    summary = {}
    for key, pattern in patterns.items():
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value, unit = match.groups()
            summary[key] = (f"{unit} iterations; residual {value}"
                            if key == 'scf_convergence' else f"{value} {unit}")
    return summary
