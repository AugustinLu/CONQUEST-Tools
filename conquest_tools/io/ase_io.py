# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Derived from ase/io/conquest.py of a CONQUEST-enabled copy of
# ASE 3.29, and modified since. ASE is distributed under the LGPL; see
# LICENSES/LGPL-2.1-or-later.txt. The rest of CONQUEST-tools is MIT.
# Changed here since: flags are written in CONQUEST's documented spelling.
"""CONQUEST structures, FDF inputs, and results (Hartree/Bohr/GPa).

CONQUEST's full stress is a stress tensor, not a pressure tensor.  Its cell
file contains lattice vectors as rows.  General cells require a compatible
CONQUEST executable; serialization alone does not establish that capability.

Original interface: J. Kane Shenton, Jack Baker, J. Poulton, Zamaan Raza
and Lionel A. Truflandier, developed and maintained by L. A. Truflandier as
the ASE-CONQUEST fork (https://gitlab.com/lionelalexandre/ase-Conquest).
This module is a 2026 rewrite of their readers and writers. ASE finds it
through the ``ase.ioformats`` entry points of CONQUEST-tools, which provide the
formats ``conquest``, ``conquest-input`` and ``conquest-out``.
"""

import hashlib
import os
import re
import shlex
import signal
import subprocess
import time
from io import StringIO
from pathlib import Path
from shutil import copy2

import numpy as np

from ase import Atoms
from ase.calculators.calculator import CalculationFailed, ReadError
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.data import atomic_masses, atomic_numbers
from ase.units import Bohr, GPa, Hartree, Rydberg

from conquest_tools.input_schema import documented_spellings, packed_keyword
from conquest_tools.io._text import fortran_float
from conquest_tools.io.input import (
    KPOINT_PATH_NOTE,
    clean_species_label,
    distance_units,
    parse_conquest_input,
    flag_value,
    read_flag,
    species_labels,
)


class conquest_err(ReadError):
    """Invalid or incomplete CONQUEST data."""


# How long a command that was asked to end may take before it is killed.
_STOP_GRACE_SECONDS = 5.0


def _signal_group(process, number):
    """Send a signal to the process group that ``process`` leads.

    Returns whether the group was still there.
    """
    try:
        os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        # It has ended; macOS refuses when only zombies are left of it.
        return False
    return True


def _run_command(
    command, directory, stdout, stderr, name, timeout=None, append=False
):
    """Run ``command`` in ``directory`` in a process group of its own.

    ``stdout`` and ``stderr`` are file names in that directory. On a timeout
    and on an interrupt the whole group is asked to end, which lets mpirun
    stop its processes, and then killed. Raises ``CalculationFailed`` when the command times
    out or fails; ``name`` is what its message calls the program.
    """
    directory = Path(directory)
    mode = 'ab' if append else 'wb'
    with (
        (directory / stdout).open(mode) as out,
        (directory / stderr).open(mode) as err,
        subprocess.Popen(
            command, cwd=directory, stdout=out, stderr=err,
            start_new_session=True,
        ) as process,
    ):
        try:
            code = process.wait(timeout=timeout)
        except BaseException as error:
            _signal_group(process, signal.SIGTERM)
            # The launcher may end at once while the processes it started are
            # still ending: give the whole group the grace period.
            deadline = time.monotonic() + _STOP_GRACE_SECONDS
            while time.monotonic() < deadline:
                process.poll()  # or it stays in the group, as a zombie
                if not _signal_group(process, 0):
                    break
                time.sleep(0.05)
            else:
                _signal_group(process, signal.SIGKILL)
            process.wait()
            if isinstance(error, subprocess.TimeoutExpired):
                raise CalculationFailed(
                    f'{name} exceeded {timeout} seconds in {directory}'
                ) from None
            raise
    if code:
        raise CalculationFailed(
            f'{name} exited with code {code}; check {directory / stderr}'
        )


# Flags of MakeIonFiles (tools/BasisGeneration, CONQUEST 1.6) that the main
# program does not read, and that its vocabulary therefore does not contain.
_MAKE_ION_FILES_FLAGS = (
    'Atom.BasisBlock',
    'Atom.BasisSize',
    'Atom.PseudopotentialFile',
    'Atom.SemicoreEnergy',
    'Atom.ShallowEnergy',
    'Atom.UseVl',
    'Atom.VKBFile',
    'Atom.ZetaForm',
    'General.KBThresh',
    'General.PSFormat',
    'General.SCFMaxIters',
    'General.SCFMixing',
    'General.SemicoreEnergy',
    'General.SolverMaxIters',
    'General.SolverStep',
    'General.UseVl',
    'IO.PlotOutput',
)

# Spelling in which a flag was first given, for those CONQUEST-tools does
# not know.
_given_spelling = {}


_MAKE_ION_FILES_SPELLINGS = {
    packed_keyword(name): name for name in _MAKE_ION_FILES_FLAGS
}


def canonical_key(key):
    """Spelling of a flag as CONQUEST documents it, e.g. ``IO.Coordinates``.

    CONQUEST reads ``iocoordinates`` as well, but people and other tools read
    the input too. A flag that CONQUEST-tools does not know (one newer than
    its vocabulary, say) keeps the spelling in which it was given.
    """
    packed = packed_keyword(key)
    return (
        documented_spellings().get(packed)
        or _MAKE_ION_FILES_SPELLINGS.get(packed)
        or _given_spelling.get(packed, key)
    )


_SHORTCUTS = {
    'grid_cutoff': 'grid.gridcutoff',
    'xc': 'general.functionaltype',
    'self_consistent': 'mine.selfconsistent',
    'scf_tolerance': 'mine.sctolerance',
    'nspin': 'spin.spinpolarised',
}
_SPECIAL = {
    'kpts',
    'basis',
    'pseudo_path',
    'gen_basis_command',
    'gen_basis_cmd',
    'directory',
}
# General.FunctionalType numbers. The names are also those of the folders of
# CONQUEST's pseudopotential library, so their case matters.
FUNCTIONAL_NAMES = {
    1: 'PZ',
    3: 'PW92',
    101: 'PBE',
    102: 'revPBE',
    103: 'RPBE',
    104: 'WC',
    -106131: 'BLYP',
    -116133: 'PBEsol',
}
_XC = {name.upper(): number for number, name in FUNCTIONAL_NAMES.items()}
_XC['LDA'] = _XC['PW92']


def normalize_parameters(parameters):
    """Expand shortcuts; explicit engine flags override shortcuts/defaults.

    Call this separately on defaults and user arguments before merging them.
    Conflicting aliases within one argument mapping are rejected.
    """
    result = {}
    explicit = {}
    for key, value in parameters.items():
        if key in _SPECIAL:
            result[key] = value
        elif key in _SHORTCUTS:
            if key == 'xc':
                if isinstance(value, str):
                    try:
                        value = _XC[value.upper()]
                    except KeyError:
                        raise ValueError(
                            f'Unknown CONQUEST xc {value!r}; '
                            'use a supported name or integer ID'
                        ) from None
                if not isinstance(value, (int, np.integer)) or isinstance(
                    value, bool
                ):
                    raise ValueError(
                        'xc must be a supported name or integer ID'
                    )
            elif key == 'nspin':
                if value not in (1, 2):
                    raise ValueError('nspin must be 1 or 2')
                value = value == 2
            result[packed_keyword(_SHORTCUTS[key])] = value
        else:
            packed = packed_keyword(key)
            if key != packed:
                _given_spelling.setdefault(packed, key)
            if packed in explicit and not np.array_equal(
                explicit[packed], value
            ):
                raise ValueError(f'Conflicting aliases for CONQUEST flag {key}')
            explicit[packed] = value
    result.update(explicit)
    return result


def cqip_line(key, value):
    """One line of input: documented flag spelling, CONQUEST's T and F."""
    if isinstance(value, (bool, np.bool_)):
        value = 'T' if value else 'F'
    elif isinstance(value, (int, np.integer)):
        value = str(int(value))
    elif isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError(f'Nonfinite CONQUEST value for {key}')
        value = f'{value:.16g}'
    elif not isinstance(value, str):
        raise TypeError(f'Unsupported CONQUEST value for {key}: {value!r}')
    if '\n' in value or '\r' in value:
        raise ValueError(f'Multiline CONQUEST value for {key}')
    return f'{canonical_key(key):<30}   {value}\n'


def _distance_scale(units):
    """Angstrom per unit of ``General.DistanceUnits``, read as CONQUEST does."""
    return 1.0 if distance_units(units) == 'angstrom' else Bohr


def read_conquest(fileobj, fractional=True, atomic_order=None, units='Bohr'):
    """Read coordinates; species require ``atomic_order`` or remain X."""
    if isinstance(fileobj, (str, Path)):
        with open(fileobj, encoding='utf-8') as fd:
            return read_conquest(fd, fractional, atomic_order, units)
    try:
        cell = np.array(
            [[fortran_float(x) for x in fileobj.readline().split()]
             for _ in range(3)]
        ) * _distance_scale(units)
        if cell.shape != (3, 3) or not np.isfinite(cell).all():
            raise ValueError('invalid cell')
        natoms = int(fileobj.readline().strip())
        if natoms < 1:
            raise ValueError('invalid atom count')
        positions, symbols, masks = [], [], []
        for _ in range(natoms):
            fields = fileobj.readline().split()
            if len(fields) not in (4, 7):
                raise ValueError('missing or malformed atom row')
            positions.append([fortran_float(x) for x in fields[:3]])
            species = int(fields[3]) - 1
            if species < 0:
                raise ValueError('invalid species index')
            symbols.append(
                atomic_order[species] if atomic_order is not None else 'X'
            )
            # Fortran logicals: T, .true., F, .false. and so on.
            free = [flag_value(flag) for flag in fields[4:] or ['T'] * 3]
            if None in free:
                raise ValueError('invalid motion flags')
            masks.append([not value for value in free])
        positions = np.asarray(positions)
        if not np.isfinite(positions).all():
            raise ValueError('nonfinite coordinates')
    except (ValueError, IndexError) as err:
        raise conquest_err(f'Invalid CONQUEST structure: {err}') from err
    positions = (
        positions @ cell if fractional else positions * _distance_scale(units)
    )
    atoms = Atoms(symbols, positions=positions, cell=cell, pbc=True)
    fixed, constraints = [], []
    for index, mask in enumerate(masks):
        if all(mask):
            fixed.append(index)
        elif any(mask):
            cls = FixScaled if fractional else FixCartesian
            constraints.append(cls(index, mask=mask))
    if fixed:
        constraints.append(FixAtoms(indices=fixed))
    atoms.set_constraint(constraints)
    return atoms


def write_conquest(
    fileobj, atoms, atomic_order=None, fractional=True, units='Bohr'
):
    """Write cell rows and coordinates, including supported motion flags."""
    order = (
        atomic_order
        if atomic_order is not None
        else sort_by_atomic_number(atoms)
    )
    repeated = sorted({s for s in order if list(order).count(s) > 1})
    if repeated:
        # Species are numbered by element: two species of one element (NiU and
        # NiD) would both become the first.
        raise ValueError(
            f'atomic_order names {", ".join(repeated)} more than once; '
            'species of one element cannot be told apart in an ASE structure'
        )
    if atoms.cell.rank != 3 or not np.isfinite(atoms.cell).all():
        raise ValueError('CONQUEST requires a finite, nonsingular 3D cell')
    cell = np.asarray(atoms.cell)
    masks = np.zeros((len(atoms), 3), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            masks[constraint.index] = True
        elif isinstance(constraint, (FixScaled, FixCartesian)):
            same = isinstance(constraint, FixScaled) == fractional
            if not same and not np.allclose(cell, np.diag(cell.diagonal())):
                raise ValueError(
                    'Partial constraints must match the coordinate '
                    'system for a general cell'
                )
            masks[constraint.index] |= constraint.mask
        else:
            raise ValueError(f'Unsupported CONQUEST constraint: {constraint}')
    scale = _distance_scale(units)
    for row in cell / scale:
        fileobj.write(' '.join(f'{x:.16g}' for x in row) + '\n')
    fileobj.write(f'{len(atoms)}\n')
    positions = (
        atoms.get_scaled_positions() if fractional else atoms.positions / scale
    )
    if not np.isfinite(positions).all():
        raise ValueError('Nonfinite CONQUEST coordinates')
    if fractional:
        # Wrapping -1e-17 gives 0.9999999999999999: the same site as 0, but
        # one rounding error below the cell face, where CONQUEST's partitioner
        # can abort ("Pair not found in make_table"). Write such sites, and
        # denormal remainders, as exactly 0 (a shift below 1e-12 of a cell).
        positions = np.where(
            np.abs(positions - np.round(positions)) < 1e-12, 0.0, positions
        )
    for symbol, pos, mask in zip(atoms.symbols, positions, masks):
        flags = ' '.join('F' if fixed else 'T' for fixed in mask)
        fileobj.write(
            ' '.join(f'{x:.16g}' for x in pos)
            + f' {order.index(symbol) + 1} {flags}\n'
        )


def parse_ion(species, ionfile):
    """Read PAO metadata from Hamann and Troullier-Martins ion files."""
    text = Path(ionfile).read_text(encoding='utf-8')
    valence = None
    ranges, angular, populations = [], [], []
    try:
        for line in text.splitlines():
            if 'Valence' in line:
                valence = float(line.split()[0])
            if 'Radii:' in line or 'rcs' in line:
                ranges.append(float(line.split()[1]))
            if 'population' in line:
                angular.append(int(line.split()[0]))
            elif '#orbital' in line:
                fields = line.split()
                angular.append(int(fields[0]))
                populations.append(float(fields[4]))
        if valence is None and populations:
            valence = sum(populations)
        if valence is None or not ranges or not angular:
            raise ValueError('missing valence, cutoff radii, or orbitals')
        if not np.isfinite([valence, *ranges]).all() or min(ranges) <= 0:
            raise ValueError('invalid ion metadata')
    except (ValueError, IndexError) as err:
        raise conquest_err(
            f'Invalid {species} ion file {ionfile}: {err}'
        ) from err
    return {
        'atomvalencecharge': valence,
        'atomnumberofsupports': sum(2 * l + 1 for l in angular),
        'atomsupportfunctionrange': max(ranges) + 0.1,
    }


def get_basis_strings(
    species_list, basis=None, directory='.', pseudo_path=None, xc='PBE'
):
    """Merge staged ion metadata with explicit species flags."""
    result = {}
    for species in species_list:
        spec = (basis or {}).get(species, {})
        metadata = {}
        paths = [
            Path(directory) / f'{species}.ion',
            Path(directory) / spec.get('file', f'{species}.ion'),
        ]
        if pseudo_path:
            paths += [Path(pseudo_path) / spec.get('file', f'{species}.ion')]
        for path in paths:
            if path.is_file():
                metadata = parse_ion(species, path)
                break
        flags = normalize_parameters(
            {
                k: v
                for k, v in spec.items()
                if k
                not in (
                    'file',
                    'directory',
                    'gen_basis',
                    'basis_size',
                    'xc',
                    'pseudopotential_type',
                )
            }
        )
        metadata.update(flags)
        result[species] = ''.join(
            cqip_line(k, v) for k, v in sorted(metadata.items())
        )
    return result


def setup_basis(
    species,
    basis=None,
    version=None,
    xc='PBE',
    pot_file=None,
    vkb_file=None,
    pseudo_path=None,
):
    """Create a MakeIonFiles species block from ONCV input and VKB files."""
    root = Path(pseudo_path or os.environ.get('CQ_PP_PATH', '.')).resolve()
    candidates = [root / str(xc) / species, root / 'lib', root]
    # pot_file is the ONCV input, vkb_file the .pot data.

    def locate(explicit, suffix):
        if explicit:
            path = Path(explicit).resolve()
            if path.is_file():
                return path
        else:
            for parent in candidates:
                path = parent / (species + suffix)
                if path.is_file():
                    return path
        raise FileNotFoundError(f'Missing {species}{suffix} in {root}')

    oncv, vkb = locate(pot_file, '.in'), locate(vkb_file, '.pot')
    # This function describes paths. make_ion_files stages short basenames.
    block = cqip_line('atom.pseudopotentialfile', str(oncv))
    block += cqip_line('atom.vkbfile', str(vkb))
    block += cqip_line(
        'atom.basissize', (basis or {}).get('basis_size', 'medium')
    )
    for key, value in (basis or {}).items():
        if key not in (
            'gen_basis',
            'basis_size',
            'xc',
            'file',
            'directory',
            'pseudopotential_type',
        ):
            block += cqip_line(key, value)
    return block


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_ion_files(
    basis,
    species_list,
    command=None,
    directory=None,
    xc='PBE',
    pseudo_path=None,
    timeout=None,
):
    """Run MakeIonFiles in its directory with a bounded process group."""
    directory = Path(directory or '.').resolve()
    directory.mkdir(parents=True, exist_ok=True)
    blocks = []
    sources = []
    for species in species_list:
        spec = basis.get(species, {})
        block = setup_basis(
            species, spec, xc=spec.get('xc', xc), pseudo_path=pseudo_path
        )
        staged = []
        for line in block.splitlines():
            key, value = line.split(None, 1)
            if packed_keyword(key) in ('atompseudopotentialfile', 'atomvkbfile'):
                source = Path(value.strip())
                sources.append(source.resolve())
                target = directory / source.name
                if source.resolve() != target.resolve():
                    copy2(source, target)
                value = source.name
            staged.append(cqip_line(key, value.strip()))
        blocks.append(f'%block {species}\n' + ''.join(staged) + '%endblock\n')
    text = cqip_line('general.numberofspecies', len(species_list))
    text += '%block SpeciesLabels\n'
    text += ''.join(f'{i} {s}\n' for i, s in enumerate(species_list, 1))
    text += '%endblock\n' + ''.join(blocks)
    # Optimisers and NEB write the input at every step. Regenerating an
    # unchanged basis each time costs seconds per species, so an ion file is
    # reused when it was made here from exactly this generator input.
    stamps = [directory / f'{species}.ion.input' for species in species_list]
    # The staged input holds basenames only; the stamp also records which
    # pseudopotential files they came from (another functional has the same
    # basenames), what they hold, and what the ion file made from them holds:
    # another Si.ion copied over it is not reused.
    stamp_text = text + ''.join(
        f'# {source} {_digest(source)}\n' for source in sources
    )

    def made_here(species, stamp):
        ion = directory / f'{species}.ion'
        return (ion.is_file() and stamp.is_file() and stamp.read_text()
                == stamp_text + f'# {ion.name} {_digest(ion)}\n')

    if all(made_here(s, stamp) for s, stamp in zip(species_list, stamps)):
        return
    for stamp in stamps:
        stamp.unlink(missing_ok=True)
    (directory / 'Conquest_ion_input').write_text(text)
    cmd = command or os.environ.get('CQ_GEN_BASIS_CMD', 'MakeIonFiles')
    for species in species_list:
        (directory / f'{species}CQ.ion').unlink(missing_ok=True)
    _run_command(
        shlex.split(cmd), directory, 'MakeIonFiles.stdout',
        'MakeIonFiles.stderr', 'MakeIonFiles', timeout=timeout,
    )
    for species in species_list:
        source = directory / f'{species}CQ.ion'
        target = directory / f'{species}.ion'
        if not source.is_file():
            raise FileNotFoundError(f'MakeIonFiles did not produce {source}')
        source.replace(target)
        parse_ion(species, target)
    for species, stamp in zip(species_list, stamps):
        ion = directory / f'{species}.ion'
        stamp.write_text(stamp_text + f'# {ion.name} {_digest(ion)}\n')


def write_conquest_input(
    fileobj,
    atoms,
    atomic_order=None,
    parameters=None,
    directory='.',
    basis=None,
    **kwargs,
):
    """Write one value per FDF flag; negative XC IDs require LibXC."""
    arguments = dict(parameters or {})
    arguments.update(kwargs)
    params = normalize_parameters(arguments)
    if params.get('kpts') is not None and any(
        key in params
        for key in (
            'diagmpmesh',
            'diagmpmeshx',
            'diagmpmeshy',
            'diagmpmeshz',
            'diagnumkpts',
            'diagdk',
            'diagkspacelines',
        )
    ):
        raise ValueError(
            'Specify kpts or explicit Diag k-point flags, not both'
        )
    order = (
        atomic_order
        if atomic_order is not None
        else sort_by_atomic_number(atoms)
    )
    params.setdefault('generalnumberofspecies', len(order))
    if params['generalnumberofspecies'] != len(order):
        raise ValueError('General.NumberOfSpecies differs from the structure')
    basis = basis if basis is not None else params.get('basis', {})
    blocks = get_basis_strings(
        order, basis, directory, params.get('pseudo_path')
    )
    fileobj.write('# CONQUEST input generated by ASE\n')
    for key, value in sorted(params.items()):
        if key not in _SPECIAL:
            fileobj.write(cqip_line(key, value))
    if params.get('kpts') is not None:
        fileobj.write(write_kpoints(atoms, params['kpts']))
    # With General.PAOFromFiles CONQUEST reads a fourth field, the ion file.
    from_files = bool(flag_value(params.get('generalpaofromfiles', False)))
    fileobj.write('\n%block ChemicalSpeciesLabel\n')
    for i, species in enumerate(order, 1):
        ion = f' {species}.ion' if from_files else ''
        fileobj.write(
            f'{i} {atomic_masses[atomic_numbers[species]]:.8g} {species}{ion}\n'
        )
    fileobj.write('%endblock ChemicalSpeciesLabel\n')
    for species in order:
        fileobj.write(f'\n%block {species}\n{blocks[species]}%endblock\n')


def write_kpoints(atoms, kpts):
    """Write integer meshes, fractional points, or ASE band paths."""
    from ase.calculators.calculator import kpts2sizeandoffsets
    from ase.dft.kpoints import BandPath

    if isinstance(kpts, dict):
        if 'path' in kpts or 'points' in kpts:
            options = dict(kpts)
            if 'points' in options:
                options['special_points'] = options.pop('points')
            kpts = atoms.cell.bandpath(**options)
        else:
            size, offset = kpts2sizeandoffsets(atoms=atoms, **kpts)
            if np.any(offset):
                from ase.dft.kpoints import monkhorst_pack

                kpts = monkhorst_pack(size) + offset
            else:
                kpts = size
    note = ''
    if isinstance(kpts, BandPath):
        note = f'{KPOINT_PATH_NOTE}: {kpts.path}\n'
        kpts = kpts.kpts
    points = np.asarray(kpts)
    if points.shape == (3,):
        if (
            not np.isfinite(points).all()
            or np.any(points < 1)
            or np.any(points != points.astype(int))
        ):
            raise ValueError('kpts mesh must contain three positive integers')
        return cqip_line('diag.mpmesh', True) + ''.join(
            cqip_line('diag.mpmesh' + axis, int(n))
            for axis, n in zip('xyz', points)
        )
    if points.ndim != 2 or points.shape[1] not in (3, 4) or len(points) == 0:
        raise ValueError('kpts must be a mesh or an (N,3)/(N,4) array')
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite k-points')
    weights = (
        points[:, 3]
        if points.shape[1] == 4
        else np.full(len(points), 1 / len(points))
    )
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(
            'k-point weights must be nonnegative with a positive sum'
        )
    text = cqip_line('diag.mpmesh', False) + cqip_line(
        'diag.numkpts', len(points)
    )
    text += note + '%block Diag.Kpoints\n'
    for point, weight in zip(points, weights):
        text += ' '.join(f'{x:.16g}' for x in [*point[:3], weight]) + '\n'
    return text + '%endblock Diag.Kpoints\n'


# Header of a force table. During relaxations CONQUEST also prints an
# "Atom X Y Z Species" coordinate table, which is not one.
_FORCE_HEADER = r'(?m)^[^\n]*Atom[ \t]+X[ \t]+Y[ \t]+Z[ \t]*\n'


def _read_text(fileobj):
    if isinstance(fileobj, (str, Path)):
        return Path(fileobj).read_text(encoding='utf-8', errors='replace')
    return fileobj.read()


def _file_name(fileobj):
    """Path of a file given by its path or open; None for another stream."""
    if not isinstance(fileobj, (str, Path)):
        fileobj = getattr(fileobj, 'name', None)
    return fileobj if isinstance(fileobj, (str, Path)) else None


def _number(token):
    try:
        value = float(token.replace('D', 'E').replace('d', 'e'))
        if not np.isfinite(value):
            raise ValueError('nonfinite value')
        return value
    except ValueError as err:
        raise conquest_err(f'Invalid numeric CONQUEST field {token!r}') from err


def _last_scalar(text, label, energy=False):
    """The last value printed for ``label``; in eV when it is an ``energy``."""
    lines = [line for line in text.splitlines() if re.search(label, line, re.I)]
    if not lines:
        return None
    line = lines[-1]
    # Numeric corruption must fail, rather than fall back to an older record.
    match = re.search(
        label
        + r'\s*(?:=|is|:)\s*(\S+)'
        + (r'\s+(Ha|Ry|eV)\b' if energy else ''),
        line,
        re.I,
    )
    if not match:
        raise conquest_err(f'Malformed CONQUEST result: {line.strip()}')
    value = _number(match.group(1))
    return value * _ENERGY_UNITS[match.group(2).lower()] if energy else value


# The labels CONQUEST prints for General.EnergyUnits and General.DistanceUnits.
_ENERGY_UNITS = {'ha': Hartree, 'ry': Rydberg, 'ev': 1.0}
_LENGTH_UNITS = {'a0': Bohr, 'a': 1.0}


def _force_unit(title):
    """eV/Angstrom per printed unit, from 'Forces on atoms (Ha/a0)'."""
    match = re.search(r'Forces on atoms \((\w+)\s*/\s*(\w+)\s*\)', title)
    if not match:
        return Hartree / Bohr  # the title is not there: CONQUEST's defaults
    try:
        energy, length = (part.lower() for part in match.groups())
        return _ENERGY_UNITS[energy] / _LENGTH_UNITS[length]
    except KeyError:
        raise conquest_err(f'Unknown force unit: {match.group(0)}') from None


def _force_table(text):
    """Rows of the force table that ``text`` starts with, as printed."""
    if re.match(r'\s*(?:\w+:\s*)?Force on atom', text):
        # IO.Iprint_MD above 2: every contribution to the force of an atom on
        # a line of its own, then their total.
        totals = re.findall(r'Force Total\s*:([^\n]*)', text)
        rows = [[_number(x) for x in line.split()] for line in totals]
        if any(len(row) != 3 for row in rows):
            raise conquest_err('Malformed CONQUEST total force')
        return rows
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = re.sub(r'^\s*force:\s*', '', line).split()
        if len(fields) not in (4, 5):
            raise conquest_err(f'Malformed CONQUEST force row: {line}')
        if int(fields[0]) != len(rows) + 1:
            raise conquest_err('Nonsequential CONQUEST force atom index')
        rows.append([_number(x) for x in fields[-3:]])
    return rows


def read_conquest_results(
    fileobj, natoms=None, require_forces=True, require_full_stress=False
):
    """Parse the final energy/force record, rejecting malformed numeric data.

    Energies are in eV, forces in eV/Angstrom and stresses in eV/Angstrom^3,
    whatever units the output was printed in. ``stress`` is there only when
    CONQUEST printed the full tensor (``AtomMove.FullStress T``); otherwise
    ``stress_diagonal`` holds the three components it printed.
    """
    text = _read_text(fileobj)
    # Verbose SCF diagnostics use ':' and precede the final '=' summary.
    # They must not split the completed result frame or hide its TS=0 marker.
    labels = list(re.finditer(r'DFT total energy(?=\s*=)', text, re.I))
    if not labels:
        raise conquest_err('Could not find DFT total energy; CONQUEST prints it from '
            'IO.Iprint 1 on, and from 2 on for cg, sqnm and md runs')
    start = labels[-2].end() if len(labels) > 1 else 0
    if len(labels) > 1:
        # Free energy may follow DFT energy in the previous frame. Exclude
        # that frame while retaining diagnostics preceding the final energy.
        previous_tables = list(
            re.finditer(
                _FORCE_HEADER,
                text[start : labels[-1].start()],
            )
        )
        if previous_tables:
            start += previous_tables[-1].end()
    record = text[start:]
    result = {'energy': _last_scalar(record, r'DFT total energy', energy=True)}
    free = _last_scalar(
        record,
        r'(?:Free Energy as E-TS|Free Energy \(E-TS\)|'
        r'Total free energy|Electronic free energy|DFT free energy)',
        energy=True,
    )
    if free is not None:
        result['free_energy'] = free
    zero_entropy = list(
        re.finditer(
            r'\(TS=0 as O\(N\) or entropic\s+contribution is negligible\)',
            record,
        )
    )
    free_labels = list(re.finditer(r'Free Energy as E-TS', record, re.I))
    if zero_entropy and (
        not free_labels or zero_entropy[-1].start() > free_labels[-1].start()
    ):
        # An explicit engine diagnostic, never inference from a missing line.
        result['free_energy'] = result['energy']
    mag = _last_scalar(
        record,
        r'(?:Spin pol\. as \(up - down\)|Total magnetisation|'
        r'Total magnetization|Total spin moment|Total magnetic moment)',
    )
    if mag is not None:
        result['magmom'] = mag
    else:
        # Older executables report the two spin electron populations instead
        # of their difference. These are already integrated over k-points.
        populations = re.findall(
            r'Number of electrons\s*\(u/d\)\s*=\s*(\S+)\s+(\S+)', record
        )
        if populations:
            up, down = populations[-1]
            result['magmom'] = _number(up) - _number(down)
    fermi = get_fermi_level_from_text(record)
    if fermi is not None:
        result['fermi_level'] = fermi
    # Only the force/stress table after the final energy belongs to this record.
    tail = text[labels[-1].start() :]
    headers = list(re.finditer(_FORCE_HEADER, tail))
    if headers:
        table = tail[headers[-1].end() :]
        end = re.search(
            r'(?m)^.*(?:end of force report|force: Maximum force)', table
        )
        rows = _force_table(table[: end.start()] if end else table)
        if (
            not end
            or not rows
            or (natoms is not None and len(rows) != natoms)
        ):
            raise conquest_err('Incomplete CONQUEST force table')
        # The title is the line above the header of the table.
        title = tail[: headers[-1].start()].rstrip().rsplit('\n', 1)[-1]
        result['forces'] = np.array(rows) * _force_unit(title)
    elif require_forces:
        raise conquest_err('Could not find forces in the final CONQUEST record')
    lines = tail.splitlines()
    stress_indices = [
        i for i, line in enumerate(lines) if 'Total stress:' in line
    ]
    if stress_indices:
        i = stress_indices[-1]
        row = lines[i].split('Total stress:', 1)[1].split()
        if len(row) != 4 or row[-1] != 'GPa':
            raise conquest_err('Malformed CONQUEST stress header')
        first = [_number(x) for x in row[:3]]
        following = lines[i + 1 : i + 3]
        # Reject damaged tensor rows instead of inventing diagonal stress.
        matrix_mode = bool(
            following
            and following[0].strip()
            and (
                len(following[0].split()) == 3
                or not re.search(r'[A-CF-Za-cf-z:|]', following[0])
            )
        )
        if require_full_stress and not matrix_mode:
            raise conquest_err(
                'CONQUEST did not print the requested full stress matrix'
            )
        if matrix_mode:
            if len(following) != 2 or any(
                len(line.split()) != 3 for line in following
            ):
                raise conquest_err('Incomplete CONQUEST stress matrix')
            matrix = np.array(
                [
                    first,
                    *[[_number(x) for x in line.split()] for line in following],
                ]
            )
            result['stress'] = GPa * np.array([
                *matrix.diagonal(),
                (matrix[1, 2] + matrix[2, 1]) / 2,
                (matrix[0, 2] + matrix[2, 0]) / 2,
                (matrix[0, 1] + matrix[1, 0]) / 2,
            ])
        else:
            # Without AtomMove.FullStress the shear components are unknown,
            # not zero, so this is not a stress tensor.
            result['stress_diagonal'] = np.array(first) * GPa
    elif require_full_stress:
        raise conquest_err('CONQUEST did not print the requested stress')
    return result


def read_conquest_out(fileobj, atoms=None, **kwargs):
    """Read the final results; use companion input/coordinates for geometry.

    When CONQUEST moved the atoms itself, the results belong to the structure
    in ``coord_next.dat``. Without it, or for a stream without companion
    files, the positions are unknown: the atoms are at the origin and
    ``info['conquest_geometry_unknown']`` is set.
    Pass ``atoms`` to obtain a results mapping with its atom count validated.
    """
    if atoms is not None:
        return read_conquest_results(fileobj, natoms=len(atoms), **kwargs)
    name = _file_name(fileobj)
    structure = None
    if name is not None:
        inputfile = Path(name).parent / 'Conquest_input'
        if inputfile.is_file():
            structure = _structure_of_results(inputfile)
    # CONQUEST leaves the forces out of the main output of many runs (static
    # ones at a low print level, and those of 200 atoms or more). Without
    # the structure they are the only count of the atoms.
    kwargs.setdefault('require_forces', structure is None)
    results = read_conquest_results(
        fileobj,
        natoms=len(structure) if structure is not None else None,
        **kwargs,
    )
    if structure is None:
        # Without the input, the force table is the only count of the atoms.
        structure = Atoms('X' * len(results.get('forces', ())))
        structure.info['conquest_geometry_unknown'] = True
    from ase.calculators.calculator import all_properties

    structure.calc = SinglePointCalculator(
        structure, **{k: v for k, v in results.items() if k in all_properties}
    )
    structure.calc.results.update(results)
    return structure


def read_final_structure(directory, fractional, atomic_order):
    """The structure CONQUEST left in ``coord_next.dat``.

    It writes that file in Bohr whatever ``General.DistanceUnits`` says
    (io_module.f90, write_atomic_positions).
    """
    return read_conquest(
        Path(directory) / 'coord_next.dat', fractional, atomic_order, 'Bohr'
    )


def _structure_of_results(inputfile):
    """The structure that the final results of a run belong to."""
    params = parse_conquest_input(inputfile)
    if str(params.get('AtomMove.TypeOfRun', 'static')).lower() == 'static':
        return read_conquest_input(inputfile)
    final = Path(inputfile).parent / 'coord_next.dat'
    try:
        start = read_conquest_input(inputfile)
    except FileNotFoundError:
        # An archive may hold the final structure only.
        if not final.is_file():
            raise
        start = None
    if final.is_file():
        labels = species_labels(params)
        structure = read_final_structure(
            final.parent,
            read_flag(params, 'IO.FractionalAtomicCoords', True),
            [clean_species_label(labels[key]) for key in sorted(labels, key=int)],
        )
        if start is None or list(structure.symbols) == list(start.symbols):
            return structure
    unknown = Atoms(start.symbols)
    unknown.info['conquest_geometry_unknown'] = True
    return unknown


def read_conquest_input(fileobj):
    """Read the structure referenced by a CONQUEST FDF input.

    A species label stands for its element as in the rest of CONQUEST-tools:
    ``SiCQ`` and ``Si_1`` are silicon.
    """
    name = _file_name(fileobj)
    if name is None:
        raise conquest_err(
            'Reading CONQUEST input requires a path for companion coordinates'
        )
    params = parse_conquest_input(name)
    labels = species_labels(params)
    if not labels:
        raise conquest_err('Missing ChemicalSpeciesLabel block')
    if sorted(labels) != sorted(str(i + 1) for i in range(len(labels))):
        raise conquest_err(
            f'ChemicalSpeciesLabel does not number its species from 1 to '
            f'{len(labels)}'
        )
    if 'IO.Coordinates' not in params:
        # CONQUEST has no default for it either.
        raise conquest_err('The input has no IO.Coordinates')
    return read_conquest(
        Path(name).parent / params['IO.Coordinates'],
        read_flag(params, 'IO.FractionalAtomicCoords', True),
        [clean_species_label(labels[str(i + 1)]) for i in range(len(labels))],
        params.get('General.DistanceUnits', 'Bohr'),
    )


def get_fermi_level_from_text(text):
    """The last Fermi level printed, in eV; that of spin 2 if there are two."""
    return _last_scalar(
        text,
        r'(?:Fermi energy(?: for spin\s*=\s*\d+)?|Fermi level)',
        energy=True,
    )


def get_fermi_levels(fileobj):
    """Fermi level of each spin channel in eV, from ``Conquest_out_ase``.

    Two values for a spin-polarised run; they differ when the spin moment is
    fixed.
    """
    text = _read_text(fileobj)
    values = [
        _last_scalar(text, rf'Fermi energy for spin\s*=\s*{spin}', energy=True)
        for spin in (1, 2)
    ]
    return [value for value in values if value is not None]


def get_fermi_level(fileobj):
    """The Fermi level in eV; see :func:`get_fermi_levels` for two spins."""
    return get_fermi_level_from_text(_read_text(fileobj))


def get_k_points(fileobj):
    text = _read_text(fileobj)
    headers = list(
        re.finditer(
            r'(?:All\s+)?(\d+)\s+(?:symmetry inequivalent\s+)?'
            r'Kpoints in fractional coordinates:\s*\n',
            text,
        )
    )
    if not headers:
        return np.empty((0, 3)), np.empty(0)
    header = headers[-1]
    count = int(header.group(1))
    lines = text[header.end() :].splitlines()[:count]
    if len(lines) != count:
        raise conquest_err('Incomplete k-point table')
    values = []
    for index, line in enumerate(lines, 1):
        fields = line.split()
        if len(fields) != 5 or int(fields[0]) != index:
            raise conquest_err('Malformed k-point table')
        values.append([_number(x) for x in fields[1:]])
    array = np.array(values)
    return array[:, :3], array[:, 3]


def read_bands(nspin, fileobj):
    """Read complete final eigenvalue/occupancy blocks (eigenvalues in Ha)."""
    text = _read_text(fileobj)
    points, _ = get_k_points(StringIO(text))
    if not len(points):
        return None, None
    blocks = list(
        re.finditer(
            r'Eigenvalues and occupancies for k-point\s+(\d+)\s*:[^\n]*\n', text
        )
    )
    if not blocks:
        return None, None
    if len(blocks) < len(points):
        raise conquest_err('Incomplete eigenvalue k-point set')
    eigenvalues, occupancies = (
        [[] for _ in range(nspin)],
        [[] for _ in range(nspin)],
    )
    selected = blocks[-len(points) :]
    for index, match in enumerate(selected, 1):
        if int(match.group(1)) != index:
            raise conquest_err('Incomplete eigenvalue k-point sequence')
        end = (
            blocks[blocks.index(match) + 1].start()
            if blocks.index(match) + 1 < len(blocks)
            else len(text)
        )
        block = text[match.end() : end]
        if nspin == 1:
            if 'Sum of eigenvalues' not in block:
                raise conquest_err('Unfinished eigenvalue block')
            sections = [block.split('Sum of eigenvalues', 1)[0]]
        else:
            sections = []
            for spin in (1, 2):
                section = re.search(
                    rf'For spin = {spin}\s*\n(.*?)Sum of eigenvalues',
                    block,
                    re.S,
                )
                if not section:
                    raise conquest_err('Incomplete spin eigenvalues')
                sections.append(section.group(1))
        for spin, section in enumerate(sections):
            fields = section.split()
            if not fields or len(fields) % 2:
                raise conquest_err('Incomplete eigenvalue/occupancy pairs')
            pairs = np.array([_number(x) for x in fields]).reshape(-1, 2)
            eigenvalues[spin].append(pairs[:, 0])
            occupancies[spin].append(pairs[:, 1])
    try:
        return np.array(eigenvalues), np.array(occupancies)
    except ValueError as err:
        raise conquest_err('Inconsistent band counts') from err


def sort_by_atomic_number(atoms):
    from ase.data import chemical_symbols

    return [chemical_symbols[n] for n in sorted(set(atoms.numbers))]
