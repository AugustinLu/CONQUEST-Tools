"""Coordinate files and trajectories of a CONQUEST calculation.

:func:`parse_structure_file` gives the contents of one file in its own units.
:func:`read_cell_and_positions` gives the structure of a calculation directory
in one convention whatever the file: the cell in Angstrom, as rows, and
fractional positions.
"""

import os

import numpy as np

from ..units import BOHR_TO_ANGSTROM
from ._text import fortran_float
from .input import distance_units, parse_conquest_input, read_flag, species_labels


def empty_structure():
    """What :func:`parse_structure_file` returns for a file without a structure."""
    return {
        'lattice_vectors': [],
        'total_atoms': 0,
        'species_counts': {},
        'atoms': [],
        'coordinate_units': 'bohr',
        'coordinates_are_fractional': True,
        'periodic': True,
    }


def _parse_ase_structure_file(filepath, file_format=None):
    """Adapt the first structure read by ASE to the app's data format."""
    from ase.io import read

    atoms = read(filepath, format=file_format, index=0)
    symbols = atoms.get_chemical_symbols()
    positions = atoms.get_positions()
    data = empty_structure()
    data.update({
        'lattice_vectors': atoms.cell.array.tolist(),
        'total_atoms': len(atoms),
        'coordinate_units': 'angstrom',
        'coordinates_are_fractional': False,
        'periodic': bool(atoms.pbc.any()),
    })

    for symbol, position in zip(symbols, positions):
        data['species_counts'][symbol] = data['species_counts'].get(symbol, 0) + 1
        data['atoms'].append({
            'x': float(position[0]),
            'y': float(position[1]),
            'z': float(position[2]),
            # XSF stores chemical symbols rather than CONQUEST species IDs.
            'species_index': symbol,
        })

    return data


def read_trajectory_file(filepath):
    """The frames of an XYZ file, or of the last run in CONQUEST's XSF trajectory.

    CONQUEST appends every run in a directory to ``trajectory.xsf``
    (``AtomMove.AppendCoords`` is true by default); its step numbers start
    again with each run.
    """
    if filepath.lower().endswith('.xsf'):
        frames = _read_conquest_xsf_trajectory(filepath)
        if frames:
            return frames

    from ase.io import read
    frames = read(filepath, index=':')
    return frames if isinstance(frames, list) else [frames]


def _read_conquest_xsf_trajectory(filepath):
    """Read CONQUEST's repeated XSF blocks, which omit ``ANIMSTEPS``.

    Standard XSF animation readers use the ``ANIMSTEPS`` header to know how
    many frames follow. CONQUEST appends independent CRYSTAL/PRIMVEC/
    PRIMCOORD blocks instead, so parse those blocks directly into ASE Atoms.
    """
    from ase import Atoms
    from ase.data import atomic_numbers

    with open(filepath, encoding='utf-8', errors='replace') as f:
        lines = [line.strip() for line in f if line.strip() and not line.lstrip().startswith('#')]

    # Standard animated XSF gives a fixed cell once; ASE reads that. It refuses
    # a file that repeats CRYSTAL and the cell in every frame.
    keywords = [line.upper() for line in lines]
    if (sum(line.startswith('PRIMVEC') for line in keywords)
            != sum(line.startswith('PRIMCOORD') for line in keywords)):
        return []

    frames = []
    steps = []
    line_index = 0
    while line_index < len(lines):
        while line_index < len(lines) and not lines[line_index].upper().startswith('PRIMVEC'):
            line_index += 1
        if line_index + 3 >= len(lines):
            break
        step = lines[line_index].split()[1:2]

        try:
            cell = [[float(value) for value in lines[line_index + offset].split()[:3]] for offset in range(1, 4)]
        except ValueError:
            line_index += 1
            continue
        line_index += 4

        while line_index < len(lines) and not lines[line_index].upper().startswith('PRIMCOORD'):
            line_index += 1
        if line_index + 1 >= len(lines):
            break

        try:
            atom_count = int(lines[line_index + 1].split()[0])
        except (IndexError, ValueError):
            line_index += 1
            continue
        line_index += 2

        symbols = []
        positions = []
        for atom_line in lines[line_index:line_index + atom_count]:
            parts = atom_line.split()
            if len(parts) < 4:
                break
            try:
                symbol = int(parts[0]) if parts[0].isdigit() else parts[0].capitalize()
                if isinstance(symbol, str) and symbol not in atomic_numbers:
                    break
                symbols.append(symbol)
                positions.append([float(value) for value in parts[1:4]])
            except ValueError:
                break

        if len(symbols) == atom_count:
            frames.append(Atoms(symbols=symbols, positions=positions, cell=cell, pbc=True))
            steps.append(int(step[0]) if step and step[0].isdigit() else None)
        line_index += atom_count

    # A step number that does not go up starts the next run in the file.
    start = 0
    for index in range(1, len(steps)):
        if None not in steps[index - 1:index + 1] and steps[index] <= steps[index - 1]:
            start = index
    return frames[start:]


# The name this package assumes when the input has no IO.Coordinates.  CONQUEST
# itself has no default: it stops without the keyword.
DEFAULT_COORDINATE_FILE = 'coords.dat'

# Where the structure of a calculation is looked for when that file is absent.
_STRUCTURE_FALLBACKS = ('coords.in', 'trajectory.xyz', 'trajectory.xsf')


#: The structure CONQUEST leaves behind, always in Bohr (io_module.f90,
#: write_atomic_positions), whatever General.DistanceUnits says.
FINAL_STRUCTURE_FILE = 'coord_next.dat'


def moves_atoms(input_data):
    """Whether CONQUEST itself moves the atoms: a relaxation or an MD run."""
    run_type = str(input_data.get('AtomMove.TypeOfRun') or 'static')
    return run_type.strip().lower() != 'static'


def find_structure_file(directory, input_data=None, final=False):
    """Path of the file holding the structure of the calculation, or ``None``.

    With ``final``, the structure the results belong to: the one CONQUEST
    arrived at when it moved the atoms itself, and ``None`` when that run left
    no ``coord_next.dat``.

    The coordinate file is the one ``IO.Coordinates`` names, or ``coords.dat``
    when the input names none (CONQUEST would stop on such an input). When that
    file is absent, ``coords.in`` and the trajectory of a relaxation or MD run
    are tried, so a directory holding only results still gives the atoms.
    """
    if input_data is None:
        input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
    if final and moves_atoms(input_data):
        path = os.path.join(directory, FINAL_STRUCTURE_FILE)
        return path if os.path.exists(path) else None
    named = str(input_data.get('IO.Coordinates') or DEFAULT_COORDINATE_FILE).strip()
    for name in (named, *_STRUCTURE_FALLBACKS):
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return None


def read_species_mapping(directory):
    """Species labels and the species of every atom of a calculation.

    Returns ``(species_labels, atom_species)``: the first maps a species index
    (a string, as in the coordinate file) to its label in
    ``ChemicalSpeciesLabel``, the second a 1-based atom number to its species
    index. A species the input does not label is labelled by its index, and
    both are empty when the directory holds neither file.
    """
    input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
    labels = species_labels(input_data)
    atom_species = {}

    # The atoms are the same before and after the run moved them, and either
    # file may be missing from an archive.
    structure_path = (find_structure_file(directory, input_data, final=True)
                      or find_structure_file(directory, input_data))
    if structure_path is not None:
        coords = parse_structure_file(structure_path, input_data, directory)
        for atom_number, atom in enumerate(coords.get('atoms', []), start=1):
            species_index = str(atom['species_index'])
            atom_species[atom_number] = species_index
            labels.setdefault(species_index, species_index)

    return labels, atom_species


def parse_structure_file(filepath, input_data=None, directory=None):
    """The contents of a CONQUEST coordinate file, or of an XSF or XYZ file.

    Returns a dict with ``lattice_vectors``, ``total_atoms``,
    ``species_counts`` and ``atoms``, in the units and the convention of the
    file, which ``coordinate_units``, ``coordinates_are_fractional`` and
    ``periodic`` describe.  A file too short to be a structure gives no atoms;
    one that does not exist raises ``FileNotFoundError``, and one that cannot
    be read ``ValueError``.

    Nothing in a coordinate file tells its units or whether its columns are
    fractions of the cell: ``General.DistanceUnits`` and
    ``IO.FractionalAtomicCoords`` of the input do.  ``input_data`` is that
    input, as :func:`parse_conquest_input` returns it; without it, the
    ``Conquest_input`` beside the file is read.
    """
    filepath = os.fspath(filepath)
    data = empty_structure()

    with open(filepath, encoding='utf-8', errors='replace') as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]

    # Let ASE parse XSF (including CONQUEST's PRIMVEC/PRIMCOORD trajectory
    # syntax) and XYZ, rather than treating their text headers as CONQUEST
    # numeric coordinates.
    is_xsf = filepath.lower().endswith('.xsf') or any(line.upper().startswith('PRIMCOORD') for line in lines)
    if is_xsf or filepath.lower().endswith('.xyz'):
        try:
            return _parse_ase_structure_file(filepath, file_format='xsf' if is_xsf else None)
        except Exception as error:  # ASE raises many types for a file it cannot read.
            raise ValueError(f'{os.path.basename(filepath)} cannot be read: '
                             f'{error or type(error).__name__}') from error

    if directory is None:
        directory = os.path.dirname(filepath)
    if input_data is None:
        input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
    data['coordinates_are_fractional'] = read_flag(
        input_data, 'IO.FractionalAtomicCoords', True)
    if not _written_by_conquest(filepath, input_data, directory):
        data['coordinate_units'] = distance_units(
            input_data.get('General.DistanceUnits') or 'Bohr')

    # Three lattice vectors, the number of atoms, then "x y z species flags".
    if len(lines) >= 4:
        try:
            _read_native_structure(lines, data)
        except (ValueError, IndexError) as error:
            raise ValueError(f'{os.path.basename(filepath)} is not a CONQUEST '
                             f'coordinate file: {error}') from error

    return data


def _written_by_conquest(filepath, input_data, directory):
    """Whether the file is the ``coord_next.dat`` that the run left, in Bohr.

    The file the input names as its coordinates, ``IO.Coordinates`` from the
    run ``directory``, is read in the units of the input like any other, even
    under that name.
    """
    if os.path.basename(filepath) != FINAL_STRUCTURE_FILE:
        return False
    named = str(input_data.get('IO.Coordinates') or '').strip()
    return not (named and os.path.realpath(os.path.join(directory, named))
                == os.path.realpath(filepath))


def _read_native_structure(lines, data):
    """Fill ``data`` from the lines of a coordinate file of CONQUEST.

    Like CONQUEST, it reads as many atoms as the file says it has, whatever
    follows them.
    """
    data['lattice_vectors'] = [[fortran_float(x) for x in line.split()] for line in lines[:3]]
    data['total_atoms'] = int(lines[3].split()[0])
    rows = lines[4:4 + data['total_atoms']]
    if len(rows) < data['total_atoms']:
        raise ValueError(f'it says {data["total_atoms"]} atoms and has {len(rows)}')
    for line in rows:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f'an atom needs x, y, z and a species: {line!r}')
        species_index = parts[3]
        data['species_counts'][species_index] = data['species_counts'].get(species_index, 0) + 1
        data['atoms'].append({
            'x': fortran_float(parts[0]),
            'y': fortran_float(parts[1]),
            'z': fortran_float(parts[2]),
            'species_index': species_index,
        })


def cell_and_positions(data):
    """Cell (Angstrom, rows) and fractional positions of a parsed structure.

    ``data`` is what :func:`parse_structure_file` returned.  Either is ``None``
    when the file does not give it; there are no fractional positions without
    a cell of non-zero volume.
    """
    lattice = np.asarray(data.get('lattice_vectors') or [], dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        return None, None
    scale = 1.0 if data.get('coordinate_units') == 'angstrom' else BOHR_TO_ANGSTROM
    lattice = lattice * scale
    if not data.get('atoms'):
        return lattice, None

    positions = np.array([[atom['x'], atom['y'], atom['z']] for atom in data['atoms']],
                         dtype=float)
    if not data.get('coordinates_are_fractional', True):
        positions = (positions * scale).dot(np.linalg.inv(lattice))
    return lattice, positions


def read_cell_and_positions(directory):
    """Cell (Angstrom, rows), fractional positions and species labels.

    The structure is the one the results in ``directory`` belong to (see
    ``final`` in :func:`find_structure_file`).  Raises ``FileNotFoundError``
    when there is none, and ``ValueError`` when it has no cell or no atoms.
    """
    input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
    path = find_structure_file(directory, input_data, final=True)
    if path is None:
        raise FileNotFoundError(
            f'No {FINAL_STRUCTURE_FILE} in {directory}: CONQUEST moved the atoms, '
            'and its results belong to the structure in that file.'
            if moves_atoms(input_data) else f'No coordinate file in {directory}.')
    data = parse_structure_file(path, input_data, directory)
    lattice, fractional = cell_and_positions(data)
    name = os.path.basename(path)
    if lattice is None:
        raise ValueError(f'{name} has no periodic cell.')
    if fractional is None:
        raise ValueError(f'{name} holds no atoms.')

    labels = species_labels(input_data)
    species = [labels.get(str(atom['species_index']), str(atom['species_index']))
               for atom in data['atoms']]
    return lattice, fractional, species
