"""Densities of states: PostProcessCQ's files and what stands in for them."""

import glob
import os
import re

import numpy as np

from ..units import HARTREE_TO_EV
from ._text import fortran_float, read_text
from .bands import find_wavefunction_files, load_band_structure
from .eigenvalues import parse_eigenvalues
from .input import parse_conquest_input, read_flag, uses_kpoint_path  # noqa: F401 (part of this module's interface)
from .structure import read_species_mapping

WAVEFUNCTION_SOURCE = 'Process*WF.dat'
ATOM_SOURCE = 'Atom*DOS*.dat'

#: Angular momenta, in the order of l.
SHELLS = 'spdf'


def _numeric_rows(chunk):
    """Numeric data rows of one spin block, as a rectangular array.

    A run killed mid-write leaves a short final row, and numpy refuses to
    build an array from rows of differing length.  The first complete row
    sets the expected width; rows that do not match it are skipped.
    """
    rows = []
    width = None
    for line in chunk.strip().split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            values = [fortran_float(value) for value in line.split()]
        except ValueError:
            continue
        if not values:
            continue
        if width is None:
            width = len(values)
        elif len(values) != width:
            continue
        rows.append(values)

    return np.array(rows) if rows else None


def _dos_blocks(filepath):
    """The header values and the numeric blocks of a PostProcessCQ DOS file.

    Returns ``(header, blocks)``.  ``header`` holds ``fermi_level`` (eV, 0 when
    the file does not say) and, when the file records it, ``broadening``, the
    Gaussian width already applied, so that a viewer does not silently add a
    second one.  ``blocks`` maps a spin channel to its Fermi level and rows:
    each channel of a spin-polarised run is referred to a level of its own.
    """
    text = read_text(filepath)
    broadening = re.search(r'#\s*Broadening:\s*([-+\d.EeDd]+)', text)

    blocks = {}
    fermi_level = None
    for position, chunk in enumerate(text.split('&'), start=1):
        level = re.search(r'#\s*Original Fermi-level:\s*([-+\d.EeDd]+)', chunk)
        if level:
            fermi_level = fortran_float(level.group(1))
        rows = _numeric_rows(chunk)
        if rows is None or rows.shape[1] < 2:
            continue
        spin = re.search(r'#\s*Spin\s*(\d)', chunk)
        blocks[int(spin.group(1)) if spin else position] = (fermi_level or 0.0, rows)

    levels = [level for level, _ in blocks.values()]
    header = {'fermi_level': levels[0] if levels else fermi_level or 0.0}
    if broadening:
        header['broadening'] = fortran_float(broadening.group(1))
    return header, blocks


def parse_dos_file(filepath):
    """Read the total DOS PostProcessCQ writes to ``DOS.dat``.

    Returns ``{'fermi_level': eV, 1: channel, 2: channel}``, where a channel
    holds ``energy`` (eV, from its own Fermi level), ``total`` (states/eV),
    ``integrated`` (states below that energy) and its own ``fermi_level``.
    The ``fermi_level`` at the top is that of the first channel.
    """
    if not os.path.exists(filepath):
        return {}
    data, blocks = _dos_blocks(filepath)
    for spin, (fermi_level, rows) in blocks.items():
        data[spin] = {'energy': rows[:, 0], 'total': rows[:, 1], 'fermi_level': fermi_level}
        if rows.shape[1] > 2:
            data[spin]['integrated'] = rows[:, 2]
    return data


def spin_degeneracy(n_spins):
    """States per band in each of ``n_spins`` spin channels.

    The DOS of every source counts both spins of a non-spin-polarised run,
    as PostProcessCQ does (``spin_fac`` in ``process_module.f90``), so that
    ``DOS.dat``, ``Atom*DOS*.dat``, ``eigenvalues.dat`` and the
    ``Process*WF.dat`` projection agree and integrate to electrons.
    """
    return 2.0 if n_spins == 1 else 1.0


def parse_eigenvalues_file(filepath, spacing=0.01, max_points=40001):
    """Build a total DOS from CONQUEST's ``eigenvalues.dat`` output.

    CONQUEST stores eigenvalues and Fermi levels in Hartree.  The returned
    energy axis is in eV and referenced to the Fermi level, matching the plot
    convention used by the viewer.  K-point weights are included, so the
    integral of each spin DOS is the number of bands for that spin, doubled
    for a non-spin-polarised run (one Fermi level): like PostProcessCQ's
    ``DOS.dat``, the DOS counts both spins.

    The states are histogrammed, unbroadened, into bins of ``spacing`` eV (or
    wider, once the eigenvalues span more than ``max_points`` of them), fine
    enough for the viewers to broaden by a few hundredths of an eV whatever
    the range of the eigenvalues.
    """
    eigen = parse_eigenvalues(filepath)
    if eigen is None or not eigen['eigenvalues'].size:
        return {}

    degeneracy = spin_degeneracy(eigen['n_spins'])
    weights = np.broadcast_to(eigen['kpoint_weights'][:, None],
                              eigen['eigenvalues'].shape[1:])
    fermi_levels = eigen['fermi_level'] * HARTREE_TO_EV
    data = {'fermi_level': float(fermi_levels[0])}
    for spin, fermi_level in enumerate(fermi_levels, start=1):
        energies = eigen['eigenvalues'][spin - 1] * HARTREE_TO_EV - fermi_level
        margin = max(0.5, 0.025 * np.ptp(energies))
        grid, histogram = _state_histogram(energies, margin, spacing, max_points)
        data[spin] = {'energy': grid, 'total': degeneracy * histogram(energies, weights),
                      'fermi_level': float(fermi_level)}
    return data


def _state_histogram(energies, margin, spacing, max_points):
    """An energy grid over ``energies``, and the function that fills it.

    The function maps ``(energies, weights)`` onto a density (per eV) on the
    grid, whose points are the centres of the bins.
    """
    low, high = float(np.min(energies)) - margin, float(np.max(energies)) + margin
    n_points = int(min(max((high - low) / spacing, 2001), max_points))
    grid = np.linspace(low, high, n_points)
    width = grid[1] - grid[0]
    edges = np.concatenate(([grid[0] - width / 2], grid + width / 2))

    def histogram(values, weights):
        counts, _ = np.histogram(np.ravel(values), bins=edges, weights=np.ravel(weights))
        return counts / width

    return grid, histogram


def _edges(grid):
    """The limits of the bins centred on the points of ``grid``."""
    middle = (grid[1:] + grid[:-1]) / 2
    return np.concatenate(([2 * grid[0] - middle[0]], middle, [2 * grid[-1] - middle[-1]]))


def common_grid(grids):
    """One energy grid that covers every one of ``grids``, at least as fine.

    Each spin channel can have a grid of its own, referred to its own Fermi
    level.
    """
    grids = [np.asarray(grid, dtype=float) for grid in grids]
    first = grids[0]
    if all(grid.shape == first.shape and np.allclose(grid, first) for grid in grids[1:]):
        return first
    limits = [_edges(grid) for grid in grids if grid.size > 1]
    low = min(edges[0] for edges in limits)
    high = max(edges[-1] for edges in limits)
    spacing = min(np.diff(edges).min() for edges in limits)
    edges = np.linspace(low, high, int(np.ceil((high - low) / spacing - 1e-9)) + 1)
    return (edges[1:] + edges[:-1]) / 2


def rebin(grid, energy, values):
    """``values``, a DOS on the grid ``energy``, on the grid ``grid``.

    The states below each limit of the new bins are what is interpolated, so
    their number does not change, as it would if the heights were.
    """
    energy, values = np.asarray(energy, dtype=float), np.asarray(values, dtype=float)
    if energy.shape == np.shape(grid) and np.allclose(energy, grid):
        return values
    edges, new_edges = _edges(energy), _edges(np.asarray(grid, dtype=float))
    states = np.concatenate(([0.0], np.cumsum(values * np.diff(edges))))
    return np.diff(np.interp(new_edges, edges, states)) / np.diff(new_edges)


def total_dos_from_pdos(pdos):
    """Sum atom-projected DOS curves into the authoritative total DOS."""
    total_dos = {}
    channels = {}
    for atom_data in pdos.values():
        for spin, curves in atom_data.items():
            if isinstance(spin, int) and np.size(curves['energy']):
                channels.setdefault(spin, []).append(curves)
    for spin, curves in channels.items():
        # The files of one run share a grid; files made with other energy
        # limits do not, and no state may fall off the sum.
        grid = common_grid([c['energy'] for c in curves])
        total_dos[spin] = {'energy': grid.copy(),
                           'total': sum(rebin(grid, c['energy'], c['total']) for c in curves)}
        if 'fermi_level' in curves[0]:
            total_dos[spin]['fermi_level'] = curves[0]['fermi_level']

    if total_dos:
        first_atom_data = next(iter(pdos.values()))
        total_dos['fermi_level'] = first_atom_data.get('fermi_level', 0.0)
    return total_dos


def parse_pdos_file(filepath):
    """Read one ``Atom*DOS_l.dat`` or ``Atom*DOS_lm.dat`` of PostProcessCQ.

    The layout is that of :func:`parse_dos_file`; each channel has the curves
    ``s``, ``p`` and ``d`` the file resolves, and an lm-resolved file also
    ``p_sub`` and ``d_sub``, the lists of their m components.

    The m components are in whatever frame PostProcessCQ projected onto.  With
    ``Process.RotatePDOS T`` that is a local frame of the atom, which the file
    does not say; :func:`load_all_pdos` reports it as ``rotated_projection``.
    The summed p and d do not depend on it, because the rotation is unitary
    within each l shell.
    """
    if not os.path.exists(filepath):
        return {}
    data, blocks = _dos_blocks(filepath)
    # The name tells the layout; the number of columns does not, since s, p, d
    # and f take as many as s and the three p.
    m_resolved = 'DOS_lm' in os.path.basename(filepath)
    for spin, (fermi_level, rows) in blocks.items():
        channel = {'energy': rows[:, 0], 'total': rows[:, 1], 'fermi_level': fermi_level}
        n_columns = rows.shape[1]
        if not m_resolved:
            # Energy, total, then one column per l.
            for column, shell in zip(range(2, n_columns), SHELLS):
                channel[shell] = rows[:, column]
        elif n_columns > 2:
            # Energy, total, then one column per m of each l.
            channel['s'] = rows[:, 2]
            for shell, first, last in (('p', 3, 6), ('d', 6, 11), ('f', 11, 18)):
                if n_columns >= last:
                    channel[shell] = rows[:, first:last].sum(axis=1)
                    channel[shell + '_sub'] = list(rows[:, first:last].T)
        data[spin] = channel
    return data


def pdos_from_wavefunctions(directory, spacing=0.01, max_points=40001):
    """Atom- and l-resolved DOS from CONQUEST's wavefunction coefficients.

    Without PostProcessCQ there are no ``Atom*DOS*.dat`` files, but a run with
    ``IO.outputWF T`` and ``IO.write_proj_DOS T`` still holds everything a
    projected DOS needs: the band viewer's Mulliken projection cube.  The
    states are histogrammed with their k-point weights onto a fine grid in eV
    relative to the Fermi level, unbroadened, so that the viewer's broadening
    is the only one applied.  A non-spin-polarised run counts both spins, as
    PostProcessCQ's files do, so the two sources give the same curves.

    Returns ``(total_dos, pdos)`` in the layouts of
    :func:`parse_eigenvalues_file` and :func:`parse_pdos_file`, or two empty
    dicts when the directory has no wavefunction files.  Files that are there
    but cannot be used raise ``ValueError``.  The projected curves cover only
    the bands CONQUEST wrote coefficients for; the total covers every band.
    """
    if not any(find_wavefunction_files(directory, spin=spin) for spin in (None, 1)):
        return {}, {}

    bands = load_band_structure(directory)
    if not bands.has_projections:
        raise ValueError(bands.projection_error
                         or f'No ProcessSij*WF.dat files in {directory}.')

    basis = bands.basis_map
    shell_of = basis.group_keys('angular_momentum')
    weights = bands.spin_degeneracy * np.asarray(bands.kpoint_weights, dtype=float)

    total_dos = {'fermi_level': float(bands.fermi_level[0])}
    pdos = {}
    for spin in range(bands.n_spins):
        channel = spin + 1
        fermi_level = float(bands.fermi_level[spin])
        all_energies = bands.energies_relative(spin)
        projected = bands.projected_energies(spin)
        cube = np.nan_to_num(bands.cube(spin))

        grid, histogram = _state_histogram(all_energies, 0.5, spacing, max_points)
        total_dos[channel] = {
            'energy': grid,
            'total': histogram(all_energies,
                               np.broadcast_to(weights[:, None], all_energies.shape)),
            'fermi_level': fermi_level,
        }

        for atom in range(basis.n_atoms):
            atom_cube = cube[:, :, atom, :] * weights[:, None, None]
            curves = {'energy': grid, 'fermi_level': fermi_level,
                      'total': histogram(projected, atom_cube.sum(axis=2))}
            for shell in SHELLS:
                mask = shell_of[atom] == shell
                if np.any(mask):
                    curves[shell] = histogram(projected, atom_cube[:, :, mask].sum(axis=2))
            pdos.setdefault(atom + 1, {'fermi_level': total_dos['fermi_level']})[
                channel] = curves

    return total_dos, pdos


def uses_rotated_projection(directory):
    """Whether PostProcessCQ projected the pDOS onto rotated local axes.

    ``Process.RotatePDOS T`` makes PostProcessCQ rotate the wavefunction
    coefficients into a per-atom local frame before projecting, so the
    individual ``m`` columns of ``Atom*DOS_lm.dat`` refer to that frame rather
    than to the simulation cell.  Nothing in the file itself records this, so
    the only way to know is the input file.

    Totals summed over a whole ``l`` shell are unaffected: the rotation is
    unitary within each shell.
    """
    input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
    return read_flag(input_data, 'Process.RotatePDOS', False)


def companion_dos_directory(directory):
    """The ``pdos/`` Monkhorst-Pack run next to a band-structure run, if any.

    The examples' run scripts put the dense-mesh DOS calculation there, and
    the band viewer already looks for it.
    """
    companion = os.path.join(directory, 'pdos')
    for pattern in ('Atom*DOS*.dat', 'DOS.dat', 'eigenvalues.dat'):
        if glob.glob(os.path.join(companion, pattern)):
            return companion
    return None


def resolve_dos_directory(directory):
    """The directory whose DOS should be shown for ``directory``.

    A band-structure run samples lines through the Brillouin zone, so its
    eigenvalues do not give a DOS.  When it has a ``pdos/`` Monkhorst-Pack
    companion (as the examples' run scripts create) and no PostProcessCQ
    output of its own, the companion is used instead.
    """
    companion = companion_dos_directory(directory)
    if companion is None:
        return directory
    has_own_pdos = bool(glob.glob(os.path.join(directory, 'Atom*DOS*.dat')))
    if uses_kpoint_path(directory) or not has_own_pdos:
        return companion
    return directory


def load_all_pdos(directory, project_wavefunctions=True):
    """
    Loads all pdos data from a directory.

    ``project_wavefunctions`` falls back on the ``Process*WF.dat`` projection
    when there are no ``Atom*DOS*.dat`` files; callers that project the
    wavefunctions themselves can switch it off.
    Returns:
    - species_labels (dict)
    - atom_species (dict)
    - total_dos (dict)
    - pdos (dict mapping atom index -> dict with spins)
    - pdos_source (str or None): 'Atom*DOS*.dat' or 'Process*WF.dat'
    - projection_error (str or None): why the wavefunction files there are
      could not be projected
    - total_dos_source (str or None): the file the total comes from; it says
      so when the total is that of some of the atoms only
    - rotated_projection (bool): the m columns are in per-atom local axes
    - kpoint_path (bool): the eigenvalues lie on a band-structure path
      (``Diag.KspaceLines T``), which does not sample the Brillouin zone
    """
    species_labels, atom_species = read_species_mapping(directory)

    file_total_dos = parse_dos_file(os.path.join(directory, 'DOS.dat'))

    pdos = {}
    for filepath in sorted(glob.glob(os.path.join(directory, ATOM_SOURCE))):
        # Extract atom index from filename
        basename = os.path.basename(filepath)
        match = re.search(r'Atom(\d+)DOS', basename)
        if match:
            atom_idx = int(match.group(1))
            pdos[atom_idx] = parse_pdos_file(filepath)

    # Without PostProcessCQ output, project the wavefunction coefficients
    # instead, so the species, orbital and atom views still have data.
    pdos_source = ATOM_SOURCE if pdos else None
    wavefunction_total = {}
    projection_error = None
    if not pdos and project_wavefunctions:
        try:
            wavefunction_total, pdos = pdos_from_wavefunctions(directory)
        except (OSError, ValueError, MemoryError) as error:
            # The eigenvalues still give a total DOS.
            projection_error = str(error)
        if pdos:
            pdos_source = WAVEFUNCTION_SOURCE

    # Prefer the sum of the atom-projected curves, then a standalone DOS file,
    # then the wavefunctions' own total (every band, not just the projected
    # window).  If none was calculated, a diagonalisation run can still supply
    # a useful total DOS through its eigenvalues.
    #
    # Process.n_atoms_pDOS makes PostProcessCQ project some atoms only: their
    # sum is not the total of the cell.
    total_dos = {}
    total_dos_source = None
    if pdos_source == ATOM_SOURCE:
        # Without a coordinate file nothing says how many atoms there are.  A
        # file of an atom the run does not have, or with no curve, is left
        # over from another run or cut short.
        usable = {index for index, atom_data in pdos.items()
                  if any(isinstance(spin, int) and np.size(curves['energy'])
                         for spin, curves in atom_data.items())}
        every_atom = bool(atom_species) and usable == set(pdos) == set(atom_species)
        if every_atom or not file_total_dos:
            total_dos = total_dos_from_pdos(pdos)
            total_dos_source = ATOM_SOURCE
            if not every_atom:
                if atom_species:
                    missing = len(set(atom_species) - usable)
                    extra = len(set(pdos) - set(atom_species))
                    notes = [f'{missing} of {len(atom_species)} atoms missing'] if missing else []
                    notes += [f'{extra} files of atoms the run does not have'] if extra else []
                    total_dos_source += f' ({"; ".join(notes)})'
                else:
                    total_dos_source += f' ({len(pdos)} atoms; there may be more)'
    if total_dos:
        pass
    elif file_total_dos:
        total_dos = file_total_dos
        total_dos_source = 'DOS.dat'
    elif wavefunction_total:
        total_dos = wavefunction_total
        total_dos_source = WAVEFUNCTION_SOURCE
    else:
        total_dos = parse_eigenvalues_file(os.path.join(directory, 'eigenvalues.dat'))
        if total_dos:
            total_dos_source = 'eigenvalues.dat'

    source_broadening = None
    if total_dos_source == 'DOS.dat':
        source_broadening = file_total_dos.get('broadening')
    elif pdos_source == ATOM_SOURCE and total_dos:
        source_broadening = next(
            (atom_data['broadening'] for atom_data in pdos.values() if atom_data.get('broadening', 0.0) > 0.0),
            None
        )

    # Process.sigma_DOS is given in Hartree, while the DOS files and the viewer
    # both work in eV, so convert it.  This is the only path that fires in
    # practice: PostProcessCQ does not record the broadening in the file
    # header.  It is used only when the files themselves do not report it.
    if source_broadening is None:
        input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))
        try:
            # PostProcessCQ's default (read_module.f90), not zero.
            configured_sigma = fortran_float(input_data.get('Process.sigma_DOS', '0.001'))
        except ValueError:
            configured_sigma = 0.0
        if configured_sigma > 0.0 and (
                total_dos_source == 'DOS.dat' or pdos_source == ATOM_SOURCE):
            source_broadening = configured_sigma * HARTREE_TO_EV

    return {
        'species_labels': species_labels,
        'atom_species': atom_species,
        'total_dos': total_dos,
        'total_dos_source': total_dos_source,
        'source_broadening': source_broadening,
        'pdos_source': pdos_source,
        'projection_error': projection_error,
        # PostProcessCQ applies Process.RotatePDOS; the wavefunction
        # projection is always in the simulation-cell frame.
        'rotated_projection': (pdos_source != WAVEFUNCTION_SOURCE
                               and uses_rotated_projection(directory)),
        'kpoint_path': uses_kpoint_path(directory),
        'pdos': pdos
    }
