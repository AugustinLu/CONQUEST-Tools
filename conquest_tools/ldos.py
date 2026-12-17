"""Local density of states along a direction of the cell (LDOS profile).

The map shows where in the cell the states of each energy sit, along the
normal of a family of lattice planes: across an interface, a grain boundary or
a slab.  It is built from the atom-projected DOS the PDOS viewer already reads
(``Atom*DOS*.dat`` from PostProcessCQ, or the Mulliken projection of
``Process*WF.dat``), by spreading the DOS of every atom over a Gaussian of
width ``sigma_z`` centred on the atom:

    LDOS(z, E) = sum_a  PDOS_a(E) * g(z - z_a; sigma_z)

summed over the periodic images of each atom.  ``g`` has unit area, so the
map is in states/eV/Angstrom and its integral over one period is the summed
projected DOS.  The Gaussian replaces the per-atom bins of a histogram, which
give a striped profile whose stripes depend on where the bin edges fall.

The map is per simulation cell: it is the LDOS summed over the cell's extent
parallel to the planes (an area V/d), so its average over the period is the
cell's DOS divided by the period d.  Maps of different planes of one crystal
therefore differ in scale by their periods.  States count both spins of a
non-spin-polarised run, as PostProcessCQ counts them, whichever the source.

Two limits to keep in mind.  The spatial resolution is that of the atomic
projection: states are attributed to atoms, never to the space between them,
so ``sigma_z`` should be about an interlayer spacing, not much less.  And the
projected DOS is a Mulliken one, whose atom shares can be slightly negative;
the map can therefore dip a little below zero.

Nothing here needs the GUI; :mod:`conquest_gui.ldos_plot` draws the result.
"""

import math
import re

import numpy as np

from .io.pdos import (
    SHELLS, WAVEFUNCTION_SOURCE, common_grid, load_all_pdos, rebin, resolve_dos_directory,
)
from .io.structure import read_cell_and_positions

#: Miller indices of the plane family whose normal each named axis follows.
#: For the orthorhombic cells of standard CONQUEST, x, y and z are the cell
#: vectors a, b and c.
AXES = {'a': (1, 0, 0), 'b': (0, 1, 0), 'c': (0, 0, 1),
        'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}

#: Sources that are histograms of individual states, which need broadening
#: in energy before they can be read (PostProcessCQ curves are broadened).
HISTOGRAM_SOURCES = ('eigenvalues.dat', WAVEFUNCTION_SOURCE)
DEFAULT_ENERGY_SIGMA = 0.1

CHANNELS = ('total', *SHELLS)

# Gaussians are cut off this many widths from their centre.
_CUTOFF = 6.0
_MAX_POSITIONS = 2000
_MAX_MILLER = 24
_MAX_ENERGIES = 4000


class AtomicPDOS:
    """Atom-projected DOS of a calculation, with the atoms' positions.

    ``curves[spin][channel]`` has shape ``(n_atoms, n_energies)`` on the
    common grid :attr:`energy` (eV, relative to the Fermi level, each spin
    channel to its own when they differ); ``spin`` is 1 or 2 and ``channel`` one of :data:`CHANNELS`.  An atom without projected
    data has zero rows, and :attr:`has_data` says which ones do.
    """

    def __init__(self, lattice, fractional, species, energy, curves,
                 directory=None, source=None, source_broadening=None,
                 has_data=None):
        self.lattice = np.asarray(lattice, dtype=float)
        self.fractional = np.asarray(fractional, dtype=float)
        self.species = list(species)
        self.energy = np.asarray(energy, dtype=float)
        self.curves = curves
        self.directory = directory
        self.source = source
        self.source_broadening = source_broadening
        n_atoms = len(self.species)
        self.has_data = (np.ones(n_atoms, dtype=bool) if has_data is None
                         else np.asarray(has_data, dtype=bool))

    @property
    def n_atoms(self):
        return len(self.species)

    @property
    def spins(self):
        return sorted(self.curves)

    @property
    def species_labels(self):
        """Species in order of first appearance."""
        seen = []
        for label in self.species:
            if label not in seen:
                seen.append(label)
        return seen

    @property
    def channels(self):
        """Channels present for every spin."""
        found = [channel for channel in CHANNELS
                 if all(channel in self.curves[spin] for spin in self.curves)]
        return found

    @property
    def is_histogram(self):
        """Whether the curves are unbroadened histograms of states."""
        return self.source in HISTOGRAM_SOURCES

    @property
    def default_energy_sigma(self):
        """The energy broadening that makes the source readable."""
        return DEFAULT_ENERGY_SIGMA if self.is_histogram else 0.0

    @property
    def cartesian(self):
        """Positions in Angstrom."""
        return self.fractional.dot(self.lattice)


def load_atomic_pdos(directory, pdos_data=None, resolve=True):
    """Gather what an LDOS profile needs from a calculation directory.

    ``pdos_data`` is the result of :func:`conquest_tools.io.pdos.load_all_pdos`
    for ``directory`` when the caller already has it (the PDOS viewer does);
    otherwise it is read.  With ``resolve``, a band-structure run is replaced
    by its ``pdos/`` companion, as in the PDOS viewer.

    Raises ``ValueError`` when the directory has no atom-projected DOS or when
    its atoms do not match the coordinate file.
    """
    if resolve and pdos_data is None:
        directory = resolve_dos_directory(directory)
    if pdos_data is None:
        pdos_data = load_all_pdos(directory)

    pdos = pdos_data.get('pdos') or {}
    if not pdos:
        raise ValueError(
            'No atom-projected DOS in %s. An LDOS profile needs Atom*DOS*.dat '
            'from PostProcessCQ (Process.Job pdos), or the Process*WF.dat files '
            'written with IO.outputWF T, IO.write_proj_DOS T and '
            'IO.MatrixFile.BinaryFormat F.%s'
            % (directory, ' ' + pdos_data['projection_error']
               if pdos_data.get('projection_error') else ''))
    if pdos_data.get('kpoint_path'):
        raise ValueError(
            'The k-points of %s lie on a band-structure path, which does not '
            'sample the Brillouin zone: it gives no density of states. Use a '
            'Monkhorst-Pack run (in a pdos/ subdirectory it is found by '
            'itself).' % directory)

    lattice, fractional, species = read_cell_and_positions(directory)
    n_atoms = len(species)
    if max(pdos) > n_atoms:
        raise ValueError(
            'The projected DOS names atom %d but the coordinate file holds %d '
            'atoms; they come from different runs.' % (max(pdos), n_atoms))

    channels_read = [atom_data[key] for atom_data in pdos.values()
                     for key in atom_data if isinstance(key, int)]
    spins = sorted({key for atom_data in pdos.values()
                    for key in atom_data if isinstance(key, int)})
    energy = common_grid([np.asarray(channel['energy'], dtype=float)
                           for channel in channels_read])
    # Both sources count both spins of a non-spin-polarised run
    # (io.pdos.spin_degeneracy), so the map is the same from either.
    source = pdos_data.get('pdos_source')

    curves = {}
    has_data = np.zeros(n_atoms, dtype=bool)
    for spin in spins:
        channels = {}
        for channel in CHANNELS:
            # A shell an atom has no orbitals of (no d on oxygen) is a zero
            # curve, not a reason to drop the channel.
            if not any(channel in atom_data.get(spin, {}) for atom_data in pdos.values()):
                continue
            block = np.zeros((n_atoms, energy.size))
            for atom, atom_data in pdos.items():
                spin_data = atom_data.get(spin, {})
                if channel not in spin_data:
                    continue
                values = np.asarray(spin_data[channel], dtype=float)
                block[atom - 1] = rebin(energy, spin_data['energy'], values)
                has_data[atom - 1] = True
            channels[channel] = block
        curves[spin] = channels

    return AtomicPDOS(lattice, fractional, species, energy, curves,
                      directory=directory,
                      source=source,
                      source_broadening=pdos_data.get('source_broadening'),
                      has_data=has_data)


def miller_indices(direction):
    """Reduced Miller indices for an axis name or an ``(h, k, l)`` triple."""
    if isinstance(direction, str):
        key = direction.strip().lower()
        if key in AXES:
            return AXES[key]
        parts = re.findall(r'-?\d+', direction)
        if len(parts) != 3:
            raise ValueError('Unknown direction %r: give a, b, c (x, y, z) or '
                             'three Miller indices.' % direction)
        direction = parts
    hkl = tuple(int(value) for value in direction)
    if len(hkl) != 3 or not any(hkl):
        raise ValueError('Miller indices need three integers, not all zero.')
    divisor = math.gcd(math.gcd(abs(hkl[0]), abs(hkl[1])), abs(hkl[2]))
    hkl = tuple(value // divisor for value in hkl)
    if max(abs(value) for value in hkl) > _MAX_MILLER:
        # The search for in-plane lattice vectors grows as the cube of them:
        # (1000 1 0) would need about 200 GB.
        raise ValueError('Miller indices up to %d are supported, not %s.'
                         % (_MAX_MILLER, hkl))
    return hkl


def in_plane_lattice_vectors(lattice, direction):
    """Two lattice vectors spanning the lattice of the planes ``(hkl)``.

    Returns ``(v, w, v_indices, w_indices)``: Cartesian vectors (Angstrom) and
    their integer coordinates on the cell vectors.  ``v`` is the shortest
    lattice vector lying in the planes and ``w`` the shortest one not
    parallel to it, which together form a basis of that 2-D lattice (so
    ``|v x w|`` times the plane spacing is the cell volume).  A lattice vector
    lies in the planes when ``h n1 + k n2 + l n3 = 0``.
    """
    hkl = np.array(miller_indices(direction))
    lattice = np.asarray(lattice, dtype=float)
    volume = abs(np.linalg.det(lattice))
    spacing = plane_geometry_spacing(lattice, hkl)
    largest = int(np.max(np.abs(hkl)))
    for reach in range(largest + 1, largest + 8):
        steps = np.arange(-reach, reach + 1)
        grid = np.array(np.meshgrid(steps, steps, steps, indexing='ij')).reshape(3, -1).T
        grid = grid[(grid.dot(hkl) == 0) & np.any(grid != 0, axis=1)]
        vectors = grid.dot(lattice)
        order = np.argsort(np.linalg.norm(vectors, axis=1), kind='stable')
        v_index = order[0]
        v = vectors[v_index]
        for w_index in order[1:]:
            w = vectors[w_index]
            area = np.linalg.norm(np.cross(v, w))
            if area > 1e-8 * np.dot(v, v):
                break
        if abs(area * spacing - volume) < 1e-6 * volume:
            # Signs are free: make the first non-zero index positive.
            result = []
            for vector, index in ((v, grid[v_index]), (w, grid[w_index])):
                sign = -1 if index[np.nonzero(index)[0][0]] < 0 else 1
                result.append((sign * vector, tuple(int(sign * i) for i in index)))
            return result[0][0], result[1][0], result[0][1], result[1][1]
    raise ValueError('No in-plane lattice basis found for %r.' % (tuple(hkl),))


def plane_geometry_spacing(lattice, direction):
    """Spacing of the planes ``(hkl)`` in Angstrom (the profile's period)."""
    hkl = miller_indices(direction)
    reciprocal = np.linalg.inv(np.asarray(lattice, dtype=float)).T
    return 1.0 / np.linalg.norm(np.dot(hkl, reciprocal))


def plane_geometry(lattice, direction):
    """Normal, spacing and an in-plane axis of the planes ``(hkl)``.

    Returns ``(hkl, normal, period, in_plane)``: the reduced indices, the unit
    normal, the spacing of the planes in Angstrom (the period of the profile)
    and the unit vector along the shortest lattice vector lying in the
    planes, for drawing the structure.
    """
    hkl = miller_indices(direction)
    lattice = np.asarray(lattice, dtype=float)
    reciprocal = np.linalg.inv(lattice).T          # rows b_i, a_i.b_j = delta_ij
    g_vector = np.dot(hkl, reciprocal)
    length = np.linalg.norm(g_vector)
    normal = g_vector / length
    in_plane = in_plane_lattice_vectors(lattice, hkl)[0]
    in_plane = in_plane / np.linalg.norm(in_plane)
    return hkl, normal, 1.0 / length, in_plane


#: A profile whose period is shorter than this many spatial widths is close
#: to flat: neighbouring atoms' Gaussians overlap across the whole period.
MIN_PERIOD_PER_SIGMA = 3.0


def flat_profile_warning(period, sigma_z):
    """A warning when ``sigma_z`` is too wide for the period, else ``None``."""
    if period < MIN_PERIOD_PER_SIGMA * sigma_z:
        return ('The period, %.2f \u00c5, is less than %g \u03c3z (%.2f \u00c5): '
                'the profile will look nearly flat. Use a smaller \u03c3z or '
                'lower Miller indices.' % (period, MIN_PERIOD_PER_SIGMA, sigma_z))
    return None


def axis_label(lattice, direction):
    """A label for the position axis of the profile."""
    hkl, normal, _, _ = plane_geometry(lattice, direction)
    for index, name in enumerate('xyz'):
        if abs(abs(normal[index]) - 1.0) < 1e-6 and hkl.count(0) == 2:
            return '%s (Å)' % name
    return 'Distance along the (%d %d %d) normal (Å)' % hkl


def plane_coordinates(fractional, lattice, direction, shift=0.0):
    """Position of each atom along the normal of ``(hkl)``, in ``[0, period)``.

    ``shift`` moves the origin by that fraction of the period, to bring a
    region that straddles the cell boundary into one piece.
    """
    hkl, _, period, _ = plane_geometry(lattice, direction)
    phase = np.asarray(fractional, dtype=float).dot(hkl) + shift
    return np.mod(phase, 1.0) * period, period


def gaussian_broaden(energy, values, sigma):
    """Gaussian broadening of curves sampled on an even energy grid.

    ``values`` is ``(..., n_energies)``.  The kernel sums to one on the
    grid, so states within the grid are conserved even for a ``sigma``
    narrower than the grid spacing, and the result always has the length of
    the input, however wide the kernel (states broadened past the ends of
    the grid are lost).
    """
    values = np.asarray(values, dtype=float)
    if sigma <= 0 or energy.size < 2:
        return values
    spacing = (energy[-1] - energy[0]) / (energy.size - 1)
    if spacing <= 0:
        return values
    reach = int(np.ceil(_CUTOFF * sigma / spacing))
    offsets = np.arange(-reach, reach + 1) * spacing
    # Normalised on the grid rather than analytically: a Gaussian sampled
    # more coarsely than sigma does not sum to its area.
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    flat = values.reshape(-1, values.shape[-1])
    result = np.empty_like(flat)
    for row, curve in enumerate(flat):
        # The centre of the full convolution, which 'same' only gives when
        # the kernel is no longer than the curve.
        result[row] = np.convolve(curve, kernel, mode='full')[reach:reach + curve.size]
    return result.reshape(values.shape)


class LDOSProfile:
    """A computed LDOS map and its decomposition by species.

    ``maps[label]`` has shape ``(n_positions, n_energies)`` in states/eV/A,
    for the orbital :attr:`channel`; :attr:`total` sums the species in
    :attr:`selected`.  When the channel is an l shell (``'s'``, ``'p'``,
    ``'d'``), :attr:`all_orbital_maps` holds the same maps over all orbitals,
    so that a slice's DOS can be shown with its total; for the ``'total'``
    channel they are the same maps.
    """

    def __init__(self, positions, energy, maps, period, hkl, label,
                 selected=None, spin='sum', channel='total', sigma_z=None,
                 sigma_e=None, shift=0.0, all_orbital_maps=None):
        self.positions = positions
        self.energy = energy
        self.maps = maps
        self.all_orbital_maps = maps if all_orbital_maps is None else all_orbital_maps
        self.period = period
        self.hkl = hkl
        self.axis_label = label
        self.selected = list(selected if selected is not None else maps)
        self.spin = spin
        self.channel = channel
        self.sigma_z = sigma_z
        self.sigma_e = sigma_e
        self.shift = shift

    @property
    def spacing(self):
        return self.positions[1] - self.positions[0] if self.positions.size > 1 else self.period

    @property
    def total(self):
        """The map of the selected species."""
        result = np.zeros((self.positions.size, self.energy.size))
        for label in self.selected:
            result += self.maps[label]
        return result

    def window_mask(self, window=None):
        """Positions inside ``window`` (``(low, high)`` in Angstrom).

        ``low > high`` selects a window that wraps around the cell boundary.
        """
        if window is None:
            return np.ones(self.positions.size, dtype=bool)
        low, high = window
        if low <= high:
            return (self.positions >= low) & (self.positions <= high)
        return (self.positions >= low) | (self.positions <= high)

    def layer_dos(self, window=None, all_orbitals=False):
        """DOS of a slice of the cell, by species, in states/eV.

        Integrates the maps over the positions in ``window`` (every position
        when ``None``).  Returns ``{label: curve}`` plus ``'Total'`` for the
        selected species, for the profile's orbital channel, or over all
        orbitals with ``all_orbitals``.
        """
        mask = self.window_mask(window)
        maps = self.all_orbital_maps if all_orbitals else self.maps
        curves = {label: maps[label][mask].sum(axis=0) * self.spacing
                  for label in maps}
        curves['Total'] = sum((curves[label] for label in self.selected),
                              np.zeros(self.energy.size))
        return curves

    def band_edges(self, threshold=0.05, reference=0.0):
        """Local valence and conduction band edges along the profile.

        At each position the edges are the energies nearest to ``reference``
        (eV, default the Fermi level) below and above it where the LDOS of
        the selected species exceeds ``threshold`` times the largest value of
        the cell-averaged LDOS.  A position whose LDOS already exceeds it at
        ``reference`` is metallic there: both edges sit at ``reference``.
        Edges that are not found within the energy window are NaN.

        The values depend on ``threshold`` and on both broadenings, so compare
        edges computed with the same settings rather than reading them as
        band offsets on their own.
        """
        total = self.total
        average = total.mean(axis=0)
        level = threshold * float(np.max(average)) if np.max(average) > 0 else np.inf
        above = total > level

        # First point at or above the reference; the window may hold none.
        start = int(np.searchsorted(self.energy, reference))
        inside = self.energy[0] <= reference <= self.energy[-1]
        valence = np.full(self.positions.size, np.nan)
        conduction = np.full(self.positions.size, np.nan)
        for row in range(self.positions.size):
            filled = above[row]
            below = np.nonzero(filled[:start])[0]
            over = np.nonzero(filled[start:])[0]
            if below.size:
                valence[row] = self.energy[below[-1]]
            if over.size:
                conduction[row] = self.energy[start + over[0]]
            if inside and filled[start]:
                valence[row] = conduction[row] = reference
        return valence, conduction

    def save(self, path):
        """Write the map of the selected species.

        ``.npz`` stores the arrays (positions, energy, total and each species);
        any other name is text: one block per position, blank lines between
        blocks, columns ``position energy ldos`` -- the layout of gnuplot's
        ``splot ... with pm3d``.
        """
        total = self.total
        if str(path).lower().endswith('.npz'):
            arrays = {'position': self.positions, 'energy': self.energy, 'ldos': total}
            for label, values in self.maps.items():
                arrays['ldos_' + re.sub(r'\W', '_', label)] = values
            np.savez_compressed(path, **arrays)
            return
        with open(path, 'w') as handle:
            handle.write('# LDOS profile along the (%d %d %d) normal, period %.6f A\n'
                         % (tuple(self.hkl) + (self.period,)))
            handle.write('# species: %s; channel: %s; spin: %s\n'
                         % (', '.join(self.selected), self.channel, self.spin))
            handle.write('# sigma_z = %g A, sigma_E = %g eV, origin shift = %g\n'
                         % (self.sigma_z, self.sigma_e, self.shift))
            handle.write('# position(A)  E-E_F(eV)  LDOS(states/eV/A)\n')
            for row, position in enumerate(self.positions):
                block = np.column_stack((np.full(self.energy.size, position),
                                         self.energy, total[row]))
                np.savetxt(handle, block, fmt='%.6f %.6f %.6e')
                handle.write('\n')


def _energy_slice(energy, window, sigma):
    """Indices of the grid points needed to broaden onto ``window``."""
    if window is None:
        return slice(0, energy.size)
    margin = _CUTOFF * max(sigma, 0.0)
    low = int(np.searchsorted(energy, window[0] - margin, side='left'))
    high = int(np.searchsorted(energy, window[1] + margin, side='right'))
    return slice(max(low - 1, 0), min(high + 1, energy.size))


def compute_ldos(data, direction='c', sigma_z=1.0, sigma_e=None,
                 energy_window=(-6.0, 6.0), spin='sum', channel='total',
                 species=None, shift=0.0, n_positions=None):
    """Compute the LDOS profile of an :class:`AtomicPDOS`.

    * ``direction``: ``'a'``, ``'b'``, ``'c'`` (or ``'x'``, ``'y'``,
      ``'z'``), or Miller indices ``(h, k, l)``; the profile runs along the
      normal of those planes, over one plane spacing.
    * ``sigma_z``: width (Angstrom) of the Gaussian each atom is spread over.
    * ``sigma_e``: energy broadening in eV, applied on top of the source's;
      ``None`` chooses :attr:`AtomicPDOS.default_energy_sigma`.
    * ``energy_window``: ``(low, high)`` relative to the Fermi level, or
      ``None`` for the whole grid.
    * ``spin``: ``'sum'``, 1 or 2.
    * ``channel``: ``'total'``, ``'s'``, ``'p'`` or ``'d'``.
    * ``species``: labels whose map :attr:`LDOSProfile.total` sums (all when
      ``None``); every species is computed anyway, for :meth:`layer_dos`.
    * ``shift``: origin shift as a fraction of the period.
    """
    if not sigma_z > 0:
        raise ValueError('The spatial width must be positive, not %r' % (sigma_z,))
    if sigma_e is None:
        sigma_e = data.default_energy_sigma
    if channel not in data.channels:
        raise ValueError('No %r channel in this projected DOS (available: %s).'
                         % (channel, ', '.join(data.channels)))
    unknown = sorted(set(species or ()) - set(data.species_labels))
    if unknown:
        # A misspelt species would give a map of nothing, which looks like a gap.
        raise ValueError('No species %s here (available: %s).'
                         % (', '.join(unknown), ', '.join(data.species_labels)))
    if spin == 'sum':
        spins = data.spins
    elif spin in data.spins:
        spins = [spin]
    else:
        raise ValueError('No spin channel %r here (available: %s).'
                         % (spin, ', '.join(map(str, data.spins))))

    hkl, _, period, _ = plane_geometry(data.lattice, direction)
    atom_positions, period = plane_coordinates(data.fractional, data.lattice, hkl, shift)

    if n_positions is None:
        n_positions = int(np.ceil(period / min(sigma_z / 4.0, 0.1)))
    n_positions = int(min(max(n_positions, 16), _MAX_POSITIONS))
    positions = (np.arange(n_positions) + 0.5) * period / n_positions

    # Periodic Gaussian of every atom on the position grid.
    images = int(np.ceil(_CUTOFF * sigma_z / period))
    kernel = np.zeros((n_positions, data.n_atoms))
    for image in range(-images, images + 1):
        offset = (positions[:, None] - atom_positions[None, :] - image * period) / sigma_z
        kernel += np.exp(-0.5 * offset * offset)
    # Each atom's column integrates to one over the period on the grid
    # itself.  Analytically it does to 1e-9 while the grid resolves sigma_z,
    # but a long period reaches _MAX_POSITIONS with points several sigma_z
    # apart, where the sampled Gaussian sums to anything from 0.3 to 2.
    # A width far below the grid spacing leaves an atom with no weight at all:
    # it is then all at the nearest position.
    empty = kernel.sum(axis=0) == 0
    if empty.any():
        nearest = np.rint(atom_positions[empty] / period * n_positions - 0.5).astype(int) % n_positions
        kernel[nearest, np.nonzero(empty)[0]] = 1.0
    kernel /= kernel.sum(axis=0) * (period / n_positions)

    energy = data.energy
    window = _energy_slice(energy, energy_window, sigma_e)
    energy = energy[window]
    labels = np.asarray(data.species, dtype=object)

    def species_maps(name):
        """Broadened maps of one orbital channel, by species."""
        curves = sum(data.curves[s][name][:, window] for s in spins)
        return {label: gaussian_broaden(energy, kernel[:, labels == label].dot(
                    curves[labels == label]), sigma_e)
                for label in data.species_labels}

    maps = species_maps(channel)
    # An l shell is shown with the total it is part of.
    all_orbital_maps = species_maps('total') if channel != 'total' else None

    # Crop to the requested window and keep the grid to a drawable size.
    def crop(values_by_label, keep):
        return {label: values[:, keep] for label, values in values_by_label.items()}

    def resample(values_by_label, target):
        # Averages over the cells of the coarser grid, from the running
        # integral, so that no state is lost: interpolating would read an
        # unbroadened histogram (sigma_e = 0) only where the points fall.
        step = energy[1] - energy[0]
        width = target[1] - target[0]
        fine_edges = np.append(energy - 0.5 * step, energy[-1] + 0.5 * step)
        edges = np.clip(np.append(target - 0.5 * width, target[-1] + 0.5 * width),
                        fine_edges[0], fine_edges[-1])
        result = {}
        for label, values in values_by_label.items():
            running = np.concatenate((np.zeros((values.shape[0], 1)),
                                      np.cumsum(values, axis=1) * step), axis=1)
            result[label] = np.array([np.diff(np.interp(edges, fine_edges, row))
                                      for row in running]) / width
        return result

    if energy_window is not None:
        keep = (energy >= energy_window[0]) & (energy <= energy_window[1])
        energy = energy[keep]
        maps = crop(maps, keep)
        if all_orbital_maps is not None:
            all_orbital_maps = crop(all_orbital_maps, keep)
    if energy.size > _MAX_ENERGIES:
        target = np.linspace(energy[0], energy[-1], _MAX_ENERGIES)
        maps = resample(maps, target)
        if all_orbital_maps is not None:
            all_orbital_maps = resample(all_orbital_maps, target)
        energy = target

    selected = data.species_labels if species is None else \
        [label for label in data.species_labels if label in set(species)]
    return LDOSProfile(positions, energy, maps, period, hkl,
                       axis_label(data.lattice, hkl), selected=selected,
                       spin=spin, channel=channel, sigma_z=sigma_z,
                       sigma_e=sigma_e, shift=shift, all_orbital_maps=all_orbital_maps)
