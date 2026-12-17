"""Parsers for CONQUEST band structures and Mulliken band projections.

A CONQUEST run started with ``IO.outputWF T`` (or ``IO.write_proj_DOS T``)
writes the Kohn-Sham expansion coefficients ``c_nk`` to ``Process*WF.dat`` and
the overlap-scaled coefficients ``S(k) c_nk`` to ``ProcessSij*WF.dat``.  The
Mulliken weight of basis function ``mu`` in band ``n`` at k-point ``k`` is
therefore an element-wise product,

    w_nk(mu) = Re[ conj(c_nk(mu)) * (S(k) c_nk)(mu) ],

which sums to one over all basis functions because the generalised eigenvectors
are S-normalised.  Note that an individual weight can be slightly negative, as
Mulliken populations always can: the overlap term moves charge between
neighbouring atoms and the split need not stay positive on each of them.

This module reads those files, maps every basis index onto (atom, species, l,
zeta, m) using the ``.ion`` files, and stores the result in a projection cube
that the band-structure viewer reduces on demand.

Two caveats matter when reading a fat-band plot, and both say the same thing:
aggregate before you interpret.

*Degenerate bands.*  Within a degenerate multiplet the eigenvectors are only
defined up to a unitary rotation, so how weight is shared between the individual
states -- and hence between symmetry-equivalent atoms, or between px, py and pz
-- is whatever the eigensolver happened to return.  Two builds of CONQUEST
linked against different LAPACK versions reproduce the s, p and d projections of
bulk silicon to 1e-14 while their individual px and per-atom weights differ by
up to 0.45.

*Multiple-zeta bases.*  The radial functions of one shell are strongly
non-orthogonal, so a Mulliken analysis splits weight between them with large
cancelling terms: a real MoS2 state puts +115 percent on the first 4d zeta and
-39 percent on the second, for a shell total of +77 percent.  Only the sum means
anything, so nothing here reports a zeta separately; see
:attr:`SpeciesOrbital.shell_label`.

Individual weights can still be slightly negative after aggregation, because the
overlap term of a Mulliken population genuinely moves charge between neighbours.
Coarser groupings suffer much less: in the MoS2 example 16 percent of the raw
basis-function weights are negative, against 2 percent of the angular-momentum
shares, which never fall below -1.5 percent.
"""

import glob
import io
import itertools
import os
import re

import numpy as np

from ..units import HARTREE_TO_EV
from ._text import fortran_float
from .eigenvalues import parse_eigenvalues
from .input import (clean_species_label, parse_conquest_input, read_flag, strip_comment,
                    uses_kpoint_path)
from .ion import parse_ion_file
from .structure import (
    cell_and_positions, find_structure_file, parse_structure_file, read_species_mapping,
)

# Real spherical harmonics in CONQUEST use sin(m phi) for m < 0 and cos(m phi)
# for m >= 0 (see re_sph_hrmnc in src/ol_ang_coeff_subs.f90), with phi measured
# from the x-axis.  That fixes the following m -> Cartesian labelling.
ORBITAL_M_LABELS = {
    0: ['s'],
    1: ['py', 'pz', 'px'],
    2: ['dxy', 'dyz', 'dz2', 'dxz', 'dx2-y2'],
    3: ['fy(3x2-y2)', 'fxyz', 'fyz2', 'fz3', 'fxz2', 'fz(x2-y2)', 'fx(x2-3y2)'],
}

ANGULAR_MOMENTUM_SYMBOLS = {0: 's', 1: 'p', 2: 'd', 3: 'f', 4: 'g'}

# Fallback labels for the high-symmetry points of a simple-cubic Brillouin
# zone, used when the lattice cannot be classified.  Anything richer comes from
# the Bravais lattice of the actual cell; see :func:`special_points_for_cell`.
SPECIAL_KPOINT_LABELS = {
    (0.0, 0.0, 0.0): '$\\Gamma$',
    (0.5, 0.0, 0.0): 'X',
    (0.0, 0.5, 0.0): 'X',
    (0.0, 0.0, 0.5): 'X',
    (0.5, 0.5, 0.0): 'M',
    (0.5, 0.0, 0.5): 'M',
    (0.0, 0.5, 0.5): 'M',
    (0.5, 0.5, 0.5): 'R',
}

# A projection cube larger than this is refused rather than silently exhausting
# memory; the user is told to narrow IO.min_wf_E / IO.max_wf_E instead.
MAX_CUBE_BYTES = 2 * 1024 ** 3

# A density of states is a sum of Gaussians, so its grid follows their width:
# this many points per sigma draw one smoothly, and a state further than
# DOS_CUTOFF sigma from a point adds nothing there (1.5e-8 of its height).
DOS_POINTS_PER_SIGMA = 4
DOS_CUTOFF = 6.0
# Largest grid chosen from sigma; 100 eV at a broadening of 0.01 eV.
DOS_MAX_POINTS = 40001

_COMPLEX_PATTERN = re.compile(
    r'^\(\s*([-+0-9.]+(?:[EeDd][-+]?\d+)?)\s*,\s*([-+0-9.]+(?:[EeDd][-+]?\d+)?)\s*\)$'
)


# Where the k-points of a band path written by the ASE calculator come from.
NOTED_PATH_SOURCE = 'band path noted in Conquest_input'

class SpeciesOrbital:
    """One basis function of a species, in CONQUEST's global PAO order."""

    __slots__ = ('index', 'l', 'zeta', 'm', 'n', 'is_polarisation')

    def __init__(self, index, l, zeta, m, n=None, is_polarisation=False):
        self.index = index
        self.l = l
        self.zeta = zeta
        self.m = m
        self.n = n
        self.is_polarisation = is_polarisation

    @property
    def angular_momentum(self):
        return ANGULAR_MOMENTUM_SYMBOLS.get(self.l, 'l=%d' % self.l)

    @property
    def label(self):
        """Short orbital name such as ``px`` or ``dz2``."""
        names = ORBITAL_M_LABELS.get(self.l)
        if names is None:
            return '%s(m=%+d)' % (self.angular_momentum, self.m)
        return names[self.m + self.l]

    @property
    def shell_label(self):
        """Orbital name qualified by principal quantum number, but not zeta.

        Zeta is deliberately left out: the radial functions of one shell are
        strongly non-orthogonal, so Mulliken splits weight between them with
        large cancelling terms that mean nothing individually.  Only their sum
        is a property of the state.
        """
        prefix = '' if self.n is None else str(self.n)
        return '%s%s' % (prefix, self.label)

    @property
    def full_label(self):
        """Orbital name qualified by principal quantum number and zeta."""
        suffix = '' if self.zeta == 1 else ' (ζ%d)' % self.zeta
        return '%s%s' % (self.shell_label, suffix)

    def __repr__(self):
        return '<SpeciesOrbital %s l=%d zeta=%d m=%+d>' % (self.label, self.l, self.zeta, self.m)


def build_species_orbitals(ion_data):
    """Order the PAOs of one ``.ion`` file the way CONQUEST indexes them.

    CONQUEST stores PAOs as ``l`` (ascending), then zeta, then ``m`` from
    ``-l`` to ``+l``.  The zeta index is assigned by order of appearance within
    an angular momentum, *not* from the ``z`` column of the file
    (``src/pseudo_tm_info.f90``), so shells that share an ``l`` are numbered in
    the order the file lists them.
    """
    shells_by_l = {}
    for pao in getattr(ion_data, 'paos', []):
        shells_by_l.setdefault(pao['l'], []).append(pao)

    orbitals = []
    for l in sorted(shells_by_l):
        for zeta, shell in enumerate(shells_by_l[l], start=1):
            for m in range(-l, l + 1):
                orbitals.append(SpeciesOrbital(
                    index=len(orbitals),
                    l=l,
                    zeta=zeta,
                    m=m,
                    n=shell.get('n'),
                    is_polarisation=bool(shell.get('is_pol')),
                ))
    return orbitals


class BasisMap:
    """Mapping from a global basis index to atom, species and orbital.

    ``orbitals_by_species`` holds the per-species PAO list; ``species_of_atom``
    gives the species label of each atom in coordinate-file order.  Because
    species may carry different numbers of PAOs, the projection cube pads its
    orbital axis to ``n_orbitals`` and ``valid_mask`` marks the real entries.
    """

    def __init__(self, species_of_atom, orbitals_by_species):
        self.species_of_atom = list(species_of_atom)
        self.orbitals_by_species = dict(orbitals_by_species)
        self.n_atoms = len(self.species_of_atom)
        counts = [len(self.orbitals_by_species.get(s, [])) for s in self.species_of_atom]
        self.n_orbitals = max(counts) if counts else 0
        self.orbital_counts = counts

        self.valid_mask = np.zeros((self.n_atoms, self.n_orbitals), dtype=bool)
        for atom, count in enumerate(counts):
            self.valid_mask[atom, :count] = True

    @property
    def species(self):
        """Species labels in first-appearance order."""
        seen = []
        for label in self.species_of_atom:
            if label not in seen:
                seen.append(label)
        return seen

    def orbitals_for_atom(self, atom_index):
        return self.orbitals_by_species.get(self.species_of_atom[atom_index], [])

    def orbital(self, atom_index, orbital_index):
        orbitals = self.orbitals_for_atom(atom_index)
        if 0 <= orbital_index < len(orbitals):
            return orbitals[orbital_index]
        return None

    def angular_momenta(self):
        """Angular-momentum symbols present anywhere in the basis."""
        levels = set()
        for orbitals in self.orbitals_by_species.values():
            for orbital in orbitals:
                levels.add(orbital.l)
        return [ANGULAR_MOMENTUM_SYMBOLS.get(l, 'l=%d' % l) for l in sorted(levels)]

    def orbital_labels_for_species(self, species):
        """Distinct orbital names of a species, in basis order."""
        labels = []
        for orbital in self.orbitals_by_species.get(species, []):
            if orbital.label not in labels:
                labels.append(orbital.label)
        return labels

    #: Aggregations :meth:`group_keys` understands.
    GROUPINGS = ('species', 'angular_momentum', 'species_angular_momentum',
                 'atom', 'atom_orbital')

    def group_keys(self, grouping):
        """Label every basis function with the group it belongs to.

        Returns an object array of shape ``(n_atoms, n_orbitals)`` holding the
        group name of each basis function, or ``None`` for the padding slots of
        a species with fewer orbitals than the largest one.

        No grouping ever separates the zetas of a shell; see
        :attr:`SpeciesOrbital.shell_label`.
        """
        if grouping not in self.GROUPINGS:
            raise ValueError('Unknown grouping %r; choose from %s'
                             % (grouping, ', '.join(self.GROUPINGS)))

        keys = np.empty((self.n_atoms, self.n_orbitals), dtype=object)
        for atom, species in enumerate(self.species_of_atom):
            for index, orbital in enumerate(self.orbitals_by_species.get(species, [])):
                if grouping == 'species':
                    key = species
                elif grouping == 'angular_momentum':
                    key = orbital.angular_momentum
                elif grouping == 'species_angular_momentum':
                    key = '%s %s' % (species, orbital.angular_momentum)
                elif grouping == 'atom':
                    key = '%s%d' % (species, atom + 1)
                else:
                    key = '%s%d %s' % (species, atom + 1, orbital.shell_label)
                keys[atom, index] = key
        return keys

    def atom_mask(self, atom_index):
        mask = np.zeros((self.n_atoms, self.n_orbitals), dtype=bool)
        mask[atom_index, :self.orbital_counts[atom_index]] = True
        return mask

    def species_mask(self, species):
        mask = np.zeros((self.n_atoms, self.n_orbitals), dtype=bool)
        for atom, label in enumerate(self.species_of_atom):
            if label == species:
                mask[atom, :self.orbital_counts[atom]] = True
        return mask

    def orbital_mask(self, name, atom_index=None, species=None):
        """Mask selecting an orbital by name.

        ``name`` may be an angular-momentum symbol (``s``, ``p``, ``d``, ``f``)
        or a specific orbital (``px``, ``dz2``, ...).  Restrict it further with
        ``atom_index`` or ``species``.
        """
        mask = np.zeros((self.n_atoms, self.n_orbitals), dtype=bool)
        by_angular_momentum = name in ANGULAR_MOMENTUM_SYMBOLS.values()
        for atom, label in enumerate(self.species_of_atom):
            if atom_index is not None and atom != atom_index:
                continue
            if species is not None and label != species:
                continue
            for orbital in self.orbitals_by_species.get(label, []):
                matches = (orbital.angular_momentum == name) if by_angular_momentum \
                    else (orbital.label == name)
                if matches:
                    mask[atom, orbital.index] = True
        return mask


def build_basis_map(directory, species_labels=None, atom_species=None, ion_files=None,
                    read_ion_files=True):
    """Build a :class:`BasisMap` for the calculation in ``directory``.

    ``species_labels`` maps the CONQUEST species index (as a string) onto its
    label, and ``atom_species`` maps a 1-based atom index onto a species index;
    both default to the values parsed from ``Conquest_input`` and the
    coordinate file.  Without ``read_ion_files`` the map has the atoms only.
    """
    if species_labels is None or atom_species is None:
        parsed_labels, parsed_atoms = read_species_mapping(directory)
        species_labels = parsed_labels if species_labels is None else species_labels
        atom_species = parsed_atoms if atom_species is None else atom_species

    input_data = parse_conquest_input(os.path.join(directory, 'Conquest_input'))

    orbitals_by_species = {}
    for species_index, label in species_labels.items():
        path = None
        if ion_files and label in ion_files:
            path = ion_files[label]
        else:
            # The file CONQUEST read, and no other.
            candidate = os.path.join(directory, input_data.get(
                'ChemicalSpecies.%s.ion_file' % label) or '%s.ion' % label)
            if os.path.exists(candidate):
                path = candidate
        if path is None or not read_ion_files:
            continue
        orbitals_by_species[label] = build_species_orbitals(parse_ion_file(path))

    n_atoms = max(atom_species) if atom_species else 0
    species_of_atom = []
    for atom in range(1, n_atoms + 1):
        species_index = atom_species.get(atom)
        species_of_atom.append(species_labels.get(species_index, str(species_index)))

    return BasisMap(species_of_atom, orbitals_by_species)


def parse_wavefunction_file(filepath):
    """Read one ASCII ``Process*WF.dat`` file written by a single MPI rank.

    The record layout (``write_wavefn_coeffs`` in ``src/DiagModule.f90``) is,
    per k-point, the number of primary atoms on the rank followed by a block
    per band: the band index and eigenvalue, then for each primary atom its
    global index and one coefficient per support function.  The three record
    kinds are distinguishable without knowing the energy window in advance: a
    coefficient is ``(re,im)``, a band header has two fields, and a bare
    integer is either the atom count or an atom index.

    Returns a list with one entry per k-point, each a dict mapping the CONQUEST
    band index to ``(eigenvalue, {atom_index: coefficients})``.

    Nearly every line of such a file is a coefficient, so these are converted
    together by :func:`_parse_wavefunction_records`.  A file it does not
    recognise is read line by line instead, which is slower, gives the same
    result for a valid file and reports what is wrong with an invalid one.  A
    binary file (``IO.MatrixFile.BinaryFormat T``, CONQUEST's default) raises
    ``ValueError``.
    """
    with open(filepath, 'rb') as handle:
        data = handle.read()
    if b'\0' in data[:4096]:
        raise ValueError('%s is binary. Set IO.MatrixFile.BinaryFormat F and rerun CONQUEST '
                         'to have it as text.' % os.path.basename(filepath))
    try:
        return _parse_wavefunction_records(data)
    except ValueError:
        return _parse_wavefunction_lines(filepath)


_WF_EXPONENTS = bytes.maketrans(b'Dd', b'Ee')
_WF_ROWS = bytes.maketrans(b'()Dd', b'  Ee')


def _parse_wavefunction_records(data):
    """The records of a wavefunction file held in ``data``, converted in bulk.

    Raises ``ValueError`` for anything other than the layout CONQUEST writes,
    with every coefficient alone on its line as ``(re,im)``.
    """
    if not data.strip():
        return []
    raw = np.frombuffer(data, dtype=np.uint8)
    line_end = np.flatnonzero(raw == ord('\n'))
    if not data.endswith(b'\n'):
        line_end = np.append(line_end, len(data))
    line_start = np.empty_like(line_end)
    line_start[0] = 0
    line_start[1:] = line_end[:-1] + 1

    # A coefficient line is one that ends with ")".  Should a compiler pad its
    # lines, it is one that holds a "(", which takes longer to find.
    last = line_end - 1
    last -= (last > line_start) & (raw[last] == ord('\r'))
    is_coefficient = (last >= line_start) & (raw[last] == ord(')'))
    n_coefficients = data.count(b'(')
    if np.count_nonzero(is_coefficient) != n_coefficients:
        opening_line = np.searchsorted(line_end, np.flatnonzero(raw == ord('(')))
        if np.any(np.diff(opening_line) == 0):
            raise ValueError('two coefficients on one line')
        is_coefficient = np.zeros(line_end.size, dtype=bool)
        is_coefficient[opening_line] = True

    # The other lines are few: atom counts, band headers and atom indices.
    # Their fields are kept, with the number of coefficients read before them,
    # and the text between them, which is all coefficients, is gathered.
    other = np.flatnonzero(~is_coefficient)
    coefficients_before = np.cumsum(is_coefficient)[other]
    records = []
    first = []
    pieces = []
    position = 0
    for start, end, count in zip(line_start[other].tolist(), line_end[other].tolist(),
                                 coefficients_before.tolist()):
        if start > position:
            pieces.append(data[position:start])
        position = end + 1
        fields = data[start:end].split()
        if fields:
            records.append(fields)
            first.append(count)
    if position < len(data):
        pieces.append(data[position:])
    if n_coefficients and (not records or first[0] != 0):
        raise ValueError('coefficients before the first atom count')
    last = first[1:] + [n_coefficients]

    # Without their parentheses, "(re,im)" lines are the rows of a two-column
    # table.  Anything else on such a line stays in one of its two fields,
    # which then is not a number.
    real, imaginary = _convert_coefficients(
        b''.join(pieces).translate(_WF_ROWS), n_coefficients)
    coefficients = real + 1j * imaginary

    kpoints = []
    index = 0
    n_records = len(records)
    while index < n_records:
        if len(records[index]) != 1 or last[index] != first[index]:
            raise ValueError('expected an atom count')
        n_primary = int(records[index][0])
        index += 1

        bands = {}
        while index < n_records and len(records[index]) == 2:
            if last[index] != first[index]:
                raise ValueError('coefficients straight after a band header')
            band_index = int(records[index][0])
            eigenvalue = float(records[index][1].translate(_WF_EXPONENTS))
            index += 1

            atoms = {}
            for _ in range(n_primary):
                if index >= n_records or len(records[index]) != 1:
                    raise ValueError('expected an atom index')
                atoms[int(records[index][0])] = coefficients[first[index]:last[index]]
                index += 1
            bands[band_index] = (eigenvalue, atoms)
        kpoints.append(bands)

    return kpoints


def _convert_coefficients(text, n_rows):
    """The two columns of ``n_rows`` rows of ``re , im`` text, as float arrays.

    Apache Arrow's CSV reader converts them about twenty times faster than
    NumPy and rounds correctly as well, so the numbers are the same bit for
    bit with or without pyarrow installed.  Raises ``ValueError`` for any row
    that is not two finite numbers.
    """
    if not n_rows:
        if text.strip():
            raise ValueError('unexpected text')
        return np.zeros(0), np.zeros(0)

    try:
        import pyarrow
        from pyarrow import csv
    except ImportError:
        values = np.loadtxt(io.BytesIO(text), delimiter=',', comments=None,
                            dtype=float, ndmin=2)
        if values.shape[1] != 2:
            raise ValueError('a coefficient does not have two parts')
        columns = values[:, 0], values[:, 1]
    else:
        try:
            table = csv.read_csv(
                pyarrow.BufferReader(text),
                read_options=csv.ReadOptions(column_names=['re', 'im']),
                parse_options=csv.ParseOptions(delimiter=',', quote_char=False),
                convert_options=csv.ConvertOptions(
                    column_types={'re': pyarrow.float64(), 'im': pyarrow.float64()},
                    null_values=[], strings_can_be_null=False))
        except pyarrow.ArrowException as error:
            raise ValueError(str(error))
        columns = table['re'].to_numpy(), table['im'].to_numpy()

    real, imaginary = columns
    if real.size != n_rows or imaginary.size != n_rows:
        raise ValueError('unexpected text among the coefficients')
    if not (np.all(np.isfinite(real)) and np.all(np.isfinite(imaginary))):
        raise ValueError('a coefficient is not a finite number')
    return real, imaginary


def _parse_wavefunction_lines(filepath):
    """Read a wavefunction file line by line: the reference for the layout."""
    with open(filepath, 'r') as handle:
        lines = [line.strip() for line in handle if line.strip()]

    kpoints = []
    index = 0
    n_lines = len(lines)
    while index < n_lines:
        try:
            n_primary = int(lines[index])
        except ValueError:
            raise ValueError('%s: expected an atom count on line %d, found %r'
                             % (filepath, index + 1, lines[index]))
        index += 1

        bands = {}
        while index < n_lines:
            parts = lines[index].split()
            if _COMPLEX_PATTERN.match(lines[index]) or len(parts) != 2:
                break
            band_index = int(parts[0])
            eigenvalue = fortran_float(parts[1])
            index += 1

            atoms = {}
            for _ in range(n_primary):
                if index >= n_lines:
                    raise ValueError('%s ends inside band %d' % (filepath, band_index))
                atom_index = int(lines[index])
                index += 1
                coefficients = []
                while index < n_lines:
                    match = _COMPLEX_PATTERN.match(lines[index])
                    if match is None:
                        break
                    coefficients.append(complex(fortran_float(match.group(1)),
                                                fortran_float(match.group(2))))
                    index += 1
                atoms[atom_index] = np.array(coefficients, dtype=complex)
            bands[band_index] = (eigenvalue, atoms)
        kpoints.append(bands)

    return kpoints


def find_wavefunction_files(directory, stub='Process', spin=None):
    """List the per-rank wavefunction files of one stub, in rank order.

    ``stub`` is ``Process`` for the coefficients and ``ProcessSij`` for the
    overlap-scaled coefficients.  Spin-polarised runs append the spin channel
    to the file name.
    """
    suffix = 'WF.dat' if spin is None else 'WF%d.dat' % spin
    # The rank number is a seven-digit field, so the "Process" stub cannot
    # accidentally pick up the "ProcessSij" files.
    pattern = os.path.join(directory, stub + '[0-9]' * 7 + suffix)
    return sorted(glob.glob(pattern))


def read_wavefunction_coefficients(directory, stub='Process', spin=None):
    """Aggregate the per-rank wavefunction files into whole-cell arrays.

    Each MPI rank writes only its primary atoms, so the atom dictionaries of
    the ranks are merged k-point by k-point.
    """
    paths = find_wavefunction_files(directory, stub=stub, spin=spin)
    if not paths:
        return None

    merged = None
    for path in paths:
        per_rank = parse_wavefunction_file(path)
        if merged is None:
            merged = [{band: (value[0], dict(value[1])) for band, value in kpoint.items()}
                      for kpoint in per_rank]
            continue
        if len(per_rank) != len(merged):
            raise ValueError('%s holds %d k-points but the first rank file holds %d'
                             % (path, len(per_rank), len(merged)))
        for kpoint_index, kpoint in enumerate(per_rank):
            for band, (eigenvalue, atoms) in kpoint.items():
                if band not in merged[kpoint_index]:
                    merged[kpoint_index][band] = (eigenvalue, dict(atoms))
                    continue
                _check_same_state(merged[kpoint_index][band][0], eigenvalue,
                                  band, kpoint_index, os.path.basename(path))
                merged[kpoint_index][band][1].update(atoms)
    return merged


def _check_same_state(expected, eigenvalue, band, kpoint_index, source):
    """Raise unless two files give one state the same energy (Hartree).

    CONQUEST writes ten decimals in ``eigenvalues.dat`` and more in the
    wavefunction files.
    """
    if abs(expected - eigenvalue) > 1e-6:
        raise ValueError(
            'Band %d of k-point %d is at %.6f Ha in %s and at %.6f Ha elsewhere: the files '
            'come from different runs.' % (band, kpoint_index + 1, eigenvalue, source, expected))


def compute_projection_cube(coefficients, scaled_coefficients, basis_map):
    """Build the Mulliken projection cube for one spin channel.

    ``coefficients`` and ``scaled_coefficients`` come from
    :func:`read_wavefunction_coefficients` for the ``Process`` and
    ``ProcessSij`` stubs.  The returned cube has shape
    ``(n_kpoints, n_projected_bands, n_atoms, n_orbitals)`` and is indexed by
    the returned band list rather than by all bands of the calculation, because
    CONQUEST only writes coefficients inside ``IO.min_wf_E``/``IO.max_wf_E``.
    Entries for a band absent at a given k-point are ``NaN``.

    Raises ``ValueError`` when a state lacks an atom or a coefficient: the
    weights of the others would look like a projection and not add up.
    """
    n_kpoints = len(coefficients)
    band_indices = sorted({band for kpoint in coefficients for band in kpoint})
    if not band_indices:
        return np.zeros((n_kpoints, 0, basis_map.n_atoms, basis_map.n_orbitals)), []

    n_bytes = n_kpoints * len(band_indices) * basis_map.n_atoms * basis_map.n_orbitals * 8
    if n_bytes > MAX_CUBE_BYTES:
        raise MemoryError(
            'The projection cube would need %.1f GB. Narrow the CONQUEST '
            'wavefunction window (IO.min_wf_E / IO.max_wf_E) and rerun.'
            % (n_bytes / 1024.0 ** 3))

    band_position = {band: position for position, band in enumerate(band_indices)}
    cube = np.full((n_kpoints, len(band_indices), basis_map.n_atoms, basis_map.n_orbitals),
                   np.nan)

    every_atom = set(range(1, basis_map.n_atoms + 1))
    n_orbitals = dict(enumerate(basis_map.orbital_counts, start=1))
    for kpoint_index, kpoint in enumerate(coefficients):
        scaled_kpoint = scaled_coefficients[kpoint_index]
        for band, (_, atoms) in kpoint.items():
            scaled_atoms = scaled_kpoint[band][1] if band in scaled_kpoint else {}
            if not set(atoms) == set(scaled_atoms) == every_atom:
                raise ValueError(
                    'Band %d of k-point %d does not have all %d atoms in the Process and '
                    'ProcessSij files: a rank file is missing, or they come from '
                    'different runs.' % (band, kpoint_index + 1, basis_map.n_atoms))
            position = band_position[band]
            for atom, values in atoms.items():
                scaled = scaled_atoms[atom]
                count = n_orbitals[atom]
                if not len(values) == len(scaled) == count:
                    raise ValueError(
                        'Atom %d (%s) has %d and %d coefficients in the Process and '
                        'ProcessSij files, and its ion file %d orbitals.'
                        % (atom, basis_map.species_of_atom[atom - 1], len(values),
                           len(scaled), count))
                cube[kpoint_index, position, atom - 1, :] = 0.0
                cube[kpoint_index, position, atom - 1, :count] = np.real(
                    np.conj(values) * scaled)

    return cube, band_indices


def reciprocal_vectors(lattice_ang):
    """Reciprocal lattice rows ``b_i`` with ``b_i . a_j = 2 pi delta_ij``.

    ``lattice_ang`` holds the direct lattice vectors as *rows* in Angstrom.
    A fractional reciprocal coordinate ``q`` maps to the Cartesian
    ``k = q . B`` with ``B = 2 pi L^-T``.  For an orthorhombic cell this is
    CONQUEST's own ``k_i = 2 pi q_i / a_i``.
    """
    lattice = np.asarray(lattice_ang, dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        return None
    return 2.0 * np.pi * np.linalg.inv(lattice).T


def _cartesian_from_fractional(kpoints_fractional, lattice_ang):
    """Map fractional reciprocal coordinates to Cartesian inverse Angstrom."""
    reciprocal = reciprocal_vectors(lattice_ang)
    if reciprocal is None:
        return None
    return np.asarray(kpoints_fractional, dtype=float).dot(reciprocal)


def _fractional_from_cartesian(kpoints_cartesian, lattice_ang):
    """Invert :func:`_cartesian_from_fractional` for a general cell."""
    lattice = np.asarray(lattice_ang, dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        return None
    return np.asarray(kpoints_cartesian, dtype=float).dot(lattice.T) / (2.0 * np.pi)


def read_lattice_vectors(directory):
    """Direct lattice vectors as rows in Angstrom, or ``None``.

    Returned in full rather than as edge lengths, so that k-points map
    correctly in a cell that is not orthogonal.
    """
    path = find_structure_file(directory, final=True)
    return None if path is None else cell_and_positions(_parse_structure(directory, path))[0]


def _parse_structure(directory, path):
    """``path`` read with the settings of the run in ``directory``."""
    return parse_structure_file(
        path, parse_conquest_input(os.path.join(directory, 'Conquest_input')), directory)


def read_structure(directory):
    """Lattice (Angstrom, rows), fractional positions and atomic numbers.

    Returns ``(None, None, None)`` without a coordinate file or a cell, and
    ``(lattice, None, None)`` when the atoms or their elements are not known.
    Used for symmetry analysis, which needs the atomic basis and not just the
    cell.
    """
    from ase.data import atomic_numbers

    path = find_structure_file(directory, final=True)
    if path is None:
        return None, None, None
    data = _parse_structure(directory, path)
    lattice, positions = cell_and_positions(data)
    if positions is None:
        return lattice, None, None

    species_labels, _ = read_species_mapping(directory)
    numbers = [atomic_numbers.get(clean_species_label(species_labels.get(str(atom['species_index']), '')))
               for atom in data['atoms']]
    if None in numbers:
        return lattice, None, None
    return lattice, positions, numbers


def special_points_for_cell(lattice_ang, positions=None, numbers=None, symprec=1e-5):
    """High-symmetry point labels in this cell's own fractional basis.

    Returns ``(points, source)``.  When SeeK-path is installed *and* the atomic
    basis is supplied, the labels come from the crystal's actual space group
    using the HPKOT convention.  Otherwise they come from ASE, which classifies
    the Bravais
    lattice from the cell metric alone and therefore knows the Brillouin zone
    but not the space group.  ``(None, None)`` means neither could classify the
    cell, and the caller falls back to :data:`SPECIAL_KPOINT_LABELS`.
    """
    lattice = np.asarray(lattice_ang, dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        return None, None

    if positions is not None and numbers is not None:
        try:
            import warnings

            import seekpath

            with warnings.catch_warnings():
                # SeeK-path warns about near-degenerate triclinic angles, which
                # is not actionable here.
                warnings.simplefilter('ignore')
                # get_path_orig_cell returns the points in the input cell's own
                # reciprocal basis, so no change of setting is needed.
                result = seekpath.get_path_orig_cell(
                    (lattice.tolist(), np.asarray(positions).tolist(), list(numbers)),
                    recipe='hpkot', with_time_reversal=True, symprec=symprec)

            # A triclinic answer means SeeK-path found no symmetry to exploit,
            # usually because the structure carries a small distortion or is
            # unrelaxed.  The lattice's own Brillouin zone still has the
            # conventional labels users expect, so prefer those instead of
            # falling back to aP's Z/U/R.
            #
            # SeeK-path also labels the points of the *primitive* Brillouin
            # zone.  For a supercell -- the conventional cubic cell of an fcc
            # crystal, say -- the calculation samples the smaller zone of the
            # supercell instead, and the primitive labels would name the wrong
            # points entirely.  Detect that and use the lattice's own zone.
            if result['spacegroup_number'] > 2 and not _is_supercell(
                    lattice, positions, numbers, symprec):
                points = {_tidy_point_label(name): np.asarray(coordinates, dtype=float)
                          for name, coordinates in result['point_coords'].items()}
                source = 'SeeK-path (%s, space group %d)' % (
                    result['spacegroup_international'], result['spacegroup_number'])
                return points, source
        except Exception:
            # SeeK-path is optional, and it refuses cells it cannot standardise.
            pass

    try:
        from ase.cell import Cell
        points = Cell(lattice).bandpath(npoints=0).special_points
        lattice_name = str(Cell(lattice).get_bravais_lattice())
    except Exception:
        # ASE raises a variety of errors for cells it cannot classify; none of
        # them should stop a band structure from being plotted.
        return None, None

    return ({_tidy_point_label(name): np.asarray(coordinates, dtype=float)
             for name, coordinates in points.items()},
            'ASE Bravais lattice (%s)' % lattice_name)


def _is_supercell(lattice, positions, numbers, symprec, tolerance=1e-3):
    """Whether the cell is a multiple of the crystal's primitive cell.

    A supercell folds the band structure into a smaller Brillouin zone, so the
    primitive cell's high-symmetry labels no longer describe the path being
    sampled.
    """
    try:
        import spglib

        primitive = spglib.find_primitive(
            (np.asarray(lattice, dtype=float),
             np.asarray(positions, dtype=float),
             list(numbers)), symprec=symprec)
    except Exception:
        return False

    if primitive is None:
        return False

    volume = abs(np.linalg.det(np.asarray(lattice, dtype=float)))
    primitive_volume = abs(np.linalg.det(np.asarray(primitive[0], dtype=float)))
    if primitive_volume < 1e-12:
        return False
    return (volume / primitive_volume) > 1.0 + tolerance


def _tidy_point_label(name):
    """Render a SeeK-path/ASE point name for a plot axis."""
    if name in ('G', 'GAMMA'):
        return '$\\Gamma$'
    # SeeK-path distinguishes symmetry-inequivalent copies as X_2, X_3, ...
    if '_' in name:
        stem, _, index = name.partition('_')
        return '%s$_%s$' % (stem, index)
    return name


def lattice_point_group(lattice_ang):
    """Integer matrices that leave the lattice metric invariant.

    These are the operations of the holohedry, expressed in the lattice basis:
    every ``R`` with integer entries and ``R^T G R = G`` for the metric tensor
    ``G``.  For a reduced cell they all have entries in ``{-1, 0, 1}``, so the
    search space is small.  A direct-space operation ``x -> R x`` acts on
    fractional *reciprocal* coordinates as ``q -> R^-T q``; because the set is a
    group closed under inversion, using the transposes covers the same orbit.

    This is the symmetry of the lattice alone.  When the atomic basis lowers the
    symmetry, :func:`symmetry_operations` prefers the crystal's own group.
    """
    lattice = np.asarray(lattice_ang, dtype=float)
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-12:
        return []

    metric = lattice.dot(lattice.T)
    scale = float(np.abs(metric).max())
    tolerance = 1e-4 * scale

    values = (-1, 0, 1)
    operations = []
    for entries in itertools.product(values, repeat=9):
        candidate = np.array(entries, dtype=float).reshape(3, 3)
        if abs(abs(np.linalg.det(candidate)) - 1.0) > 1e-8:
            continue
        if np.allclose(candidate.T.dot(metric).dot(candidate), metric, atol=tolerance):
            operations.append(candidate.T)
    return operations


def symmetry_operations(lattice_ang, positions=None, numbers=None, symprec=1e-5):
    """Operations that map a k-point onto an equivalent one.

    With spglib and an atomic basis these are the crystal's own rotations;
    otherwise they are the operations of the lattice holohedry, which can be a
    larger group than the crystal actually has.  Either set is augmented with
    inversion, because time reversal makes ``E(-k) = E(k)`` in a non-magnetic
    calculation, so ``-q`` always carries the same label as ``q``.
    """
    if positions is not None and numbers is not None:
        try:
            import spglib

            dataset = spglib.get_symmetry_dataset(
                (np.asarray(lattice_ang, dtype=float),
                 np.asarray(positions, dtype=float),
                 list(numbers)), symprec=symprec)
            rotations = dataset['rotations'] if isinstance(dataset, dict) \
                else dataset.rotations
            # Only identity and inversion means spglib found no usable
            # symmetry; the lattice holohedry is the better guide for labels.
            if len(rotations) > 2:
                operations = [np.asarray(rotation, dtype=float).T
                              for rotation in rotations]
                return _with_inversion(operations)
        except Exception:
            pass

    return _with_inversion(lattice_point_group(lattice_ang))


def _with_inversion(operations):
    """Add -R for every R, deduplicating; time reversal makes -q equivalent."""
    combined = []
    for operation in list(operations) + [-np.asarray(o) for o in operations]:
        if not any(np.array_equal(operation, existing) for existing in combined):
            combined.append(operation)
    return combined


def kpoint_lines_block(lattice_ang, path=None, points_per_line=21):
    """Build a ``%block Diag.KpointLines`` for a band path through a cell.

    ``path`` is an ASE-style label string such as ``'GMKG'``, with ``','``
    marking a jump to an unconnected point; omitting it uses ASE's recommended
    path for the cell's Bravais lattice.  Returns a dict with the ``block``
    text, the ``Diag.NumKptLines`` and ``Diag.NumKpts`` values that go with it,
    and ``n_kpoints``, the number of points CONQUEST will actually produce
    after it removes the corners shared by consecutive lines.

    The lattice is only used to look up the special points, so the block is
    correct for a cell of any shape.
    """
    from ase.cell import Cell
    from ase.dft.kpoints import parse_path_string

    cell = Cell(np.asarray(lattice_ang, dtype=float))
    try:
        band_path = cell.bandpath(path=path, npoints=0)
    except KeyError as error:
        # ASE reports an unknown label as a bare KeyError from deep inside.
        raise ValueError('Unknown high-symmetry point %s for this cell; it has %s'
                         % (error, ', '.join(sorted(
                             cell.bandpath(npoints=0).special_points))))
    special = band_path.special_points

    segments = []
    # A label can have a digit ('X1'), so the path is not split by character.
    for labels in parse_path_string(band_path.path):
        segments.extend(zip(labels[:-1], labels[1:]))
    if not segments:
        raise ValueError('The band path %r has no segments' % band_path.path)

    lines = []
    for start, end in segments:
        for label in (start, end):
            if label not in special:
                raise ValueError('Unknown high-symmetry point %r for this cell' % label)
        lines.append('%.12f %.12f %.12f' % tuple(special[start]))
        lines.append('%.12f %.12f %.12f' % tuple(special[end]))

    shared = sum(1 for index in range(len(segments) - 1)
                 if segments[index][1] == segments[index + 1][0])

    return {
        'block': '%block Diag.KpointLines\n' + '\n'.join(lines) + '\n%endblock',
        'n_lines': len(segments),
        'points_per_line': points_per_line,
        'n_kpoints': len(segments) * points_per_line - shared,
        'path': band_path.path,
        'special_points': special,
    }


def parse_kpoint_lines(input_path, special_points=None, operations=None):
    """Reconstruct the k-point path requested by ``%block Diag.KpointLines``.

    CONQUEST drops the first point of a line when it repeats the last point of
    the previous line, so the emitted path is contiguous across a joined
    corner.  The returned ``segments`` are inclusive index ranges that share
    that corner point, so a plot drawn segment by segment stays connected;
    ``breaks`` lists indices where the path really does jump, and those steps
    must not add to the path length.
    """
    if not os.path.exists(input_path):
        return None

    data = parse_conquest_input(input_path)
    if (not read_flag(data, 'Diag.KspaceLines', False)
            or read_flag(data, 'Diag.MPMesh', False)):  # CONQUEST takes the mesh
        return None

    block = data.get('%block Diag.KpointLines')
    if not block:
        return None

    try:
        n_lines = int(data.get('Diag.NumKptLines', '1'))
        n_per_line = int(data.get('Diag.NumKpts', '2'))
    except ValueError:
        return None
    if n_lines < 1 or n_per_line < 2:
        return None

    endpoints = []
    for line in block.split('\n'):
        # A commented line inside the block would otherwise fail to parse as
        # three floats and discard the whole path.
        parts = strip_comment(line).split()
        if len(parts) >= 3:
            try:
                endpoints.append([fortran_float(value) for value in parts[:3]])
            except ValueError:
                return None
    if len(endpoints) < 2 * n_lines:
        return None
    endpoints = np.array(endpoints[:2 * n_lines])

    path = []
    starts = []
    joined = []
    for line in range(n_lines):
        start = endpoints[2 * line]
        end = endpoints[2 * line + 1]
        step = (end - start) / float(n_per_line - 1)

        shares_corner = (line < n_lines - 1
                         and np.all(np.abs(end - endpoints[2 * (line + 1)]) < 1e-8))
        count = n_per_line - 1 if shares_corner else n_per_line

        starts.append(len(path))
        joined.append(shares_corner)
        for step_index in range(count):
            path.append(start + step * step_index)

    segments = []
    breaks = []
    ticks = []
    for line in range(n_lines):
        start_index = starts[line]
        if joined[line]:
            end_index = starts[line + 1]
        else:
            end_index = start_index + n_per_line - 1
            if line < n_lines - 1:
                # The next line starts somewhere else entirely.
                breaks.append(starts[line + 1])
        segments.append((start_index, end_index))
        ticks.append((start_index,
                      label_kpoint(endpoints[2 * line], special_points, operations)))
        ticks.append((end_index,
                      label_kpoint(endpoints[2 * line + 1], special_points, operations)))

    return {
        'kpoints_fractional': np.array(path),
        'segments': segments,
        'breaks': breaks,
        'tick_indices': ticks,
        'points_per_line': n_per_line,
    }


def label_kpoint(fractional, special_points=None, operations=None, tolerance=1e-3):
    """Name a high-symmetry point, or fall back to its fractional coordinates.

    ``special_points`` maps a label to fractional coordinates, as returned by
    :func:`special_points_for_cell`; without it the simple-cubic table is used.
    A point matches a label when a reciprocal lattice translation, optionally
    combined with one of ``operations`` from :func:`lattice_point_group`, brings
    the two together.  That is what identifies the ``(1/2, 0, 0)`` and
    ``(0, 1/2, 0)`` settings of cubic X, or the two K corners of a hexagonal
    zone, which are the same point of the Brillouin zone under a different
    choice of axes.
    """
    if special_points is None:
        candidates = [(label, np.asarray(coordinates, dtype=float))
                      for coordinates, label in SPECIAL_KPOINT_LABELS.items()]
    else:
        candidates = [(label, np.asarray(coordinates, dtype=float))
                      for label, coordinates in special_points.items()]

    point = np.asarray(fractional, dtype=float)

    # Try the point as written first.  A path generated from this same table --
    # which is what kpoint_lines_block does -- then keeps the names its author
    # chose, rather than being renamed to a symmetry-equivalent partner such as
    # fcc U becoming K.
    for label, coordinates in candidates:
        difference = point - coordinates
        if np.allclose(difference, np.round(difference), atol=tolerance):
            return label

    images = [-point]
    if operations:
        images = [operation.dot(point) for operation in operations]

    for label, coordinates in candidates:
        for image in images:
            difference = image - coordinates
            if np.allclose(difference, np.round(difference), atol=tolerance):
                return label
    return '(%.2f,%.2f,%.2f)' % tuple(point)


def _detect_segments(kpoints_cartesian, tolerance=1e-6):
    """Split a k-path into straight lines by looking for changes of direction."""
    n_points = len(kpoints_cartesian)
    if n_points < 3:
        return [(0, n_points - 1)]

    steps = np.diff(kpoints_cartesian, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    directions = np.zeros_like(steps)
    nonzero = lengths > tolerance
    directions[nonzero] = steps[nonzero] / lengths[nonzero, None]

    segments = []
    start = 0
    for step_index in range(1, len(steps)):
        if not np.allclose(directions[step_index], directions[step_index - 1], atol=1e-5):
            segments.append((start, step_index))
            start = step_index
    segments.append((start, n_points - 1))
    return segments


def build_kpath(kpoints_cartesian, breaks=()):
    """Cumulative path length in inverse Angstrom, flattened at path breaks.

    A jump between the end of one line and the start of an unrelated next line
    contributes no distance, so the two points coincide on the axis and their
    labels merge in the usual ``X|M`` fashion.
    """
    distances = np.zeros(len(kpoints_cartesian))
    break_set = set(breaks)
    for index in range(1, len(kpoints_cartesian)):
        if index in break_set:
            step = 0.0
        else:
            step = float(np.linalg.norm(kpoints_cartesian[index] - kpoints_cartesian[index - 1]))
        distances[index] = distances[index - 1] + step
    return distances


def dos_energy_grid(low, high, sigma, n_points=None, max_points=DOS_MAX_POINTS):
    """Energy grid that resolves states Gaussian broadened by ``sigma``.

    It runs from ``low`` to ``high`` with a margin of ``DOS_CUTOFF`` sigma at
    each end, so that the curve has decayed where the grid stops, and has
    ``DOS_POINTS_PER_SIGMA`` points per ``sigma``.  Should that take more than
    ``max_points`` of them, the grid has ``max_points`` and the margin of a
    broadening equal to its own spacing, the narrowest it can still sample.
    ``n_points`` sets the number of points instead.
    """
    low, high = sorted((float(low), float(high)))
    if n_points is None:
        span = high - low + 2.0 * DOS_CUTOFF * sigma
        n_points = int(np.ceil(span * DOS_POINTS_PER_SIGMA / sigma)) + 1
        if n_points > max_points:
            n_points = max_points
            sigma = max(sigma, (high - low) / max(n_points - 1 - 2.0 * DOS_CUTOFF, 1.0))
    margin = DOS_CUTOFF * sigma
    return np.linspace(low - margin, high + margin, max(int(n_points), 2))


def _broaden(grid, states, amplitudes, sigma, max_elements=2000000):
    """Sum of Gaussians of width ``sigma`` centred on ``states``, on ``grid``.

    Each has the area of its entry in ``amplitudes``.  On an evenly spaced
    grid a Gaussian is only evaluated within ``DOS_CUTOFF`` sigma of its
    centre, which makes the cost independent of the length of the grid; on any
    other grid it is evaluated everywhere.
    """
    curve = np.zeros(grid.shape)
    if not grid.size or not states.size:
        return curve
    prefactor = 1.0 / (sigma * np.sqrt(2.0 * np.pi))

    spacing = (grid[-1] - grid[0]) / max(grid.size - 1, 1)
    reach = int(np.ceil(DOS_CUTOFF * sigma / spacing)) if spacing > 0 else grid.size
    even = grid.ndim == 1 and 2 * reach + 1 < grid.size and \
        np.allclose(np.diff(grid), spacing, rtol=1e-6, atol=0.0)

    if not even:
        flat = grid.ravel()
        step = max(1, max_elements // flat.size)
        for start in range(0, states.size, step):
            offset = (flat[None, :] - states[start:start + step, None]) / sigma
            curve += (amplitudes[start:start + step]
                      @ np.exp(-0.5 * offset * offset)).reshape(grid.shape)
        return curve * prefactor

    near = np.abs(states - 0.5 * (grid[0] + grid[-1])) \
        <= 0.5 * (grid[-1] - grid[0]) + DOS_CUTOFF * sigma
    states, amplitudes = states[near], amplitudes[near]
    neighbours = np.arange(-reach, reach + 1)
    step = max(1, max_elements // neighbours.size)
    for start in range(0, states.size, step):
        centres = states[start:start + step, None]
        index = np.rint((centres - grid[0]) / spacing).astype(np.int64) + neighbours
        offset = (grid[0] + index * spacing - centres) / sigma
        values = amplitudes[start:start + step, None] * np.exp(-0.5 * offset * offset)
        inside = (index >= 0) & (index < grid.size)
        curve += np.bincount(index[inside], weights=values[inside],
                             minlength=grid.size)
    return curve * prefactor


class BandStructure:
    """Band energies, the k-path and the optional Mulliken projection cube.

    ``energies`` has shape ``(n_spins, n_kpoints, n_bands)`` in eV, referenced
    to absolute energies; subtract :attr:`fermi_level` for the usual plot.  The
    projection cube :attr:`weights` has shape
    ``(n_spins, n_kpoints, n_projected_bands, n_atoms, n_orbitals)`` and covers
    the bands listed in :attr:`projected_bands`, which are the bands CONQUEST
    wrote coefficients for.
    """

    def __init__(self, energies, fermi_level, kpoints_cartesian, kpath, basis_map,
                 band_indices=None, kpoints_fractional=None, segments=None, ticks=None,
                 breaks=None, weights=None, projected_bands=None, directory=None,
                 sources=None, kpoint_weights=None, kpath_kind='lines',
                 occupations=None, projection_error=None):
        self.energies = energies
        self.fermi_level = np.asarray(fermi_level, dtype=float)
        self.kpoints_cartesian = kpoints_cartesian
        self.kpoints_fractional = kpoints_fractional
        self.kpath = kpath
        self.basis_map = basis_map
        self.segments = segments or [(0, len(kpath) - 1)]
        self.ticks = ticks or []
        self.breaks = list(breaks or [])
        #: 'lines' when the k-points trace a band-structure path, so the x axis
        #: is a cumulative distance in inverse Angstrom; 'mesh' when they are a
        #: Brillouin-zone sample with no path, so the x axis is a bare index.
        self.kpath_kind = kpath_kind
        self.weights = weights
        self.projected_bands = list(projected_bands or [])
        #: Why the wavefunction files that are there gave no projections.
        self.projection_error = projection_error
        self.band_indices = list(band_indices or range(1, energies.shape[2] + 1))
        self.directory = directory
        self.sources = sources or {}
        self.occupations = (None if occupations is None
                            else np.asarray(occupations, dtype=float))

        # Brillouin-zone weights, needed to integrate a density of states.  A
        # k-point path has equal weights that do not sample the zone, which is
        # why is_brillouin_zone_sample() exists.
        if kpoint_weights is None:
            self.kpoint_weights = np.full(energies.shape[1],
                                          1.0 / max(energies.shape[1], 1))
        else:
            weights_array = np.asarray(kpoint_weights, dtype=float)
            total = weights_array.sum()
            self.kpoint_weights = weights_array / total if total > 0 else weights_array

        self._projected_positions = {band: position
                                     for position, band in enumerate(self.projected_bands)}

        # A state that fell outside CONQUEST's wavefunction window has no
        # coefficients at all; keep it distinguishable from a state whose
        # selected projection genuinely carries no weight.
        if self.weights is None:
            self.weight_valid = None
        else:
            self.weight_valid = ~np.all(np.isnan(self.weights), axis=(3, 4))

    @property
    def n_spins(self):
        return self.energies.shape[0]

    @property
    def spin_degeneracy(self):
        """States per band in each spin channel: 2 without spin polarisation.

        A non-spin-polarised run holds one channel for both spins, so a DOS
        counts each of its bands twice, as PostProcessCQ's ``spin_fac`` does.
        """
        return 2.0 if self.n_spins == 1 else 1.0

    @property
    def n_kpoints(self):
        return self.energies.shape[1]

    @property
    def n_bands(self):
        return self.energies.shape[2]

    @property
    def has_projections(self):
        return self.weights is not None and self.weights.size > 0

    @property
    def has_occupations(self):
        """Whether CONQUEST 1.6 per-state occupancies were available."""
        return self.occupations is not None and np.isfinite(self.occupations).any()

    def cube(self, spin=0):
        """The 4-D projection cube of one spin channel.

        Shape ``(n_kpoints, n_projected_bands, n_atoms, n_orbitals)``.
        """
        if not self.has_projections:
            return None
        return self.weights[spin]

    def energies_relative(self, spin=0):
        """Band energies in eV, shifted so that the Fermi level sits at zero."""
        return self.energies[spin] - self.fermi_level[min(spin, len(self.fermi_level) - 1)]

    def projected_energies(self, spin=0, relative=True):
        """Energies of just the bands the projection cube covers."""
        source = self.energies_relative(spin) if relative else self.energies[spin]
        positions = [self.band_indices.index(band) for band in self.projected_bands
                     if band in self.band_indices]
        if not positions:
            return np.zeros((self.n_kpoints, 0))
        return source[:, positions]

    def get_weights(self, mode='total', target=None, atom_id=None, orbital=None, spin=0):
        """Reduce the projection cube to a per-(k, band) weight map.

        Modes:

        * ``total`` - sum over the whole basis (about 1.0 per band);
        * ``species`` - ``target`` is a species label such as ``'O'``;
        * ``atom`` - ``target`` (or ``atom_id``) is a 0-based atom index;
        * ``orbital`` - ``target`` is ``'s'``, ``'p'``, ``'d'``, ``'f'`` or a
          named orbital such as ``'pz'``;
        * ``atom_orbital`` - ``atom_id`` plus ``orbital``;
        * ``species_orbital`` - ``target`` species plus ``orbital``.

        The result has shape ``(n_kpoints, n_projected_bands)``.
        """
        cube = self.cube(spin)
        if cube is None:
            return None

        basis = self.basis_map
        if mode == 'total':
            mask = basis.valid_mask
        elif mode == 'species':
            mask = basis.species_mask(target)
        elif mode == 'atom':
            index = atom_id if atom_id is not None else target
            mask = basis.atom_mask(int(index))
        elif mode == 'orbital':
            mask = basis.orbital_mask(orbital or target)
        elif mode == 'atom_orbital':
            index = atom_id if atom_id is not None else target
            mask = basis.orbital_mask(orbital, atom_index=int(index))
        elif mode == 'species_orbital':
            mask = basis.orbital_mask(orbital, species=target)
        else:
            raise ValueError('Unknown projection mode %r' % mode)

        selected = np.where(mask[None, None, :, :], cube, 0.0)
        summed = np.nansum(selected, axis=(2, 3))
        return np.where(self.weight_valid[spin], summed, np.nan)

    @property
    def is_kpoint_path(self):
        """Whether the x axis is a distance through reciprocal space.

        ``False`` for a Monkhorst-Pack or otherwise unstructured k-point set,
        where consecutive points are not neighbours in the zone and the only
        honest x axis is the k-point index.
        """
        return self.kpath_kind == 'lines'

    @property
    def kpath_label(self):
        """Axis label matching whatever the x coordinate actually is."""
        return 'k-path ($\\AA^{-1}$)' if self.is_kpoint_path else 'k-point index'

    def is_brillouin_zone_sample(self, tolerance=1e-6):
        """Whether these k-points average over the zone, as a DOS needs.

        A ``Diag.KspaceLines`` path does not: it samples lines, and a density of
        states histogrammed from one is a histogram of the path.  A
        Monkhorst-Pack mesh does.
        """
        source = self.sources.get('kpath', '')
        if self.kpath_kind == 'lines' and (source.startswith('%block')
                                          or source == NOTED_PATH_SOURCE):
            return False
        if self.kpath_kind == 'mesh' or self.n_kpoints < 3:
            return True
        # Fall back on the weights: CONQUEST gives every point of a path the
        # same weight, so unequal weights indicate a symmetry-reduced mesh.
        return not bool(np.ptp(self.kpoint_weights) < tolerance)

    def density_of_states(self, energies=None, sigma=0.05, n_points=None,
                          spin=0, grouping=None, relative=True, minimum=5e-4,
                          window=None, max_points=DOS_MAX_POINTS):
        """Density of states, optionally decomposed the way the plot projects.

        Returns ``(grid, curves)``: an energy grid in eV and a dict of curves in
        states/eV, keyed by group name plus a ``'Total'`` entry.  ``grouping``
        of ``None`` gives only the total.

        The states are Gaussian broadened by ``sigma`` and weighted by the
        k-point weights, so the total integrates to the number of bands of the
        channel times :attr:`spin_degeneracy`: a non-spin-polarised run counts
        both spins, as PostProcessCQ's ``DOS.dat`` and ``Atom*DOS*.dat`` do,
        and each channel of a spin-polarised run counts its own.

        Unless ``energies`` gives the grid, it is chosen from ``sigma`` by
        :func:`dos_energy_grid`: over ``window``, a ``(low, high)`` pair on the
        energy axis of the result, or over every eigenvalue when there is
        none, at a quarter of ``sigma`` and with at most ``max_points`` points.
        Where that cap leaves the grid coarser than ``sigma``, the states are
        broadened by the grid spacing instead: a Gaussian narrower than the
        spacing would fall between the points and the curve would lose states.
        ``n_points`` forces the number of points and leaves ``sigma`` alone.

        The projected curves are the Mulliken weights of this cube, so they
        only cover the bands CONQUEST wrote coefficients for; the total covers
        every band.  Check :meth:`is_brillouin_zone_sample` first: on a band
        path this is a histogram of the path, not a density of states.
        """
        if not sigma > 0:
            raise ValueError('The DOS broadening must be positive, not %r' % (sigma,))

        all_energies = self.energies_relative(spin) if relative else self.energies[spin]

        if energies is None:
            if window is None:
                window = (np.min(all_energies), np.max(all_energies))
            grid = dos_energy_grid(window[0], window[1], sigma,
                                   n_points=n_points, max_points=max_points)
            if n_points is None and grid.size > 1:
                sigma = max(sigma, float(grid[1] - grid[0]))
        else:
            grid = np.asarray(energies, dtype=float)

        weights = self.spin_degeneracy * np.asarray(self.kpoint_weights, dtype=float)[:, None]

        def accumulate(values, band_energies):
            """Broaden weighted states onto the grid."""
            amplitudes = np.broadcast_to(
                weights if values is None else weights * values, band_energies.shape)
            keep = (weights > 0) & np.isfinite(amplitudes) & (amplitudes != 0.0)
            return _broaden(grid, band_energies[keep], amplitudes[keep], sigma)

        curves = {'Total': accumulate(None, all_energies)}

        if grouping and self.has_projections:
            projected = self.projected_energies(spin, relative=relative)
            keys = self.basis_map.group_keys(grouping)
            cube = self.cube(spin)
            unique = []
            for key in keys.ravel():
                if key is not None and key not in unique:
                    unique.append(key)
            for key in unique:
                mask = (keys == key)
                values = np.nansum(np.where(mask[None, None, :, :], cube, 0.0),
                                   axis=(2, 3))
                curve = accumulate(values, projected)
                if np.max(np.abs(curve)) > minimum * np.max(curves['Total']):
                    curves[key] = curve

        return grid, curves

    def top_contributions(self, kpoint, band_position, spin=0, count=3,
                          grouping='atom_orbital', minimum=5e-4):
        """Largest contributions to one state, aggregated as asked.

        ``grouping`` is one of :attr:`BasisMap.GROUPINGS`; it should match the
        projection the plot is showing, so that the numbers in a tooltip are the
        ones being drawn.  Zetas are always summed together.

        Returns ``(label, fraction)`` pairs sorted by magnitude, the fraction
        being relative to the state's total Mulliken weight.  ``count`` of
        ``None`` returns every group that carries more than ``minimum`` of the
        weight; groups below it are dropped rather than listed as zeroes.

        A fraction can be negative: the overlap term of a Mulliken population
        moves charge between neighbours and need not leave every share
        positive.  Coarse groupings (species, angular momentum) are much less
        prone to it than fine ones.
        """
        cube = self.cube(spin)
        if cube is None:
            return []

        plane = cube[kpoint, band_position]
        if np.all(np.isnan(plane)):
            return []

        total = np.nansum(plane)
        if abs(total) < 1e-12:
            return []

        keys = self.basis_map.group_keys(grouping)
        values = np.nan_to_num(plane)

        totals = {}
        for atom in range(self.basis_map.n_atoms):
            for index in range(self.basis_map.n_orbitals):
                key = keys[atom, index]
                if key is None:
                    continue
                totals[key] = totals.get(key, 0.0) + float(values[atom, index])

        fractions = [(label, value / total) for label, value in totals.items()
                     if abs(value / total) > minimum]
        fractions.sort(key=lambda item: -abs(item[1]))
        return fractions if count is None else fractions[:count]


def uses_monkhorst_pack(input_path):
    """Whether the run sampled a Monkhorst-Pack mesh rather than a k-point path.

    Authoritative, because it reads the flag CONQUEST itself acts on.  A mesh
    has no path through the zone, so its eigenvalues cannot be plotted against a
    cumulative k-distance -- consecutive mesh points are not neighbours in
    reciprocal space.  Such a run is still worth plotting against the k-point
    index, and its density of states is the meaningful output.
    """
    if not os.path.exists(input_path):
        return False
    return read_flag(parse_conquest_input(input_path), 'Diag.MPMesh', False)


def _kpoint_lines_match(path_info, eigen, lattice_ang, tolerance=1e-3):
    """Whether ``%block Diag.KpointLines`` really describes this calculation.

    The block is only trusted when it produces the same number of k-points as
    ``eigenvalues.dat`` and, if the lattice is known, the same Cartesian
    coordinates.  That stops a `Conquest_input` edited after the run from
    silently mislabelling the path.
    """
    if path_info is None:
        return False

    fractional = path_info['kpoints_fractional']
    if len(fractional) != eigen['n_kpoints']:
        return False
    if lattice_ang is None:
        # No lattice to check against; the point count is the best evidence.
        return True

    expected = _cartesian_from_fractional(fractional, lattice_ang)
    if expected is None:
        return True
    # eigenvalues.dat stores k to five decimals in inverse Bohr, so compare
    # with a tolerance scaled to the size of the reciprocal cell.
    scale = max(1.0, float(np.abs(expected).max()))
    return bool(np.allclose(expected, eigen['kpoints_cartesian'],
                            atol=tolerance * scale))


def load_band_structure(directory):
    """Load everything the band-structure viewer needs from a directory.

    ``eigenvalues.dat`` supplies the k-points and all band energies; the
    ``Process*WF.dat`` and ``ProcessSij*WF.dat`` files, when present, supply the
    Mulliken projections.  Missing wavefunction files simply leave
    :attr:`BandStructure.weights` unset, so plain band structures still load;
    files that cannot be used do too, and :attr:`BandStructure.projection_error`
    says why.
    """
    eigen = parse_eigenvalues(os.path.join(directory, 'eigenvalues.dat'))
    if eigen is None:
        raise FileNotFoundError(
            'No readable eigenvalues.dat in %s. A band structure needs a CONQUEST '
            'diagonalisation run, ideally with Diag.KspaceLines T.' % directory)

    sources = {'energies': 'eigenvalues.dat'}
    kpoints_cartesian = eigen['kpoints_cartesian']

    lattice, positions, numbers = read_structure(directory)
    special_points = operations = None
    if lattice is not None:
        special_points, symmetry_source = special_points_for_cell(lattice, positions, numbers)
        operations = symmetry_operations(lattice, positions, numbers)
        if symmetry_source:
            sources['symmetry'] = symmetry_source

    path_info = parse_kpoint_lines(os.path.join(directory, 'Conquest_input'),
                                   special_points=special_points,
                                   operations=operations)
    kpoints_fractional = None
    tick_indices = []
    breaks = []

    if lattice is not None:
        kpoints_fractional = _fractional_from_cartesian(kpoints_cartesian, lattice)

    if _kpoint_lines_match(path_info, eigen, lattice):
        kpath_kind = 'lines'
        kpoints_fractional = path_info['kpoints_fractional']
        segments = path_info['segments']
        breaks = path_info['breaks']
        tick_indices = path_info['tick_indices']
        sources['kpath'] = '%block Diag.KpointLines'
    elif uses_monkhorst_pack(os.path.join(directory, 'Conquest_input')):
        # A mesh has no path.  Index the points instead of accumulating a
        # distance through the zone, and offer no high-symmetry labels, because
        # a mesh point that happens to land on one is not a path through it.
        kpath_kind = 'mesh'
        segments = [(0, eigen['n_kpoints'] - 1)]
        sources['kpath'] = 'Monkhorst-Pack mesh (k-point index)'
    else:
        # Explicit k-points: they may still trace lines, so look.  The ASE
        # calculator notes in the input when they are a band path.
        segments = _detect_segments(kpoints_cartesian)
        noted = uses_kpoint_path(directory)
        straight = len(segments) <= max(1, eigen['n_kpoints'] // 4)
        kpath_kind = 'lines' if straight or noted else 'mesh'
        if kpath_kind == 'lines':
            if kpoints_fractional is not None:
                for start, end in segments:
                    tick_indices.append(
                        (start, label_kpoint(kpoints_fractional[start],
                                             special_points, operations)))
                    tick_indices.append(
                        (end, label_kpoint(kpoints_fractional[end],
                                           special_points, operations)))
            sources['kpath'] = (NOTED_PATH_SOURCE if noted else
                                'eigenvalues.dat (straight lines detected)')
        else:
            segments = [(0, eigen['n_kpoints'] - 1)]
            sources['kpath'] = 'unstructured k-points (k-point index)'

    if kpath_kind == 'mesh':
        kpath = np.arange(eigen['n_kpoints'], dtype=float)
        ticks = []
    else:
        kpath = build_kpath(kpoints_cartesian, breaks)
        ticks = _merge_ticks([(float(kpath[index]), label)
                              for index, label in tick_indices])

    weights = None
    projected_bands = []
    projection_error = None
    try:
        basis_map = build_basis_map(directory)
    except ValueError as error:
        # An ion file that is cut short: the bands do not need it.
        projection_error = str(error)
        basis_map = build_basis_map(directory, read_ion_files=False)
    if basis_map.n_atoms and projection_error is None:
        try:
            weights, projected_bands = _load_projections(directory, basis_map, eigen)
        except (ValueError, MemoryError) as error:
            # The bands do not need the projections.
            projection_error = str(error)
        if weights is not None:
            sources['projections'] = 'Process*WF.dat + ProcessSij*WF.dat'

    return BandStructure(
        energies=eigen['eigenvalues'] * HARTREE_TO_EV,
        fermi_level=eigen['fermi_level'] * HARTREE_TO_EV,
        kpoints_cartesian=kpoints_cartesian,
        kpoints_fractional=kpoints_fractional,
        kpath=kpath,
        basis_map=basis_map,
        band_indices=list(range(1, eigen['n_bands'] + 1)),
        segments=segments,
        ticks=ticks,
        breaks=breaks,
        kpath_kind=kpath_kind,
        weights=weights,
        projected_bands=projected_bands,
        directory=directory,
        sources=sources,
        kpoint_weights=eigen['kpoint_weights'],
        occupations=eigen['occupations'],
        projection_error=projection_error,
    )


def _merge_ticks(ticks, tolerance=1e-8):
    """Combine ticks that land on the same x position into ``A|B`` labels."""
    merged = []
    for position, label in ticks:
        if merged and abs(merged[-1][0] - position) < tolerance:
            previous = merged[-1][1]
            if previous != label:
                merged[-1] = (position, '%s|%s' % (previous, label))
        else:
            merged.append((position, label))
    return merged


def _load_projections(directory, basis_map, eigen):
    """Read the wavefunction files for every spin channel, if they exist."""
    n_spins = eigen['n_spins']
    cubes = []
    band_sets = []

    for spin in range(1, n_spins + 1):
        spin_tag = None if n_spins == 1 else spin
        coefficients = read_wavefunction_coefficients(directory, 'Process', spin_tag)
        scaled = read_wavefunction_coefficients(directory, 'ProcessSij', spin_tag)
        if coefficients is None and scaled is None and not cubes:
            return None, []
        if coefficients is None or scaled is None:
            raise ValueError(
                'There are no %s*WF%s.dat files: the projections need both the Process and the '
                'ProcessSij files, of every spin (IO.outputWF T and IO.write_proj_DOS T).'
                % ('Process' if coefficients is None else 'ProcessSij', spin_tag or ''))
        for stub, records in (('Process', coefficients), ('ProcessSij', scaled)):
            if len(records) != eigen['n_kpoints']:
                raise ValueError(
                    'The wavefunction files hold %d k-points but eigenvalues.dat holds %d; '
                    'they come from different runs.' % (len(records), eigen['n_kpoints']))
            for kpoint_index, kpoint in enumerate(records):
                for band, (eigenvalue, _) in kpoint.items():
                    if band > eigen['n_bands']:
                        raise ValueError('The %s files have a band %d, and eigenvalues.dat %d '
                                         'bands.' % (stub, band, eigen['n_bands']))
                    _check_same_state(eigen['eigenvalues'][spin - 1, kpoint_index, band - 1],
                                      eigenvalue, band, kpoint_index, stub + ' files')
        missing = sorted(set(basis_map.species_of_atom) - set(basis_map.orbitals_by_species))
        if missing:
            raise ValueError('The ion file of %s is not in the directory: the orbitals of '
                             'its coefficients are unknown.' % ', '.join(missing))
        cube, bands = compute_projection_cube(coefficients, scaled, basis_map)
        cubes.append(cube)
        band_sets.append(bands)

    if not cubes:
        return None, []

    # Spin channels can select slightly different bands; pad to their union.
    union = sorted({band for bands in band_sets for band in bands})
    position = {band: index for index, band in enumerate(union)}
    stacked = np.full((n_spins, eigen['n_kpoints'], len(union),
                       basis_map.n_atoms, basis_map.n_orbitals), np.nan)
    for spin, (cube, bands) in enumerate(zip(cubes, band_sets)):
        for source_index, band in enumerate(bands):
            stacked[spin, :, position[band]] = cube[:, source_index]

    return stacked, union
