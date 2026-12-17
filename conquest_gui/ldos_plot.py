"""Drawing of an LDOS profile on a plain matplotlib Figure.

Shared by the LDOS tab of the PDOS viewer and by ``conquest-ldos --save``,
which is why nothing here imports Qt: the command line draws on a bare
``Figure`` and works on a machine without a display.

The figure has the structure seen edge-on to the planes on top, the map
below it on the same position axis, and on the right the DOS of the chosen
slice of the cell, by species, on the same energy axis.  The top right
corner holds a small 3-D view of the cell with the planes of the profile.
"""

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.collections import LineCollection

from conquest_tools.io.input import clean_species_label
from conquest_tools.ldos import plane_geometry

#: Colour maps offered for the map, all light at zero so that a gap reads as
#: empty.  First the single-hue ones, then perceptually uniform multi-hue
#: ones, then rainbows with a white zero: these show more levels at once but
#: their bright bands are not proportional to the LDOS.
COLORMAPS = (
    'Blues', 'Purples', 'Greens', 'Reds', 'Oranges', 'Greys',
    'YlGnBu', 'YlOrRd', 'PuBuGn', 'BuPu',
    'magma_r', 'inferno_r', 'plasma_r', 'viridis_r', 'cividis_r',
    'rainbow_white', 'turbo_white', 'jet_white',
)
DEFAULT_COLORMAP = 'Blues'

#: Rainbows whose lowest entry is replaced by white, so that zero LDOS is
#: blank.
WHITE_ZERO_COLORMAPS = {
    'rainbow_white': 'gist_ncar_r',
    'turbo_white': 'turbo',
    'jet_white': 'jet',
}

# The structure panel shows at least this much (Angstrom) across the profile.
MIN_STRUCTURE_SPAN = 6.0

# Below this fraction of the colour-scale maximum a logarithmic map is clipped.
LOG_FLOOR = 1e-3

TOTAL_COLOR = '#222222'
WINDOW_COLOR = '#d62728'
EDGE_COLOR = '#e6550d'


def get_colormap(name):
    """A matplotlib colour map by name, including the white-zero rainbows.

    Any name matplotlib knows is accepted; ``ValueError`` otherwise.
    """
    import matplotlib
    if name in WHITE_ZERO_COLORMAPS:
        base = matplotlib.colormaps[WHITE_ZERO_COLORMAPS[name]]
        colours = base(np.linspace(0.0, 1.0, 256))
        colours[0] = (1.0, 1.0, 1.0, 1.0)
        return mcolors.ListedColormap(colours, name=name)
    try:
        return matplotlib.colormaps[name]
    except KeyError:
        raise ValueError('Unknown colour map %r; try one of %s'
                         % (name, ', '.join(COLORMAPS))) from None


def species_color(label):
    """The Jmol colour of a species' element, as in most structure viewers."""
    from ase.data import atomic_numbers
    from ase.data.colors import jmol_colors
    return tuple(jmol_colors[atomic_numbers.get(clean_species_label(label), 0)])


def line_color(label):
    """The species colour, darkened where it would vanish on white (H, ...)."""
    rgb = np.asarray(species_color(label), dtype=float)
    luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    if luminance > 0.6:
        rgb = rgb * (0.6 / luminance)
    return tuple(np.clip(rgb, 0.0, 1.0))


_EPSILON = 1e-6


def _edge_on_atoms(data, profile, span, margin=1.5):
    """Atoms of the crystal in a box seen edge-on to the planes.

    The box is one period along the normal (where the profile is folded),
    ``[-margin, span + margin)`` along the shortest in-plane lattice vector
    ``v``, and one in-plane cell thick in depth, so that projected along the
    depth every atom appears once per ``|v|`` across.  Every atom drawn is a
    real lattice image, whatever the planes, so the picture is a true
    projection of the crystal.

    Returns ``(along, across, depth, atom_index, depth_thickness)``.
    """
    from conquest_tools.ldos import in_plane_lattice_vectors

    _, normal, period, in_plane = plane_geometry(data.lattice, profile.hkl)
    depth_axis = np.cross(normal, in_plane)
    _, w, _, _ = in_plane_lattice_vectors(data.lattice, profile.hkl)
    thickness = abs(float(np.dot(w, depth_axis)))
    origin_shift = profile.shift * period

    # Fractional bounds of the box, to enumerate the lattice translations.
    corners = np.array([t * normal + a * in_plane + z * depth_axis
                        for t in (-origin_shift, period - origin_shift)
                        for a in (-margin, span + margin)
                        for z in (0.0, thickness)])
    fractional = corners.dot(np.linalg.inv(data.lattice))
    low = np.floor(fractional.min(axis=0)) - 1
    high = np.ceil(fractional.max(axis=0)) + 1
    steps = [np.arange(int(a), int(b) + 1) for a, b in zip(low, high)]
    translations = np.array(np.meshgrid(*steps, indexing='ij')).reshape(3, -1).T

    base = np.mod(data.fractional, 1.0)
    along, across, depth, index = [], [], [], []
    for translation in translations:
        cartesian = (base + translation).dot(data.lattice)
        t = cartesian.dot(normal) + origin_shift
        a = cartesian.dot(in_plane)
        z = cartesian.dot(depth_axis)
        # Half-open intervals shifted by a hair, so that an atom lying on a
        # boundary (common: atoms on lattice planes) is kept exactly once.
        keep = ((t >= -_EPSILON) & (t < period - _EPSILON)
                & (a >= -margin - _EPSILON) & (a < span + margin - _EPSILON)
                & (z >= -_EPSILON) & (z < thickness - _EPSILON))
        if np.any(keep):
            along.append(t[keep])
            across.append(a[keep])
            depth.append(z[keep])
            index.append(np.nonzero(keep)[0])
    if not along:
        empty = np.zeros(0)
        return empty, empty, empty, np.zeros(0, dtype=int), thickness
    return (np.concatenate(along), np.concatenate(across), np.concatenate(depth),
            np.concatenate(index), thickness)


def _bond_vectors(data):
    """Bond vectors of every atom: ``(first_atom, vectors)`` from ASE."""
    try:
        from ase import Atoms
        from ase.data import covalent_radii, atomic_numbers
        from ase.neighborlist import neighbor_list
    except ImportError:
        return np.zeros(0, dtype=int), np.zeros((0, 3))
    symbols = [element if element in atomic_numbers else 'X'
               for element in map(clean_species_label, data.species)]
    atoms = Atoms(symbols=symbols, scaled_positions=np.mod(data.fractional, 1.0),
                  cell=data.lattice, pbc=True)
    radii = [covalent_radii[atomic_numbers.get(symbol, 0)] * 1.15 for symbol in symbols]
    try:
        return neighbor_list('iD', atoms, radii)
    except Exception:
        return np.zeros(0, dtype=int), np.zeros((0, 3))


def draw_structure(axes, data, profile, max_atoms=20000):
    """Draw the structure seen edge-on to the planes, on the profile's axis.

    The vertical axis runs along the shortest lattice vector lying in the
    planes, at the same scale as the horizontal one (unless that would show
    less than ``MIN_STRUCTURE_SPAN``, for a short period), and the depth is
    projected away; nearer atoms are drawn lighter.
    """
    axes.set_facecolor('white')
    axes.set_yticks([])
    axes.set_ylabel('Structure', fontsize=9)
    if data.n_atoms > max_atoms:
        axes.text(0.5, 0.5, '%d atoms: structure not drawn' % data.n_atoms,
                  transform=axes.transAxes, ha='center', va='center')
        return

    from ase.data import covalent_radii, atomic_numbers
    box = axes.get_position()
    width = box.width * axes.figure.get_figwidth()
    height = box.height * axes.figure.get_figheight()
    span = max(profile.period * height / width, MIN_STRUCTURE_SPAN)
    axes.set_ylim(0.0, span)

    along, across, depth, index, thickness = _edge_on_atoms(data, profile, span)
    if along.size > max_atoms:
        axes.text(0.5, 0.5, '%d atoms in view: structure not drawn' % along.size,
                  transform=axes.transAxes, ha='center', va='center')
        return
    if not along.size:
        return
    _, normal, _, in_plane = plane_geometry(data.lattice, profile.hkl)
    species = [data.species[i] for i in index]

    first, vectors = _bond_vectors(data)
    if first.size:
        order = np.argsort(first, kind='stable')
        first, vectors = first[order], vectors[order]
        starts_of = np.searchsorted(first, np.arange(data.n_atoms))
        counts = np.bincount(first, minlength=data.n_atoms)
        drawn = np.repeat(np.arange(along.size), counts[index])
        bond_rows = np.concatenate([np.arange(starts_of[i], starts_of[i] + counts[i])
                                    for i in index]) if drawn.size else np.zeros(0, int)
        if drawn.size:
            starts = np.column_stack((along[drawn], across[drawn]))
            steps = np.column_stack((vectors[bond_rows].dot(normal),
                                     vectors[bond_rows].dot(in_plane)))
            # Half a bond in each atom's colour.
            segments = np.stack((starts, starts + 0.5 * steps), axis=1)
            axes.add_collection(LineCollection(
                segments, colors=[species_color(species[k]) for k in drawn],
                linewidths=1.6, zorder=1))

    sizes = np.array([covalent_radii[atomic_numbers.get(clean_species_label(label), 0)]
                      for label in species])
    # Marker area in points squared, from the tighter of the two axis scales,
    # so that the atoms keep their size relative to the cell.
    scale = 72.0 * min(width / profile.period, height / span)
    areas = (sizes * 0.5 * scale) ** 2
    shade = 0.7 + 0.3 * depth / (thickness or 1.0)
    facecolors = np.array([species_color(label) for label in species]) * shade[:, None]
    order = np.argsort(depth)
    axes.scatter(along[order], across[order], s=areas[order], c=facecolors[order],
                 edgecolors='#333333', linewidths=0.4, zorder=2)
    axes.set_ylim(0.0, span)


CELL_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7),
              (4, 5), (4, 6), (5, 7), (6, 7)]
CELL_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
                        dtype=float)
PLANE_COLOR = '#e07a1f'
NORMAL_COLOR = '#2b6cb0'
#: The 3-D cell is schematic: no edge is drawn more than this many times
#: longer than the shortest, so that a slab does not shrink to a needle.
MAX_CELL_ASPECT = 3.0


def plane_polygon(hkl, value):
    """Where the plane ``h u + k v + l w = value`` cuts the unit cell.

    Returns the corners in fractional coordinates, in order around the
    plane, or ``None`` when the plane misses the cell (or only touches it).
    """
    hkl = np.asarray(hkl, dtype=float)
    points = []
    for a, b in CELL_EDGES:
        pa, pb = CELL_CORNERS[a], CELL_CORNERS[b]
        fa, fb = pa.dot(hkl) - value, pb.dot(hkl) - value
        if abs(fa) < 1e-12:
            points.append(pa)
        if fa * fb < 0:
            points.append(pa + (pb - pa) * fa / (fa - fb))
    if len(points) < 3:
        return None
    points = np.unique(np.round(points, 9), axis=0)
    if len(points) < 3:
        return None
    centre = points.mean(axis=0)
    normal = hkl / np.linalg.norm(hkl)
    first = points[0] - centre
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    angles = np.arctan2((points - centre).dot(second), (points - centre).dot(first))
    return points[np.argsort(angles)]


def planes_through_cell(profile, position):
    """Fractional polygons of every plane at ``position`` (Angstrom) in the cell.

    A position on the profile is a family of equivalent planes; those that
    cut the simulation cell are returned.
    """
    hkl = np.asarray(profile.hkl)
    value = position / profile.period - profile.shift
    low = int(np.floor(np.sum(np.minimum(hkl, 0)) - value)) - 1
    high = int(np.ceil(np.sum(np.maximum(hkl, 0)) - value)) + 1
    polygons = []
    for offset in range(low, high + 1):
        polygon = plane_polygon(hkl, value + offset)
        if polygon is not None:
            polygons.append(polygon)
    return polygons


def draw_cell(axes, data, profile, window=None, view=None, max_atoms=5000):
    """A small 3-D view of the cell with the planes of the profile.

    Shows the cell edges, the atoms, the plane normal (one period long) and
    either the planes at the two limits of ``window`` (red) or the plane at
    the origin of the profile (orange).  ``axes`` is a 3-D axes.  Very
    elongated cells are compressed along their long edges (see
    :data:`MAX_CELL_ASPECT`).
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    lattice = data.lattice
    corners = CELL_CORNERS.dot(lattice)
    for a, b in CELL_EDGES:
        axes.plot(*zip(corners[a], corners[b]), color='#5b6475', linewidth=0.8)

    if window is None:
        positions, colour, alpha = [0.0], PLANE_COLOR, 0.25
    else:
        positions, colour, alpha = list(window), WINDOW_COLOR, 0.25
    polygons = []
    for position in positions:
        polygons += planes_through_cell(profile, position)
    if polygons:
        axes.add_collection3d(Poly3DCollection(
            [polygon.dot(lattice) for polygon in polygons], facecolor=colour,
            edgecolor=colour, alpha=alpha, linewidths=1.0))

    if data.n_atoms <= max_atoms:
        wrapped = np.mod(data.fractional, 1.0)
        points, labels = [], []
        for shift in CELL_CORNERS:
            moved = wrapped + shift
            keep = np.all(moved <= 1.0 + 1e-6, axis=1)
            points.append(moved[keep])
            labels += [label for label, kept in zip(data.species, keep) if kept]
        points = np.vstack(points).dot(lattice)
        size = max(4.0, min(40.0, 2400.0 / max(len(labels), 1)))
        axes.scatter(*points.T, s=size, c=[species_color(label) for label in labels],
                     edgecolors='#333333', linewidths=0.3, depthshade=False)

    _, normal, period, _ = plane_geometry(lattice, profile.hkl)
    start = polygons[0].mean(axis=0).dot(lattice) if polygons else corners.mean(axis=0)
    axes.quiver(*start, *(normal * period), color=NORMAL_COLOR, linewidth=2.0,
                arrow_length_ratio=0.2)

    extent = np.ptp(corners, axis=0)
    extent = np.maximum(extent, 1e-6)
    extent = np.minimum(extent, MAX_CELL_ASPECT * extent.min())
    axes.set_box_aspect(extent)
    if view is not None:
        axes.view_init(*view)
    else:
        axes.view_init(18, -60)
    axes.set_axis_off()
    for label in data.species_labels:
        axes.scatter([], [], [], s=30, color=species_color(label),
                     edgecolors='#333333', linewidths=0.3, label=label)
    axes.legend(loc='upper left', fontsize=8, frameon=False, borderaxespad=0.0,
                handletextpad=0.2)


def draw_ldos(figure, profile, data=None, window=None, show_edges=False,
              threshold=0.05, colormap=DEFAULT_COLORMAP, log_scale=False,
              saturation=1.0, show_structure=True, show_cell=True, cell_view=None):
    """Draw ``profile`` (an :class:`~conquest_tools.ldos.LDOSProfile`) on ``figure``.

    ``data`` (the :class:`~conquest_tools.ldos.AtomicPDOS` it came from) is
    needed for the structure panel.  ``window`` is the slice of the cell,
    ``(low, high)`` in Angstrom, whose DOS the right-hand panel shows (the
    whole cell when ``None``).  ``saturation`` sets the top of the colour
    scale as a fraction of the largest value of the map.

    ``show_cell`` puts a small 3-D view of the cell and its planes in the top
    right corner (beside the structure, so it needs ``show_structure``);
    ``cell_view`` is its ``(elevation, azimuth)``, to keep the view the user
    turned it to.  Without it, that corner holds the species legend.

    Returns a dict of the axes, keyed ``'structure'``, ``'map'``,
    ``'colorbar'``, ``'dos'`` and ``'cell'``.
    """
    figure.clear()
    with_structure = show_structure and data is not None
    rows = [1.0, 2.6] if with_structure else [1.0]
    # Map, slice DOS (sharing the energy axis), then the colour bar, whose
    # tick labels go into the right margin.
    grid = figure.add_gridspec(len(rows), 4, height_ratios=rows,
                               width_ratios=[4.6, 1.3, 0.05, 0.12],
                               left=0.08, right=0.92, bottom=0.09, top=0.97,
                               hspace=0.06, wspace=0.05)
    map_row = len(rows) - 1
    map_axes = figure.add_subplot(grid[map_row, 0])
    dos_axes = figure.add_subplot(grid[map_row, 1], sharey=map_axes)
    colorbar_axes = figure.add_subplot(grid[map_row, 3])
    axes = {'map': map_axes, 'colorbar': colorbar_axes, 'dos': dos_axes}

    values = profile.total
    top = float(np.max(values)) * max(min(saturation, 1.0), 1e-3)
    if top <= 0:
        top = 1.0
    if log_scale:
        norm = mcolors.LogNorm(vmin=top * LOG_FLOOR, vmax=top, clip=True)
        shown = np.clip(values, top * LOG_FLOOR, None)
    else:
        norm = mcolors.Normalize(vmin=0.0, vmax=top, clip=True)
        shown = values

    half = 0.5 * profile.spacing
    de = 0.5 * (profile.energy[1] - profile.energy[0]) if profile.energy.size > 1 else 0.5
    extent = (profile.positions[0] - half, profile.positions[-1] + half,
              profile.energy[0] - de, profile.energy[-1] + de)
    image = map_axes.imshow(shown.T, origin='lower', aspect='auto', extent=extent,
                            cmap=get_colormap(colormap), norm=norm,
                            interpolation='bilinear')
    map_axes.set_xlim(0.0, profile.period)
    map_axes.set_ylim(profile.energy[0], profile.energy[-1])
    map_axes.axhline(0.0, color='#666666', linestyle='--', linewidth=0.9)
    map_axes.set_xlabel(profile.axis_label)
    map_axes.set_ylabel('Energy ($E - E_F$, eV)')

    colorbar = figure.colorbar(image, cax=colorbar_axes)
    shell = '' if profile.channel == 'total' else ' %s' % profile.channel
    colorbar.set_label('LDOS%s (states/eV/Å)' % shell, fontsize=9)
    colorbar_axes.tick_params(labelsize=8)

    if show_edges:
        valence, conduction = profile.band_edges(threshold)
        map_axes.plot(profile.positions, valence, color=EDGE_COLOR, linewidth=1.4,
                      label='Local band edges')
        map_axes.plot(profile.positions, conduction, color=EDGE_COLOR, linewidth=1.4)
        map_axes.legend(loc='upper right', fontsize=8, frameon=True)

    if window is not None:
        low, high = window
        # Lines only: a tint would change the colours the map is read by.
        for edge in (low, high):
            map_axes.axvline(edge, color=WINDOW_COLOR, linewidth=1.0, linestyle=':')

    totals = profile.layer_dos(window, all_orbitals=True)
    dos_axes.plot(totals['Total'], profile.energy, color=TOTAL_COLOR,
                  linewidth=1.4, label='Total')
    if profile.channel == 'total':
        if len(profile.selected) > 1 or len(profile.maps) > 1:
            for label in profile.selected:
                dos_axes.plot(totals[label], profile.energy, color=line_color(label),
                              linewidth=1.2, label=label)
    else:
        # The l shell of each species, with the total it belongs to.
        shells = profile.layer_dos(window)
        largest = float(np.max(np.abs(totals['Total']))) or 1.0
        shown = [label for label in profile.selected
                 if np.max(np.abs(shells[label])) > 1e-3 * largest]
        if len(shown) > 1:
            dos_axes.plot(shells['Total'], profile.energy, color=TOTAL_COLOR,
                          linewidth=1.2, linestyle='--', label='Total %s' % profile.channel)
        for label in shown:
            dos_axes.plot(shells[label], profile.energy, color=line_color(label),
                          linewidth=1.2, label='%s %s' % (label, profile.channel))
    dos_axes.axhline(0.0, color='#666666', linestyle='--', linewidth=0.9)
    dos_axes.set_xlim(left=0.0)
    dos_axes.set_xlabel('DOS (states/eV)')
    dos_axes.tick_params(labelleft=False)
    # The slice is named in the legend, inside the panel: a title above it
    # would sit under the 3-D cell view.
    title = 'Whole cell' if window is None else '%.2f–%.2f Å' % tuple(window)
    legend = dos_axes.legend(loc='upper right', fontsize=8, frameon=True, title=title)
    legend.get_title().set_fontsize(8)

    if with_structure:
        structure_axes = figure.add_subplot(grid[0, 0], sharex=map_axes)
        draw_structure(structure_axes, data, profile)
        structure_axes.tick_params(labelbottom=False)
        if window is not None:
            for edge in window:
                structure_axes.axvline(edge, color=WINDOW_COLOR, linewidth=1.0, linestyle=':')
        axes['structure'] = structure_axes
        if show_cell:
            cell_axes = figure.add_subplot(grid[0, 1:], projection='3d')
            draw_cell(cell_axes, data, profile, window=window, view=cell_view)
            axes['cell'] = cell_axes
        else:
            # The legend of species colours sits beside the structure.
            legend_axes = figure.add_subplot(grid[0, 1])
            legend_axes.axis('off')
            for label in data.species_labels:
                legend_axes.scatter([], [], s=60, color=species_color(label),
                                    edgecolors='#333333', linewidths=0.4, label=label)
            legend_axes.legend(loc='center', fontsize=9, frameon=False)

    return axes
