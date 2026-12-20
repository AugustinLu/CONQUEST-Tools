===============
GUI and viewers
===============

Every window is also a command; ``--help`` lists its options. The viewers take
an optional calculation directory.

.. contents::
   :local:
   :depth: 1

GUI
===

.. image:: images/conquest_gui.png
   :alt: Main window: input files, 3D structure, parameters, and the convergence of a phenol relaxation
   :width: 100%

The main graphical user interface for CONQUEST. Start it using:

.. code-block:: bash

    conquest-gui

Open a ``Conquest_input``; the GUI then finds the coordinate file
(``IO.Coordinates``, or ``coords.dat`` when the input names none), the
``.ion`` files and the output file in the same directory, and shows the
parameters, the species and their basis sets, and the structure in 3D. MD and
relaxation trajectories (``trajectory.xyz`` or ``trajectory.xsf``) can be
stepped through frame by frame.

**Run Conquest** starts the calculation with the MPI command and executable of
the configuration (see `Configuration`_); this is not available on Windows.
While a run is in progress, whether started from the GUI or elsewhere, the
right-hand panel follows it: the SCF residual of a static run, energy, force
and stress of a relaxation, or the energies, temperature and pressure of an MD
run from ``md.stats``. It stops polling when the output says the run has
finished or stopped with an error.

3D view
-------

The 3D views use `3Dmol.js <https://3dmol.csb.pitt.edu>`_, which the window
loads from the internet. Without a connection the rest of the GUI works and
the structure panel stays empty. The structure itself is not sent anywhere.

When the web engine of Qt that draws the view ends with an error, the panel
says so. On Windows this happens with the PySide6 of conda (reported for
6.9.2 of conda-forge, code ``0xc0000135``), and the other windows are not
affected. There are two ways out:

* Use PySide6 from pip, in an environment of its own. This is the better one.
  On the machine of the report, a web page with 3D graphics worked with
  PySide6 6.12.1 from pip.
* Set ``QTWEBENGINE_DISABLE_SANDBOX=1`` before starting the window. This
  switches off the sandbox, which limits what a web page can do to the
  computer, and the page loads its script from the internet.
  CONQUEST-tools therefore does not set it for you. In a command prompt::

      set QTWEBENGINE_DISABLE_SANDBOX=1
      conquest-gui

  In PowerShell the first line is ``$env:QTWEBENGINE_DISABLE_SANDBOX = "1"``.

PDOS Viewer
===========

A standalone interactive tool to parse, visualize, and export Projected Density of States (PDOS) from CONQUEST output files.

.. image:: images/pdos_viewer.png
   :alt: PDOS viewer: total and species-resolved DOS of cubic SrTiO3
   :width: 100%


It supports multiple display modes (Total DOS, Species-resolved, Orbital-resolved, and Atom-resolved) and automatically handles spin-polarized data. For a spin-polarized calculation the sidebar offers the two channels mirrored about the axis, either channel on its own, or their difference. Start it using:

.. code-block:: bash

    conquest-pdos [optional: path/to/calculation]

The projected curves come from PostProcessCQ's ``Atom*DOS*.dat`` files. Without
them, the viewer projects the wavefunction coefficients itself (``Process*WF.dat``,
written with ``IO.outputWF T``, ``IO.write_proj_DOS T`` and
``IO.MatrixFile.BinaryFormat F``, since CONQUEST writes them in binary by
default), the same Mulliken
projection the band structure viewer uses. A band-structure run does not sample
the Brillouin zone, so when a directory holds one alongside a ``pdos/``
Monkhorst-Pack run, that run's DOS is shown instead.

Every source counts both spins of a non-spin-polarised run, as PostProcessCQ
does: ``DOS.dat``, ``Atom*DOS*.dat``, ``eigenvalues.dat`` and the
wavefunction projection give the same curves for the same run, two states per
band, so the occupied states integrate to the number of electrons. The DOS
panel of the band structure viewer counts them the same way. A spin-polarised
run counts each channel's own states.

LDOS Profile
============

The "LDOS profile" tab of the PDOS viewer shows where in the cell the states of
each energy are, along the normal of a family of lattice planes: across an
interface, a grain boundary or a slab. The structure, seen edge-on to the
planes, is drawn on the same axis above the map; a small 3D view of the cell in
the top right corner shows where the planes lie (drag it to turn it); and the
right-hand panel shows the DOS of a slice of the cell by species (drag across
the map to choose it); with an orbital channel selected, that shell for each
species beside the all-orbital total.

.. image:: images/ldos_profile.png
   :alt: LDOS profile of the p states of a 12-layer Si(001) slab along (0 0 1): surface states at the Fermi level on both faces, the 3D cell with the planes of the selected slice, and the slice's p DOS beside its total
   :width: 100%

It needs the same data as the projected modes of the PDOS viewer. Each atom's
DOS is spread over a Gaussian of width ``sigma_z`` centred on the atom, summed
over periodic images, so the map is in states/eV/Å and integrates over the cell
to the projected DOS. It is per simulation cell (summed over the cell's extent
parallel to the planes), so its average is the cell's DOS divided by the period
d, and maps of different planes differ in scale by their periods. A
non-spin-polarised run counts both spins, as PostProcessCQ does, from either
source. The resolution is that of the atomic projection: states
belong to atoms, never to the space between them, so ``sigma_z`` of about one
interlayer spacing is the useful range. The local band edges are where the
LDOS crosses a threshold; they move with it and with both broadenings, so
compare them between regions computed with the same settings.

**Which planes.** a, b and c follow the normal of the planes spanned by the
other two cell vectors; any Miller indices (h k l) other than 0 0 0 give
another family. The profile is always exactly periodic: every lattice
translation lands on a whole number of plane spacings ``d = 1/|G|``, with
``G = h b1 + k b2 + l b3``, whatever the cell. The indices are those of the
simulation cell (the cell of the coordinate file), not of the crystal's
conventional cell; for hexagonal (h k i l) indices, leave out i. Higher
indices give a shorter period, which the tab shows beside the indices; once d
is less than about three times ``sigma_z`` the profile is close to flat, and
the tab and the command line say so.

The same figure and the map can be written without opening a window:

.. code-block:: bash

    conquest-ldos path/to/calculation --axis c --sigma-z 1.0 --emin -6 --emax 6 \
        --edges --window 10 19 --save ldos.png --data ldos.dat

``--hkl H K L`` follows the normal of any lattice planes, ``--species``,
``--orbital`` and ``--spin`` select what the map shows, ``--cmap`` takes any
Matplotlib colour map or one of the rainbows with a white zero
(``rainbow_white``, ``turbo_white`` and ``jet_white``), ``--no-cell`` leaves
out the 3D view, and ``--data`` writes text blocks for gnuplot's ``pm3d`` or,
for a ``.npz`` name, a NumPy archive with each species' map. Without ``--save`` or ``--data`` the command opens the
viewer on this tab. From Python:

.. code-block:: python

    from conquest_tools.ldos import load_atomic_pdos, compute_ldos

    data = load_atomic_pdos("path/to/calculation")
    profile = compute_ldos(data, direction="c", sigma_z=1.0, energy_window=(-6, 6))
    profile.total                      # (n_positions, n_energies), states/eV/Å
    profile.layer_dos((10.0, 19.0))    # DOS of a slice, by species
    valence, conduction = profile.band_edges(threshold=0.05)

Band Structure Viewer
=====================

An interactive projected band structure ("fat bands") viewer. It plots ``E(k)``
along the k-point path with an aligned DOS panel, and colours every state by its
Mulliken decomposition onto species, angular momenta or individual atomic
orbitals.

.. image:: images/band_structure_viewer.png
   :alt: Band structure viewer: bands of cubic SrTiO3 coloured by species, with the DOS beside them
   :width: 100%

Start it using:

.. code-block:: bash

    conquest-bands [optional: path/to/calculation]

Plain band structures need only ``eigenvalues.dat``. To colour the bands, the
CONQUEST run must also have written its wavefunction coefficients:

.. code-block:: fortran

    Diag.KspaceLines           T     ! k-points along lines, see Diag.KpointLines
    IO.outputWF                T
    IO.write_proj_DOS          T     ! also writes ProcessSij*WF.dat
    IO.MatrixFile.BinaryFormat F     ! ASCII; the binary form is not read
    IO.WFRangeRelative         T
    IO.min_wf_E               -0.3   ! Ha, relative to the Fermi level
    IO.max_wf_E                0.3

CONQUEST 1.6 adds the occupation of every state as a third column in
``eigenvalues.dat``.  The parser exposes these values as
``BandStructure.occupations`` while continuing to read the older two-column
format.

**Python API**

The projection cube and its reductions are available without the GUI:

.. code-block:: python

    from conquest_tools.io.bands import load_band_structure

    bands = load_band_structure("path/to/calculation")
    cube = bands.cube(spin=0)      # (n_kpoints, n_projected_bands, n_atoms, n_orbitals)

    bands.get_weights(mode="species", target="O")
    bands.get_weights(mode="orbital", target="d")
    bands.get_weights(mode="atom_orbital", atom_id=3, orbital="pz")

Basis Analyzer
==============

A graphical tool to parse and visualize CONQUEST ion basis sets (``.ion`` files). It extracts the pseudo-atomic orbitals (PAOs), Kleinman-Bylander (KB) projectors, and local potentials, providing a complete "ID card" for a given element.

.. image:: images/basis_analyzer.png
   :alt: Basis analyzer: pseudo-atomic orbitals of titanium
   :width: 100%

Start the standalone tool using:

.. code-block:: bash

    conquest-basis [optional: path/to/element.ion]

For headless environments or automated workflows, ``--save`` writes the plots
to disk and exits without opening the GUI:

.. code-block:: bash

    conquest-basis element.ion --save

This writes ``element_PAOs.png``, ``element_KBs.png`` and
``element_Potentials.png`` into the current directory.

**Python API**

The same reader is available to scripts:

.. code-block:: python

    from conquest_tools.io.ion import parse_ion_file

    # Parse the ion file
    ion = parse_ion_file("Hf.ion")

    print(f"Element: {ion.symbol}, mass={ion.mass}")
    print(f"Valence charge: {ion.valence_charge}")
    print(f"Number of PAOs: {len(ion.paos)}")

``parse_ion_file`` returns an ``IonData``: the orbitals (``paos``), projectors
(``kbs``), potentials and the header of the file.

Average Potential Viewer
========================

``conquest-potential`` is a standalone viewer for CONQUEST's planar-averaged
electrostatic potential and electron density along a surface normal. It is
also available through the **Average Potential** button in the main GUI.

.. figure:: images/average_potential_viewer.png
   :alt: CONQUEST potential viewer showing a slab potential with a dipole-correction discontinuity in the vacuum
   :width: 100%

   A surface-dipole-corrected slab calculation. The jump near the left edge
   is the intentional discontinuity of the dipole correction in the vacuum.

Enable output in ``Conquest_input`` with:

.. code-block:: text

    SC.OutputAveragePotential        T
    SC.SurfaceNormal                 z
    SC.SurfaceDipoleCorrection       T     ! optional for slab calculations

``SC.OutputAveragePotential`` writes ``AveragedPotential.dat`` with or without
dipole correction. ``SC.SurfaceNormal`` selects ``x``, ``y`` or ``z``; the
quantities are averaged over the plane perpendicular to that axis.

The resulting ``AveragedPotential.dat`` can be opened from the main GUI or
with the standalone viewer:

.. code-block:: bash

    conquest-potential [optional: path/to/calculation]

Use **Load Directory** to select a calculation, and **Reload** to read updated
output, including a file written after the viewer was opened. The plot selector
offers:

* **Potential (as written):** the potential column in the output file. This
  already includes the dipole correction when it was applied.
* **Potential without dipole correction:** the written potential minus
  ``V_dipole``, reconstructing the potential before the correction was applied.
* **Density:** the planar-averaged electron density.
* **Dipole correction:** the separately written ``V_dipole`` term.

The file contains grid-point index, potential and density, plus an optional
fourth ``V_dipole`` column. Potential values are in Hartree (Ha), density is in
electrons per cubic Bohr, and the horizontal axis shows grid-point indices.
The two dipole-specific modes are disabled when the fourth column is absent.

**Understanding the jump in the example**

The sharp jump on the left is expected when ``SC.SurfaceDipoleCorrection T``
is enabled. The correction cancels the artificial field across the periodic
vacuum and introduces a discontinuity there. Unless
``SC.DiscontinuityLocation`` is explicitly set in fractional coordinates,
CONQUEST places it where the absolute planar-averaged density is smallest.
In the example, the jump is between grid points 2 and 3 and is present in
both the potential and ``V_dipole`` columns of the raw output. The slanted
line across the jump connects those two samples; it is not a parser error.

Select **Dipole correction** to inspect the sawtooth term or **Potential
without dipole correction** to see the underlying continuous potential.
The two vacuum plateaus in the corrected slab potential can have different
levels; their difference reflects the slab's dipole. See the
`CONQUEST surface dipole correction documentation
<https://conquest.readthedocs.io/en/latest/groundstate.html#surface-dipole-correction>`_
for the method and input parameters.

**Python API**

The same parser is available for scripts and notebooks:

.. code-block:: python

    from conquest_tools.io import read_averaged_potential

    profile = read_averaged_potential("path/to/calculation/AveragedPotential.dat")
    potential = profile.potential             # as written, in Ha
    density = profile.density                 # electrons / Bohr**3
    if profile.has_dipole_correction:
        dipole = profile.dipole               # in Ha
        uncorrected = profile.uncorrected_potential

Input Checker
=============

Checks a ``Conquest_input`` file against the CONQUEST 1.6 executable and
PostProcessCQ vocabularies. It reports unrecognized or miscapitalized scalar
keywords and blocks, removed 1.5 inputs, and malformed DFT+U projector
definitions.

.. code-block:: bash

    conquest-input-check [input_file]

If no ``input_file`` is provided, it defaults to checking ``Conquest_input`` in the current directory.

DFT+U (called LDA+U in some early development commits) uses the final 1.6
spelling and five-column projector block:

.. code-block:: fortran

    DM.DFTplusU T
    DM.WriteOccMat T

    # species, n, l, zeta, U (Hartree)
    %block DFTplusU
    1 3 2 1 0.0772
    %endblock

Only PAO projectors are supported by CONQUEST 1.6; the checker warns when
DFT+U is combined with ``Basis.BasisSet blips``. See
`conquest_1_6.md <conquest_1_6.md>`_ for the complete migration summary.

Structure Converter
===================

Uses ASE (Atomic Simulation Environment) to convert a structure file with a
cell, such as a ``.cif`` or an extended XYZ with ``Lattice="..."``, into
CONQUEST's ``coords.dat`` format. A plain XYZ file has no cell and is refused.
The species order, the units (``General.DistanceUnits``) and the kind of
coordinates (``IO.FractionalAtomicCoords``) are those of the ``Conquest_input``;
without one, the order is alphabetical and the coordinates are fractional, in
Bohr. ``--cartesian`` writes Cartesian coordinates whatever the input says. A
cell that is not orthorhombic is refused, as CONQUEST refuses it, and so is an
input with two species of one element (``NiU`` and ``NiD``): the structure file
does not say which atom is which.

.. code-block:: bash

    conquest-structure-convert <input_file> [-o coords.dat] [--cartesian] [--conquest-input Conquest_input]

Configuration
=============

The GUI reads the CONQUEST executable, the MPI command and the default numbers
of MPI processes and OpenMP threads from a ``config.json``. The first of these
files that can be read is used:

1. ``~/.config/conquest-gui/config.json``
2. ``config.json`` in the directory the GUI is started from
3. ``config.json`` in the installed ``conquest_gui`` package

When none exists, the GUI copies the example below to the first location, so
that is the file to edit. Example ``config.json``:

.. code-block:: json

    {
        "executable": "Conquest",
        "mpi_command": "mpirun",
        "default_mpi_processes": 4,
        "default_omp_threads": 1
    }

``mpi_command`` can have options of its own (``"srun --exclusive"``); leave it
empty to start CONQUEST without MPI.

*Note: For macOS using Homebrew, your mpi_command might look like "/opt/homebrew/bin/mpirun".*
