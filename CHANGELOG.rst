=========
Changelog
=========

0.99.1
------

No change to any result.

* ``pip install conquest-tools`` installs the package from PyPI, and the
  ``README`` says so. Its picture and links are full addresses, as the page
  there needs.
* Windows: with the PySide6 of conda the 3D view stayed blank, and nothing said
  why. The window now names the error and two ways out, and Qt is told where
  conda keeps the files of its web engine. The sandbox of that engine is not
  switched off; see "3D view" in ``docs/gui_and_viewers.rst``.
* New tests of results that were right but not protected: the k-point weights
  and Fermi levels of the DOS, the k-point weights of the projected DOS, the
  periodicity of the LDOS, the units of the calculator's eigenvalues, and
  forces that belong to an earlier geometry.
* ``tests/test_engine_derivatives.py`` compares the forces and stress of a real
  CONQUEST run with differences of its energies. It is optional: it needs
  CONQUEST.
* The readers, the physics and the commands are also tested on Windows and
  macOS.

0.99.0
------

First public release.

Earlier versions were shared with collaborators only. If you used one, the
lists below say what changed; the first group changes results.

**Corrections to results.** These gave wrong numbers; check earlier work that
relied on them.

* ASE calculator: ``atoms.get_stress()`` after ``get_potential_energy()``
  returned zero shear components. The full stress is now asked for from the
  start, and an output that has only its diagonal gives no ASE stress
  (``results['stress_diagonal']`` holds it).
* ASE calculator: ``read_results()`` on a run it did not write uses the
  parameters of the calculator. The magnetic moment was returned as zero, and a
  relaxation was read as a static run.
* ASE calculator: energies, forces and the final structure are read in the
  units of ``General.EnergyUnits`` and ``General.DistanceUnits``.
  ``coord_next.dat`` is always in Bohr.
* ASE calculator: SCF convergence is that of the last self-consistency cycle,
  and "reached SCF residual" counts as converged.
* ``ase.io.read(..., format='conquest-out')`` gives the final structure of a
  relaxation or an MD run with its energy and forces, not the starting one.
* The viewers and ``parse_structure_file`` follow ``General.DistanceUnits`` and
  the input of the run, also for a coordinate file in another directory. The
  bands and LDOS of a relaxation use its final cell, and so does
  ``examples/07_averaged_potential.py``.
* f orbitals are read from ``Atom*DOS_l.dat`` and ``Atom*DOS_lm.dat``. In a file
  resolved by l the s, p, d and f columns were taken for s and the three p.
* With ``Process.n_atoms_pDOS`` the sum of some atoms was shown as the total
  DOS. ``DOS.dat`` is used instead, or the total is marked as partial, also
  when no coordinate file says how many atoms there are.
* Each spin of a spin-polarised run keeps its own Fermi level and energy range
  in the DOS, the LDOS and the DOS panel of the band viewer. Channels on
  different energy grids are combined without losing states.
* Projections are refused when an ion file, an atom or a coefficient is
  missing, or when the energies of the wavefunction files are not those of
  ``eigenvalues.dat``; what was there used to be shown as if it were right. The
  bands are shown in any case, and the viewer says why there is no projection.
* A band-structure path is refused as the source of an LDOS, also when the ASE
  calculator wrote it as a list of k-points (from this version on).
* A coordinate file is read up to the number of atoms it declares, and refused
  when it has fewer.
* ASE calculator: k-point weights and occupations come from ``eigenvalues.dat``.
  ``Conquest_out_ase`` prints the weights to three decimals, and a full band of
  a 32-point mesh had 2.016 electrons.
* ``Conquest_input`` is read as CONQUEST tokenises it: ``IO.FractionalAtomicCoords
  = F`` was read as true, quotes stayed in file names, and spaces inside a value
  were merged.
* The ion file of a species is the one CONQUEST reads: the fourth field of
  ``ChemicalSpeciesLabel`` only with ``General.PAOFromFiles T``, and
  ``<label>.ion`` otherwise. The calculator writes that field when it sets the
  flag.
* A ``coord_next.dat`` named by ``IO.Coordinates`` is told apart from the one
  the run wrote by its place, not its name: the first is in the units of the
  input, the second in Bohr.
* The total DOS is the sum of the atom files only when they are exactly the
  atoms of the run, each with data; their sum keeps the states of every grid.
* A band path written by the ASE calculator is no sample of the Brillouin zone
  in the band viewer either.
* LDOS band edges are missing, not at the Fermi level, when the energy window
  does not hold it; a spatial width far below the grid spacing no longer gives
  a map of NaN.
* Two species of one element (``NiU`` and ``NiD``) are refused by the coordinate
  writer, and so by ``examples/01_input_and_structure.py``, which gave both the
  same species number.
* ASE calculator: ``kpts`` together with ``Diag.dk`` or ``Diag.KspaceLines`` is
  refused; CONQUEST let ``Diag.dk`` replace the mesh.

**Corrections**

* A keyword or block written twice in ``Conquest_input`` takes its first
  value, as in CONQUEST, however it is spelled. The last one used to win.
* ``Process*WF1.dat`` and ``WF2.dat`` of a spin-polarised run are projected.
  Binary files, CONQUEST's default, are named as the reason when there is no
  projection.
* ``Diag.MPMesh`` takes precedence over ``Diag.KspaceLines``, as in CONQUEST.
* ``conquest-structure-convert`` writes the units and the kind of coordinates
  that the input asks for, and refuses a cell that is not orthorhombic, or an
  input with two species of one element.
* ``md.stats`` is read when a restart appended to it without a header or in
  another ensemble, and when ``IO.OutputFile`` is in another directory.
* An ion file cut short raises ``ValueError`` and a missing one
  ``FileNotFoundError``. Projector energies below -100 Ry, which touch the
  index before them, are read.
* Stopping a run from the main window ends all its MPI processes, and kills
  them if they do not end within five seconds. What ``mpirun`` prints is shown.
  A calculator that reaches its ``timeout`` ends them in the same way.
* ``trajectory.xsf``: CONQUEST appends every run in a directory to it, and the
  main window showed them as one. It shows the last. A trajectory rewritten with
  as many frames as before replaces the old one.
* The axes of the monitoring plots show their values: the ticks of the
  logarithmic SCF axis were 1000 times too large, with "(x0.001)" in the label.
* Stop is reported as such whatever the exit code, and a launcher that exits
  with 0 without writing the output is not reported as a success.
* ASE calculator: a generated ion file is reused only when its sources and the
  file itself still hold what they held when it was made. On a timeout every
  process of the group gets five seconds to end, also when the launcher ends at
  once. Coordinates with Fortran exponents (``1D1``) and logicals
  (``.false.``) are read. ``read_results()`` of a relaxation with no structure
  given takes the species from the run's input.
* ``conquest-pdos --broadening 0`` is kept. PostProcessCQ's default broadening
  (0.001 Ha) is known when the input does not set it, so double broadening is
  warned about.
* An LDOS of a species that is not there is refused instead of empty, and
  Miller indices above 24 are refused before a very large search.
* ``conquest-structure-convert`` says that a plain XYZ file has no cell.
* ``examples/02_run_output.py`` reads the file ``IO.OutputFile`` names, and
  ``examples/07_averaged_potential.py`` needs the ``Conquest_input`` of the run.
* An empty ``mpi_command`` starts CONQUEST without MPI. The number of processes
  is given as ``-n``, which ``srun`` also takes, instead of ``-np``.
* The main window runs only a file named ``Conquest_input``: CONQUEST reads no
  other, and would run the one that happens to be there. Loading a second
  calculation no longer keeps the coordinate and ion files of the first.
* A calculator run puts the results of the last one aside as ``*.previous``
  until CONQUEST has written new ones. A command that fails before CONQUEST
  starts, or ends without output, no longer deletes them, and leaves them
  apart from the new input, which they do not belong to.
* ``ase.io.read(..., format='conquest-out')`` reads runs that print no forces.
* The main window names the files it cannot read and shows the others, and
  describes a list or a path of k-points as such instead of as a grid.
* The graphical commands refuse misspelt options.
* The monitoring panel draws CONQUEST's constant of motion ``H'`` under its own
  name, beside the potential, kinetic and total energies of an MD run. It was
  labelled "Total Energy".
* ``lbfgs`` and ``pulay`` relaxations are monitored (CONQUEST runs ``sqnm`` for
  ``pulay``), and records in Ry, eV or Å are converted.
* Species labels with a spin suffix (``NiU``, ``NiD``, ``Fe_up``, ``FeUP``) and labels in
  capitals (``CU``) are recognised as their element.
* ``trajectory.xsf`` files that start with ``ANIMSTEPS`` and repeat the cell in
  every frame are read.
* The main window finds the output of an input given by a relative path.
* The PDOS viewer scales its axis to what the energy window shows, and no
  longer mirrors it below zero for a slightly negative Mulliken weight.
* Starting a run no longer empties the previous output: CONQUEST replaces it.
* ASE's k-point labels of two characters (``M1``, ``X1``) are accepted in a
  ``Diag.KpointLines`` block written from a path.
* A missing structure file raises ``FileNotFoundError`` instead of returning an
  empty structure; ``md.stats`` read while CONQUEST writes it drops the
  incomplete row; a spin-polarised DOS keeps one Fermi level per spin.

**Changes for scripts**

* Removed: the old names kept in ``conquest_gui`` (``conquest_gui.io``,
  ``conquest_gui.data``, ``conquest_gui.bands_parser``...), and
  ``conquest_tools.data``. ``parse_ion_file`` and ``IonData`` are in
  ``conquest_tools.io.ion``.
* Removed from ``conquest_tools.io``: ``read_conquest_structure`` (use
  ``read_cell_and_positions`` or ``read_conquest``), ``read_conquest_pdos`` (use
  ``conquest_tools.io.pdos``), ``read_input_log``, ``read_conquest_in`` and
  ``write_conquest_in`` (``read_conquest_input``, ``write_conquest_input``),
  ``ConquestEnv`` (``ConquestProfile``), ``fdf_key`` and ``text_to_stream``. Also
  removed: ``io.pdos.get_species_mapping`` (``io.structure.read_species_mapping``)
  and ``io.structure.read_fractional_coordinate_flag``. ``parse_band_structure_dat``
  has no successor: the bands are read from ``eigenvalues.dat``, not from the
  ``BandStructure.dat`` of PostProcessCQ.
* ``parse_structure_file(path, input_data)`` takes the parsed input in place of
  ``fractional``, and raises ``ValueError`` for a file it cannot read.
* ``get_basis_set_type`` takes the ``IonData`` only.
* ``parse_structure_file`` takes the run ``directory`` (default: the file's
  own) to tell its input coordinates from the ones CONQUEST wrote.
* GUI helpers moved: ``conquest_gui.pdos_gui.apply_gaussian_broadening`` is
  ``conquest_tools.ldos.gaussian_broaden``, and ``conquest-basis`` starts from
  ``conquest_gui.basis_main.main``.
* ``read_conquest_input`` needs ``IO.Coordinates`` in the input, as CONQUEST does.
* ``combine_data`` returns ``ion_files`` by file name, and ``errors``.
* New: ``get_fermi_levels`` (one per spin) and ``read_final_structure``.
* ``read_conquest_md_stats(filepath)`` (was ``file_path``) returns every column, under the names ``steps``,
  ``potential_energy``, ``kinetic_energy``, ``thermostat_energy``,
  ``barostat_energy``, ``pv``, ``conserved_energy``, ``temperature``,
  ``pressure`` and ``volume``; a column that some steps do not have is ``nan``
  there.
* ``parse_conquest_out_metrics`` names the series of a relaxation
  ``geometry_*`` (was ``cg_*``) and puts those of an MD run under ``md``.
