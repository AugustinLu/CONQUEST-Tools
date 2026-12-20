ASE calculator for CONQUEST
===========================

``conquest_tools`` provides an `ASE <https://ase-lib.org>`_ calculator for
CONQUEST and the file formats ``conquest``, ``conquest-input`` and
``conquest-out``. It works with an unmodified ASE, version 3.23 or later, and
is installed with the rest of CONQUEST-tools::

    python -m pip install conquest-tools

The calculator itself imports only ASE and NumPy. On a machine where the
graphical dependencies of the GUI cannot be installed (typically an older
cluster, where pip finds no PySide6), it can be installed alone::

    python -m pip install --no-deps conquest-tools
    python -m pip install --prefer-binary ase

The ASE interface to CONQUEST was written by J. Kane Shenton, Jack Baker,
J. Poulton, Zamaan Raza and Lionel A. Truflandier, and developed by
L. A. Truflandier as the
`ASE-CONQUEST fork <https://gitlab.com/lionelalexandre/ase-Conquest>`_ of ASE.
The calculator documented here is a 2026 rewrite of their work, on the profile
API of ASE 3.23 and later.

CONQUEST is a periodic electronic-structure code using localized numerical
basis functions. Install and validate the executable and its ion library
separately.

Coming from the ASE-CONQUEST fork
---------------------------------

Only the imports change::

    # from ase.calculators.conquest import Conquest, ConquestProfile
    from conquest_tools import Conquest, ConquestProfile
    # from ase.io.conquest import get_fermi_level
    from conquest_tools.io import get_fermi_level

``ConquestCalculator`` is another name for ``Conquest``. Uninstall the fork
first (``pip uninstall ase``, then ``pip install ase``): with the fork still
installed, ASE warns that the three formats are defined twice and uses the
fork's. Of the fork's other names, ``read_conquest_in`` and
``write_conquest_in`` are now ``read_conquest_input`` and
``write_conquest_input``, and ``ConquestEnv`` is replaced by
``ConquestProfile``.

Configuration
-------------

Use an ASE command profile, including any MPI launcher::

    from ase.build import bulk
    from conquest_tools import Conquest, ConquestProfile

    profile = ConquestProfile(
        command='mpirun -np 4 /path/to/Conquest',
        pseudo_path='/path/to/ions/PBEsol',
    )
    atoms = bulk('Si', cubic=True)
    atoms.calc = Conquest(
        profile=profile, directory='silicon', xc='PBESOL',
        grid_cutoff=100, kpts=(2, 2, 2), scf_tolerance=1e-7,
        basis={'Si': {'file': 'Si.ion'}},
    )
    energy = atoms.get_potential_energy()
    free_energy = atoms.get_potential_energy(force_consistent=True)
    forces = atoms.get_forces()
    stress = atoms.get_stress()

A configuration file at ``~/.config/ase/config.ini`` can supply the profile::

    [conquest]
    command = mpirun -np 4 /path/to/Conquest
    pseudo_path = /path/to/ions/PBEsol
    supports_general_cells = false

``binary=`` is accepted as an alias for ``command=``. The original fork's
``[parallel]`` configuration is accepted with ``binary``, while a modern
``command`` contains the whole launcher. Shell quoting is supported; shell
redirection and shell operators are not. Standard output goes to
``Conquest.stdout`` and errors to ``Conquest.stderr``. Neither file aliases
the output files managed by CONQUEST itself.

``ASE_CONQUEST_COMMAND`` and ``CQ_PP_PATH`` remain compatibility fallbacks.
Passing the former or ``command`` to the calculator instead of a profile
emits a deprecation warning. ``label`` and ``restart`` are unsupported;
use ``directory`` and construct a new calculator when changing parameters.
No time limit applies by default. An optional ``timeout`` (seconds, in the
profile or configuration file) bounds each engine and ``MakeIonFiles``
invocation; on expiry or interruption the whole local process group is killed.
CONQUEST has no version option, and any invocation would start the
calculation in its working directory, so ``ConquestProfile.version()`` never
runs the executable. After a calculation, ``calc.get_engine_version()``
returns the version comment printed in the main output.

Input and basis
---------------

Shortcut parameters are ``xc``, ``grid_cutoff`` (Hartree), ``kpts``,
``self_consistent``, ``scf_tolerance`` and ``nspin`` (1 or 2). Other scalar
parameters are CONQUEST FDF flags. They may be given in any case and
punctuation that CONQUEST accepts (``IO.Iprint``, ``io.iprint``,
``io_iprint``). Explicit engine flags override shortcut/default
values. Conflicting aliases within one mapping are rejected. Each flag is
written exactly once.

The calculator writes ``IO.Iprint 2`` unless told otherwise. It reads the
``DFT total energy`` line of the main output, which CONQUEST prints only at a
high enough level: ``IO.Iprint_gen`` (by default ``IO.Iprint``) of at least 1
for static and ``lbfgs`` runs, and at least 2 for ``cg``, ``sqnm``, ``pulay``
and ``md``, which compute the energy one minimisation layer down. A lower level
raises ``ValueError`` when the input is written, before CONQUEST runs.

The calculator's default occupation smearing is ``Diag.SmearingType 1``
(Methfessel-Paxton) with ``Diag.kT 0.001`` Ha, and it does not write
``Diag.MPOrder``. CONQUEST's default order is 0, and Methfessel-Paxton of order
0 is Gaussian smearing (occupation ``erfc((e - Ef)/kT)/2``). The default is
therefore Gaussian smearing of width 0.001 Ha. Set ``Diag.MPOrder 1`` for
first-order Methfessel-Paxton, or ``Diag.SmearingType 0`` for Fermi-Dirac
(CONQUEST's own default type).

``Conquest_input`` is written as the CONQUEST manual spells it: flags in their
documented form (``IO.Coordinates``, ``minE.SCTolerance``, ``Diag.kT``) and
logical values as ``T`` and ``F``. The file therefore reads like a hand-written
input, passes ``conquest-input-check``, and is understood by the GUI and the
viewers. A flag that CONQUEST-tools does not know, for example one introduced
after CONQUEST 1.6, is written in the spelling in which it was given. The
input of ``MakeIonFiles`` follows the same rule.

``basis`` maps elements to ion files and optional species-block flags::

    basis = {'Si': {'file': 'Si_custom.ion', 'Atom.NumberOfSupports': 4}}

The calculator copies the selected ion to ``Si.ion`` in the run directory,
reads its valence, PAO count and cutoff metadata, and applies explicit
species overrides once. Missing or malformed ion files raise an error before
execution. Generation with ``gen_basis=True`` uses ``MakeIonFiles`` (or the
profile's ``gen_basis_cmd``); input/VKB files are staged under short names,
and the process working directory is never changed globally.

Supported named functionals include PZ, PW92/LDA, PBE, revPBE, RPBE, WC,
BLYP and PBEsol. BLYP maps to LibXC B88+LYP (``-106131``), and PBEsol to
LibXC exchange 116 plus correlation 133 (``-116133``). Those negative IDs
require a CONQUEST build linked to LibXC. Raw integer IDs are supported for
expert use; availability depends on the engine. ``General.DifferentFunctional``
is never enabled implicitly. An intentional mismatch must be requested
explicitly; that flag does not change the pseudopotential or establish
its suitability.

Meshes can be lists, tuples or arrays of three positive integers. Explicit
fractional k-points have shape (N,3) or (N,4), the fourth column being the
weight. ASE ``BandPath`` objects and cell-aware ``{'path': ..., 'npoints': ...}``
dictionaries are supported. The path coordinates come from the actual
cell rather than guessing symmetry from its lengths.
Specify either ``kpts`` or native ``Diag`` k-point flags (``Diag.MPMesh*``,
``Diag.NumKpts``, ``Diag.dk``, ``Diag.KspaceLines``). Combining both is
rejected: CONQUEST would let ``Diag.dk`` replace the mesh, for example.

Geometry and magnetic states
-----------------------------

CONQUEST requires a nonsingular right-handed 3D cell and periodic boundaries
in all directions. Standard executables support axis-aligned orthorhombic
cells. General cells require a separately verified general-cell executable
and ``ConquestProfile(..., supports_general_cells=True)``. Merely writing
nine cell components cannot add that capability to standard CONQUEST.
Cell vectors are written as rows. The coordinate mode follows
``IO.FractionalAtomicCoords`` and distance units follow
``General.DistanceUnits`` (Bohr by default, or Angstrom).

Fractional coordinates within 1e-12 of a cell face are written as exactly 0.
Wrapping can otherwise leave a site at 0.9999999999999999, which has aborted
CONQUEST's partitioning ("Pair not found in make_table").

``FixAtoms``, ``FixScaled`` and ``FixCartesian`` motion flags are supported.
Partial constraints on a general cell must match the coordinate system.
Other constraints raise an error rather than being silently discarded.
By default (``AtomMove.TypeOfRun static``) CONQUEST computes one structure
and ASE optimizers or dynamics move the atoms.

CONQUEST can also relax the structure itself. Set ``AtomMove.TypeOfRun`` to
``cg``, ``sqnm`` or ``lbfgs`` (and ``AtomMove.OptCell True`` to relax the
cell)::

    atoms.calc = Conquest(profile=profile, directory='relax', basis=basis,
                          **{'AtomMove.TypeOfRun': 'sqnm',
                             'AtomMove.MaxForceTol': 1e-3})   # Ha/bohr
    energy = atoms.get_potential_energy()
    relaxed = atoms.calc.get_relaxed_atoms()

The energy, forces and stress then belong to the final structure, which
``get_relaxed_atoms()`` returns; the ``Atoms`` object the calculation started
from is not modified. The calculator requires CONQUEST's own convergence
message and raises ``CalculationFailed`` if the relaxation stopped at its step
limit (``AtomMove.NumSteps``).

CONQUEST's own molecular dynamics is supported with ``AtomMove.TypeOfRun md``
(``MD.Ensemble nve``, ``nvt`` or ``npt``, ``MD.Thermostat``,
``AtomMove.Timestep``, ``AtomMove.IonTemperature``, ``AtomMove.NumSteps``).
The run ends after its steps with no convergence message, and none is
required. The energy, forces and stress are those of the last step, and
``get_relaxed_atoms()`` returns its structure, read from ``coord_next.dat``.
The trajectory (``trajectory.xsf``, ``md.frames``) and ``md.stats`` stay in
the calculation directory for the caller to read.

Nonzero collinear initial ASE moments enable spin polarization and become
species ``Atom.SpinNeUp/Atom.SpinNeDn`` populations. At present all atoms of
one element must have the same initial moment. Different moments on the same
element, including antiferromagnetic initialization, require separate
CONQUEST species and are explicitly rejected by this interface. This is a
known limitation, not a validated antiferromagnetic workflow.

Results and validation
----------------------

The calculator reads its configured ``IO.OutputFile`` for full stress and
free energy, and ``Conquest_out_ase`` for complete forces and bands. It checks
normal completion, reported SCF convergence, matching energies, and atom
counts. Existing outputs for the invocation are renamed to ``*.previous``
before execution, because Fortran can otherwise leave trailing bytes in old
files, and deleted once CONQUEST has written its new output. Diagnostic
bytes decode with replacement; invalid numeric fields, truncated tables,
and incompatible output files raise errors. A missing free-energy value
is not replaced with the total energy, except in an order-N run, which has no
electronic entropy.

ASE stress order is ``[xx, yy, zz, yz, xz, xy]`` in eV/Angstrom cubed.
CONQUEST's printed GPa stress has the same sign: positive tensile stress,
pressure equal to minus one third of its trace. Full off-diagonal components
are symmetrized. The final stress record is selected consistently with the
final energy and forces. The calculator asks CONQUEST for the full stress
(``AtomMove.FullStress T``) unless you set that flag yourself: without it
CONQUEST prints the diagonal only. An output that has only the diagonal gives no ASE stress;
``results['stress_diagonal']`` holds the three values.

Energies, forces and lengths are converted from the units CONQUEST was asked
to print (``General.EnergyUnits``, ``General.DistanceUnits``).

After ``atoms.get_potential_energy()``, electronic-state accessors load bands
lazily: ``get_eigenvalues``, ``get_fermi_level``, ``get_ibz_k_points``,
``get_k_point_weights``, ``get_number_of_spins``, and
``get_occupation_numbers``. Eigenvalues and Fermi levels are in eV. Occupations
remove CONQUEST's k-point weighting and include ASE spin degeneracy; accuracy
is limited by CONQUEST's printed weights and occupations. Bands are unavailable
for order-N calculations; request scalar energies/forces/stress instead.

A static diagonalisation run with ``IO.write_proj_DOS T`` or ``IO.outputWF T``
has no forces: CONQUEST skips the force calculation when it writes
wavefunctions, self-consistent or not (for example the DOS of a stored density
with ``minE.SelfConsistent F`` and ``General.LoadRho T``). The results then
carry no forces, ``get_forces()`` raises ``PropertyNotImplementedError``, and
the energy and electronic-state accessors work as usual.

For order-N runs the calculator emits a ``UserWarning`` when CONQUEST reports
that it reset the density-matrix minimisation (``lateDM: reset since failed to
reduce residual``). Such a run can end with a reported SCF convergence and an
energy well above the ground state: with a minimal basis on 64 Si atoms,
``DM.L_range`` 12 and 16 a0 gave 245 and 86 meV/atom above k-converged
diagonalisation, but 20 a0 gave 405 meV/atom with repeated resets. Converge
order-N settings explicitly; this interface does not choose them.

With ``DM.SolutionMethod ordern`` and ``minE.MixedLSelfConsistent T``,
CONQUEST converges the charge inside the density-matrix minimisation and
prints no SCF message. The calculator then requires instead that the last
minimisation in the output ends with ``lateDM: reached residual``; a final
reset raises ``CalculationFailed``. With diagonalisation CONQUEST ignores the
mixed mode, and the usual SCF message is required.

``ase.io.read(..., format='conquest-out')`` reconstructs geometry from companion
``Conquest_input`` and coordinates when available. A stream without companion
files returns X atoms with ``conquest_geometry_unknown=True``. Passing atoms
explicitly to ``read_conquest_out`` returns a count-validated results mapping.

Regression fixtures contain genuine executable output. Passing interface
regressions establishes parsing and lifecycle behavior, not convergence of
a scientific calculation or correctness of a particular CONQUEST binary.
Verify free-energy derivatives, grid/basis/k-point convergence, and magnetic
states for the executable and datasets used in production.
