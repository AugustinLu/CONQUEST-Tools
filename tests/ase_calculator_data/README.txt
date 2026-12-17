si-main.out and si-ase.out are genuine CONQUEST output captured during the
independent interface audit on 2026-10-03. Eight Si atoms, cubic 5.43 Angstrom,
2x2x2 MP mesh, PBEsol (-116133), DZP ions, 40 Ha integration grid, Fermi-Dirac
kT=0.01 Ha, SCF tolerance 1e-7, full stress, one MPI rank.

Executable SHA256:
b4fdc8d6c34f85efaf583c6d3c1f217ac1fbfcf2d3989f3ec2ceef243e1e7e2c
The executable predates the checkout used for source inspection; no exact
source-revision claim is made. These are format/lifecycle fixtures, not
reference energies for a converged materials benchmark.

h2o-relax-*: genuine CONQUEST 1.6 output (macOS arm64 build, LibXC 7.0.0) of a
water molecule relaxed by CONQUEST's own SQNM optimiser (AtomMove.TypeOfRun
sqnm), PBE, SZP ion files, 80 Ha grid, 2026-10-05. "main"/"ase" are
Conquest_out and Conquest_out_ase; coord_next.dat is the final structure. The
"unconverged" set is the same run limited to AtomMove.NumSteps 1.

ch3oh-ase.out: genuine Conquest_out_ase of CONQUEST 1.6 (same build), static
run on 4 MPI ranks, 2026-10-06. Rattled methanol with the atoms in the order
H C H O H H (species interleaved) and placed across two cell faces (scaled
coordinates below 0 and above 1). The forces of the six atoms differ by more
than 1 eV/A from each other and agree with central finite differences of the
energy within 0.006 eV/A, atom by atom; 1, 2 and 4 ranks give identical tables.

si-ordern-mixedl-*: genuine Conquest_out and Conquest_out_ase of CONQUEST 1.6
(v1.6-1-g0fb0a448, macOS arm64 build, executable SHA256
413dae48303ee5d1e1b89fc0e9a06ea9e08689e0212c67966afc0d6a2edd7da5), one MPI
rank, 2026-10-15. Eight Si atoms, cubic 5.43 Angstrom, the Si.ion of the
CONQUEST testsuite test_002_bulk_Si_1proc_OrderN (SZ, PBE), 50 Ha grid,
DM.SolutionMethod ordern, DM.L_range 16 a0, minE.MixedLSelfConsistent T,
written by this package's calculator. In this mode CONQUEST prints no SCF
message; the convergence line is "lateDM: reached residual". Harris-Foulkes
energy -33.560472917 Ha (test_002's Conquest_out.ref: -33.569389506 Ha with
its own, different settings).

si-nscf-pdos-*: genuine Conquest_out and Conquest_out_ase of CONQUEST 1.6
(same build as si-ordern-mixedl-*), one MPI rank, 2026-10-15. The same Si8
cell and Si.ion, 50 Ha grid, diagonalisation: a self-consistent 2x2x2 run
with IO.DumpChargeDensity T, then this run from its chden.001 with
minE.SelfConsistent F, General.LoadRho T, IO.write_proj_DOS T and a 4x4x4
mesh. A static run that writes a projected DOS or wavefunctions computes no
forces (control.f90), so neither file has a force table.

si-md-*: genuine Conquest_out, Conquest_out_ase and coord_next.dat of
CONQUEST 1.6 (same build as si-ordern-mixedl-*), one MPI rank, 2026-10-15.
CONQUEST's own molecular dynamics (AtomMove.TypeOfRun md, MD.Ensemble nve,
AtomMove.Timestep 1 fs, AtomMove.NumSteps 4, AtomMove.IonTemperature 300 K)
of the Si8 cell with the test_002 Si.ion, rattled by ase rattle(0.05, seed=7),
diagonalisation, 2x2x2 mesh, 50 Ha grid. The run prints no convergence
message. Conquest_out_ase holds the record of the last step only, and a
static calculation on coord_next.dat gave the same energy (to 1e-8 eV) and
forces (to 0.003 eV/A): the file is the structure of the final results.
