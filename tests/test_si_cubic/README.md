# Test system: 8-atom conventional cubic silicon

A minimal, fast band-structure calculation used to exercise the projected
band-structure parser and viewer end to end.  The outputs in this directory are
committed, so the tests run without a CONQUEST binary.

## The system

An 8-atom conventional cubic silicon cell (a = 10.36 Bohr), which respects
standard CONQUEST's orthorhombic-cell requirement.  `Si.ion` is the SZP basis
from the CONQUEST test suite: 9 PAOs per atom (1 s + 3 p + 5 d), so the basis
has 72 functions and every angular momentum is available for projection.

## The k-path

Four lines through the simple-cubic Brillouin zone with 5 points each.  CONQUEST
drops the duplicated corner points, so 20 requested points become 17:

    Gamma (0, 0, 0) -> X (1/2, 0, 0) -> M (1/2, 1/2, 0) -> Gamma -> R (1/2, 1/2, 1/2)

## Regenerating the outputs

The committed outputs were produced by running CONQUEST in this directory:

    OMP_NUM_THREADS=1 Conquest

That takes a few seconds on a laptop and writes `eigenvalues.dat`,
`Process0000001WF.dat` and `ProcessSij0000001WF.dat`.

The flags that matter for the viewer are:

| Flag | Why |
| --- | --- |
| `IO.outputWF T` | writes the eigenvector coefficients |
| `IO.write_proj_DOS T` | additionally writes the overlap-scaled coefficients |
| `IO.MatrixFile.BinaryFormat F` | writes them as ASCII, which the parser reads |
| `IO.WFRangeRelative T` | the window below is relative to the Fermi level |
| `IO.min_wf_E` / `IO.max_wf_E` | +/- 0.06 Ha, kept narrow so the files stay small |
| `Diag.KspaceLines T` | k-points along lines rather than a Monkhorst-Pack mesh |

Widening the energy window increases the file size roughly linearly with the
number of bands it admits.

## Origin of `Si.ion`

It is the unmodified `testsuite/test_001_bulk_Si_1proc_Diag/Si.ion` of
[CONQUEST](https://github.com/OrderN/CONQUEST-release), Copyright (c) 2019
Order N: CONQUEST linear scaling DFT, under the MIT licence, whose text is in
`LICENSES/CONQUEST-MIT.txt` at the root of this repository.

## What is not here

`chden.NNN` and the SCF charge density are not committed.  For a production band
structure you would run non-self-consistently from a converged density
(`minE.SelfConsistent F`, `General.LoadRho T`); this deck runs self-consistently
on the k-point path instead, which is wrong for publication but fine as a
parser fixture.
