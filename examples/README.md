# Examples

Short scripts that use `conquest_tools` without the GUI, and a notebook,
`conquest_tools_tour.ipynb`, that walks through the same steps. They read the
files of finished CONQUEST runs; none of them runs CONQUEST.

Each script takes a calculation directory (an `.ion` file for 03) and `-o`
for the file it writes: a figure, or for 01 the copy of the coordinates
(`coords_copy.dat`). Without arguments it uses the data below and writes into
the current directory. A run the script cannot use (a k-point path where a
mesh is needed, no wavefunction files, a missing file) stops with a message
saying what is missing. 04 and 05 handle spin-polarised runs (`--spin` in
04; spin down below the axis in 05).

| Script | Shows |
| --- | --- |
| `01_input_and_structure.py` | `Conquest_input` keywords, the structure as ASE `Atoms`, writing it back in CONQUEST's format |
| `02_run_output.py` | whether the run finished, its energies, the SCF convergence |
| `03_ion_file.py` | basis set and pseudopotential summary, the PAOs |
| `04_band_structure.py` | band structure coloured by s, p or d character |
| `05_pdos.py` | DOS by angular momentum from the wavefunction coefficients |
| `06_ldos_profile.py` | local DOS across a slab, local band edges, DOS of a slice |
| `07_averaged_potential.py` | planar-averaged potential and density, vacuum level |

```bash
python examples/05_pdos.py                       # the example slab
python examples/05_pdos.py path/to/run -o mine.png --sigma 0.05
```

`tests/test_examples.py` runs every script and every cell of the notebook and
checks the main numbers they print, so they follow the API as it changes.

## Data

`data/si001_slab` is a genuine run of CONQUEST 1.6 (`v1.6-11-g9f915f38`,
macOS arm64, one MPI rank, 9 s, 2026-11-17): a 12-layer Si(001) slab with
bare (1x1) surfaces and about 14 A of vacuum, PBE, the SZP `Si.ion` of the
test suite, 80 Ha grid, 4x4x1 Monkhorst-Pack mesh, order-0
Methfessel-Paxton (Gaussian) smearing of 0.002 Ha (`Diag.SmearingType 1`). It wrote the wavefunction coefficients between -0.25 and +0.10 Ha
of the Fermi level (`IO.outputWF T`, `IO.write_proj_DOS T`, ASCII) and the
planar-averaged potential (`SC.OutputAveragePotential T`). The mesh and the
window are kept small so the directory stays at 2.3 MB; they are fine for
showing the tools, not for converged numbers. Only the files the examples
read are kept; `Conquest_input` regenerates the rest.

Script 04 and section 4 of the notebook use `tests/test_si_cubic`, the
8-atom silicon cell along Gamma-X-M-Gamma-R that the band-structure tests use
(see its `README.md`). It was run self-consistently on the path and wrote
coefficients only within 0.06 Ha of the Fermi level, so only a narrow strip
of bands is coloured; it shows the tools, not a publishable band structure.
