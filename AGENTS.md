# AGENTS.md

Instructions for AI coding agents, and a short guide for human contributors.

## What this is

Python tools for the DFT code [CONQUEST](https://github.com/OrderN/CONQUEST-release):
an ASE calculator, readers for its files, a Qt GUI and viewers. Python 3.10+,
ASE 3.23+.

| Path | Contents | Licence |
| --- | --- | --- |
| `conquest_tools/` | readers, physics, ASE calculator. No Qt, no GUI import | MIT |
| `conquest_tools/calculator.py`, `conquest_tools/io/ase_io.py` | derived from an ASE fork | LGPL-2.1-or-later |
| `conquest_gui/` | windows, plots, console commands | MIT |
| `tests/` | pytest suite; genuine CONQUEST outputs as data | MIT, except `test_ase_calculator.py` and `test_ase_io.py` (LGPL) |
| `examples/`, `docs/` | scripts, tour notebook, manual, advanced tutorials | MIT |

Where to look first:

- `conquest_tools/io/input.py`: `Conquest_input`, keyword spelling, species labels
- `conquest_tools/io/structure.py`: coordinates, cells, trajectories
- `conquest_tools/io/out.py`: `Conquest_out`, run state, SCF and relaxation series
- `conquest_tools/io/bands.py`, `io/pdos.py`, `io/potential.py`, `ldos.py`: results
- `conquest_tools/input_schema.py`, `default_inputs.json`: known keywords and defaults
- `conquest_gui/gui.py`: the main window; its parts are in `structure_view.py`,
  `monitor_plots.py`, `run_thread.py`, `parameters.py`, `config.py`
- `conquest_gui/_launch.py`: entry points of the graphical commands

## Commands

Run everything from the repository root.

```bash
python -m pip install -e '.[test,symmetry]'
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg python -m pytest tests -q
python -m pytest tests/test_bands_parser.py -q        # one file
ruff check conquest_tools conquest_gui tests --select F
```

Check the exit code of pytest, not only its last line. On Linux without a
display, `xvfb-run -a python -m pytest tests -q` is what CI does. No test runs
CONQUEST unless `CONQUEST_TOOLS_RUN_ENGINE=1` is set; after a change to how
forces or stress are read, run `tests/test_engine_derivatives.py` with it. If you change a window,
open it and look at it: most of its defects are visible and not tested.

## Rules

1. **Licence boundary.** Never move code between the LGPL files and the MIT
   ones, in either direction. LGPL files may import MIT modules; share that way.
2. **`conquest_tools` never imports `conquest_gui` or Qt**, and the calculator
   imports only ASE and NumPy: clusters install it with `--no-deps`. CI checks it.
3. **Follow CONQUEST, not intuition.** Check a file format, unit or default in
   CONQUEST's source or in a genuine output before you write a reader. Never
   invent a fixture that claims to be CONQUEST output.
4. **Every correction comes with a test** that fails without it.
5. **No private information** in code, tests, data, notebook outputs or
   pictures: no home directories, host names, e-mail addresses, credentials or
   links to private repositories. `tests/test_repository.py` catches the
   common ones; it does not read the text inside pictures, so look at those.
6. **No speculative code**: no compatibility layers, options or helpers without
   a caller. Reuse the shared readers instead of parsing a file again.
7. Let errors surface. A reader raises on a missing or malformed file with a
   message that names it; the windows turn that into a dialog.
8. Commits carry the identity git is configured with. Do not set another one,
   and do not push, tag or release unless asked.

## Conventions that are easy to get wrong

- **Keywords**: CONQUEST ignores case and the characters `.`, `_` and `-`, and
  uses the *first* occurrence of a repeated keyword or block. Look keywords up
  through the object `parse_conquest_input` returns, never by string comparison.
- **Units**: CONQUEST writes Hartree and Bohr. Readers of raw files keep them
  and say so; ASE-facing functions and the band, DOS and LDOS modules
  give eV and Angstrom. Constants come from `conquest_tools/units.py` only.
- **Spin**: a non-spin-polarised DOS counts both spins (two states per band),
  as PostProcessCQ does. A spin-polarised one counts each channel separately.
- **`IO.Coordinates`** has no default in CONQUEST. `coords.dat` is only the name
  these tools try when the input gives none.
- **Lengths** in a coordinate file are in `General.DistanceUnits`, but always in
  Bohr in `coord_next.dat`. Read a file with the input of its run.
- **Relaxations**: results belong to `coord_next.dat`, not to `IO.Coordinates`.
- **PAOs** are stored as `R(r)/r**l` in `.ion` files.
- **k-point paths** do not sample the Brillouin zone: never make a DOS from one.
- Standard CONQUEST takes orthorhombic cells only.

## Documentation and versions

- User documentation is in `docs/`, listed in learning order in
  `docs/README.rst`; `README.rst` is only the entry page. Update the page of
  what you change.
- Add user-visible changes to the top of `CHANGELOG.rst`.
- The version lives in `conquest_tools/_version.py`; the "Version ... released"
  line of `README.rst` must match it (tested).
- Write plainly, in British spelling, and state only what was checked.
