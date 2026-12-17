# CONQUEST 1.6 compatibility

CONQUEST-tools was checked against `OrderN/CONQUEST-release` branch
`release-1.6` at commit `c51d923b` (11 September 2026), using v1.5 as the
comparison point.

## User-visible changes covered

| CONQUEST 1.6 change | Support in CONQUEST-tools |
|---|---|
| DFT+U (`DM.DFTplusU`, `DM.WriteOccMat`, `%block DFTplusU`) | Recognized, parsed into projector fields, displayed without being confused with a species block, and checked for row shape, numeric types, species references, duplicate species, valid quantum-number ranges, required enable flag/block, and PAO basis use. |
| Integer occupations and gap handling (`Diag.IntegerOccs`, `Diag.AdjustEf`) | Included with the 1.6 defaults (`F` and `T`) and accepted by the input checker. |
| Occupancies appended to `eigenvalues.dat` | Parsed into `BandStructure.occupations`; v1.5 two-column eigenvalue rows remain supported and produce `NaN` occupancies. |
| Revised DOS/pDOS generation | The removed `IO.writeDOS` flag is diagnosed. `IO.write_proj_DOS` and the complete live PostProcessCQ `Process.*` vocabulary are recognized. |
| Expanded DOS ranges (`Process.ExpandRange`) | Recognized by the checker. |
| Rotated pDOS | All 1.6 scalar inputs and blocks for axes, Euler angles, neighbour-derived axes, and axis-angle rotations are recognized. Existing pDOS plots identify rotated local-axis data. |
| Removed `IO.AtomCoordsXYZ` | Removed from defaults and reported with the 1.6 behavior (`Conquest_out` coordinates now follow `General.DistanceUnits`). |
| Coordinate output unit fix and wider cell format | Existing output readers do not rely on the old fixed-width coordinate layout. |

The keyword checker distinguishes scalar keywords, literal blocks, species
blocks declared by `ChemicalSpeciesLabel`, and dynamic cDFT atom-list blocks.
This matters because CONQUEST block names can be bare words as well as dotted
labels.

## DFT+U input

The feature was called LDA+U in the first development commit, but the released
1.6 interface and documentation consistently use **DFT+U**:

```text
DM.DFTplusU T
DM.WriteOccMat T

# species, n, l, zeta, U (Hartree)
%block DFTplusU
1 3 2 1 0.0772
%endblock
```

CONQUEST 1.6 supports PAO projectors, not blips. It stores one projector
definition per species; `zeta=1` denotes the largest-radius zeta for PAOs made
with equal energies and is the upstream recommendation, though other valid
positive zeta indices are accepted by the tools.

## Keyword source of truth

`conquest_tools/default_inputs.json` contains defaults printed by CONQUEST.
Conditional executable inputs, PostProcessCQ inputs, literal blocks, and
removed inputs live in `conquest_tools/input_schema.py`. Keeping these concepts
separate avoids inventing defaults for values such as DOS limits whose defaults
depend on the selected post-processing job.
