Hybrid SevenNet + CONQUEST relaxation
=====================================

.. note::

   **Advanced tutorial.** These notebooks need packages that CONQUEST-tools
   does not install: `SevenNet <https://github.com/MDIL-SNU/SevenNet>`_ with
   PyTorch, and `vc-sqnm <https://github.com/moritzgubler/vc-sqnm>`_ for the
   SQNM notebook. See `Installation`_. The first code cell of each notebook
   checks them and stops, with the install commands, if one is missing.

Two notebooks that relax a structure faster by letting a machine-learned
potential, SevenNet, do most of the work before
`CONQUEST <https://github.com/OrderN/CONQUEST-release>`_ finishes the
relaxation with DFT. Both codes are ASE calculators (see
`../../ase_calculator.rst <../../ase_calculator.rst>`_), so the switch is one
line: ``atoms.calc = ...``.

::

   rough start ──SevenNet (s)──▶ near the minimum ──CONQUEST (a few DFT steps)──▶ DFT minimum

SevenNet's minimum is not CONQUEST's: it was trained on plane-wave PBE, not on
CONQUEST with a given basis set. So SevenNet only pre-relaxes, to 0.05 eV/Å,
and the result is always a CONQUEST result.

.. list-table::
   :header-rows: 1

   * - Notebook
     - Optimiser
     - Routes
     - Run time
   * - `01_hybrid_relax_cg <01_hybrid_relax_cg.ipynb>`_
     - conjugate gradients: CONQUEST's own CG (``OptCellMethod 2``) and ASE's
       ``SciPyFminCG`` with ``FrechetCellFilter``
     - 5, atoms and cell
     - 1.5 min
   * - `02_hybrid_relax_sqnm <02_hybrid_relax_sqnm.ipynb>`_
     - SQNM: CONQUEST's own SQNM and the vc-sqnm package, including
       variable-cell SQNM
     - 8, atoms only and atoms + cell
     - 2 min

The example is diamond Si (8 atoms, SZP basis, 50 Ha grid, 2×2×2 k-points,
PBE), started from a cell compressed by 2% with atoms rattled by 0.1 Å.
Targets: max force 5e-4 Ha/bohr (0.0257 eV/Å) and max stress 0.1 GPa. Each
route is one cell that only needs the setup cells, so it can be copied into
your own work.

Results
-------

Apple M5 Pro, CONQUEST on 4 MPI ranks, SevenNet ``7net-0`` on the CPU. The
speedup compares each hybrid with the DFT-only route that has the same
finisher. "SCF solutions" is the DFT work: one per CONQUEST launch when ASE
drives, one per geometry step when CONQUEST relaxes the structure itself.

.. list-table::
   :header-rows: 1

   * - Route
     - Time
     - SCF solutions
     - Speedup
   * - CONQUEST CG (``OptCellMethod 2``)
     - 35.7 s
     - 47
     -
   * - SevenNet → CONQUEST CG
     - 6.1 s
     - 9
     - **×5.9**
   * - ASE CG on CONQUEST
     - 24.4 s
     - 17
     -
   * - SevenNet → ASE CG on CONQUEST
     - 7.1 s
     - 5
     - **×3.4**
   * - CONQUEST SQNM atoms + CG cell
     - 27.4 s
     - 27
     -
   * - SevenNet vc-SQNM → CONQUEST SQNM atoms + CG cell
     - 9.0 s
     - 12
     - **×3.1**
   * - vc-SQNM on CONQUEST
     - 21.2 s
     - 14
     -
   * - SevenNet vc-SQNM → vc-SQNM on CONQUEST
     - 8.1 s
     - 6
     - **×2.6**

SevenNet takes 0.4–0.7 s of each hybrid. All DFT-finished routes reach
a = 5.583–5.586 Å with energies within 0.3 meV/atom; SevenNet alone stops at
a = 5.463 Å, 2% short. The fixed-cell SQNM results are in notebook 02.

**When it does not help.** The gain comes from the DFT steps SevenNet removes,
so it needs a start far from the minimum. On a 12-atom ferroelectric HfO₂ cell
(12 MPI ranks) the same workflow gave ×3.4 from a 2%-compressed start, but
×0.86 (slower) from a start close to CONQUEST's volume, because SevenNet's
equilibrium volume there is 2.3% smaller than CONQUEST's and CONQUEST then had
to bring the cell back.

Installation
------------

1. **CONQUEST** 1.6 or later, built with ``bin/Conquest`` and
   ``bin/MakeIonFiles`` (see the
   `CONQUEST documentation <https://conquest.readthedocs.io/>`_).
2. **CONQUEST-tools**, from the root of this repository: ``pip install .``
3. **PyTorch**, the build for your hardware (CPU, CUDA version or Apple):
   `pytorch.org/get-started/locally <https://pytorch.org/get-started/locally/>`_.
4. **SevenNet and vc-sqnm**, after PyTorch, from this folder:

   .. code-block:: bash

      pip install -r requirements-hybrid.txt

   vc-sqnm is not on PyPI and is installed from GitHub at a fixed commit; it
   imports as ``sqnm``. Do not ``pip install sqnm``: the PyPI package with
   that name is an unrelated project. The notebooks never install anything
   themselves.

5. **Tell the notebooks where CONQUEST is**, either by editing the "edit for
   your machine" cell or by setting environment variables before starting
   Jupyter:

   .. code-block:: bash

      export CQ_ROOT=~/CONQUEST-release   # contains bin/ and pseudo-and-pao/
      export CQ_MPIRUN=mpirun             # the mpirun of the MPI library CONQUEST was built with
      export CQ_NPROC=4                   # MPI ranks
      jupyter lab

The notebooks were run with Python 3.13, ASE 3.29.0, CONQUEST-tools 0.13.4 (a
development version before 0.99.0),
PyTorch 2.14.1, SevenNet 0.13.0, vc-sqnm at commit ``4241692`` and CONQUEST
develop (v1.6-1-g0fb0a448). Each writes its CONQUEST calculations to
``cq_runs_cg/`` or ``cq_runs_sqnm/``, which git ignores.

Using it on your own system
---------------------------

Replace the start structure by yours (standard CONQUEST needs an orthorhombic
cell), set the DFT keywords in ``DFT``, and keep the hand-over ``ML_FMAX``
around 0.05 eV/Å. The SevenNet step can change the structure qualitatively
(another phase, a broken symmetry): compare its result with the start before
handing it to CONQUEST. To try a larger model, use
``SevenNetCalculator('7net-omni', modal='mpa')`` in place of ``7net-0``.

References
----------

- SevenNet: Park *et al.*,
  `J. Chem. Theory Comput. 20, 4857 (2024) <https://doi.org/10.1021/acs.jctc.4c00190>`_.
- SQNM: Schaefer, Mohr, Amsler and Goedecker,
  `J. Chem. Phys. 142, 034112 (2015) <https://doi.org/10.1063/1.4905665>`_.
- Variable-cell SQNM: Gubler, Krummenacher, Huber and Goedecker,
  `arXiv:2206.07339 <https://arxiv.org/abs/2206.07339>`_.
