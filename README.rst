==============
CONQUEST-tools
==============

**Version 0.99.1 — released December 20, 2026.**

Tools for `CONQUEST <https://github.com/OrderN/CONQUEST-release>`_, the
large-scale and linear-scaling DFT code: a graphical interface to prepare, run
and follow calculations, viewers for their results, and a calculator that
drives CONQUEST from Python through ASE.

.. image:: https://raw.githubusercontent.com/AugustinLu/CONQUEST-Tools/main/docs/images/conquest_gui.png
   :alt: Main window: input files, 3D structure, parameters, and the convergence of a phenol relaxation
   :width: 100%

Tested on Ubuntu 24.04, macOS and Windows 11. CONQUEST runs on Linux and macOS
only, so on Windows the GUI reads and shows calculations but cannot start them.

Installation
============

CONQUEST-tools needs Python 3.10 or newer. Install it with pip, preferably in
a virtual environment:

.. code-block:: bash

    pip install conquest-tools

This installs the GUI, the viewers, the command-line tools and the ASE
calculator. CONQUEST itself is installed separately; see its
`documentation <https://conquest.readthedocs.io>`_.

The examples and tests are in the repository, not in the installed package. To
have them too, install from a copy of it:

.. code-block:: bash

    git clone https://github.com/AugustinLu/CONQUEST-Tools.git
    cd CONQUEST-Tools
    pip install .

Without the GUI
---------------

The GUI needs PySide6 (Qt), which is distributed only as binaries for recent
systems. On an older system, typically a cluster, the installation can stop
with ``No matching distribution found for PySide6``, or install a PySide6 that
does not start. The ASE calculator, the input checker and the structure
converter do not need it, and can be installed on their own:

.. code-block:: bash

    pip install --no-deps conquest-tools
    pip install --prefer-binary ase

``--prefer-binary`` keeps pip from compiling NumPy and SciPy with an old system
compiler. pip may later remark that ``conquest-tools requires PySide6, which
is not installed``; that is expected. The GUI and viewer commands are still
created and explain what is missing when run. To add the graphical
dependencies afterwards:

.. code-block:: bash

    pip install PySide6 pyqtgraph py3Dmol matplotlib psutil pyarrow

``pyarrow`` is only there for speed: the band structure and PDOS viewers open
a run with wavefunction files about twice as fast with it, and read the same
numbers without it.

Tested on CentOS 7 and Ubuntu 20.04 from a copy of the repository (``pip
install --no-deps .``): the calculator installs and works on both, while the
GUI could not be started on either.

First steps
===========

**Look at a finished calculation.** A small one is in the repository; from a
copy of it:

.. code-block:: bash

    conquest-gui                             # then open examples/data/si001_slab/Conquest_input
    conquest-pdos examples/data/si001_slab
    conquest-bands tests/test_si_cubic

Each viewer also opens from a button of the main window.

==============================  ===============================================
Command                         Purpose
==============================  ===============================================
``conquest-gui``                Prepare, view, run and monitor a calculation
``conquest-pdos``               Total, species, orbital and atom-resolved DOS
``conquest-ldos``               Local DOS profile along a lattice-plane normal
``conquest-bands``              Projected ("fat") band structure with DOS
``conquest-basis``              PAOs, projectors and potentials of a ``.ion``
``conquest-potential``          Planar-averaged potential and density
``conquest-input-check``        Check the keywords of a ``Conquest_input``
``conquest-structure-convert``  Write a structure with a cell as ``coords.dat``
==============================  ===============================================

`docs/gui_and_viewers.rst <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/docs/gui_and_viewers.rst>`_ describes each of them,
the output CONQUEST has to write for them, and the configuration of the GUI.

**Run CONQUEST from Python**, with any ASE release from 3.23 on:

.. code-block:: python

    from ase.build import bulk
    from conquest_tools import ConquestCalculator, ConquestProfile

    profile = ConquestProfile(
        command='mpirun -np 4 /path/to/Conquest',
        pseudo_path='/path/to/ions/PBEsol',
    )
    atoms = bulk('Si', cubic=True)
    atoms.calc = ConquestCalculator(
        profile=profile, directory='silicon', xc='PBESOL',
        grid_cutoff=100, kpts=(2, 2, 2),
        basis={'Si': {'file': 'Si.ion'}},
    )
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    stress = atoms.get_stress()

The calculator also drives ASE's optimisers, dynamics, NEB and phonons, runs
CONQUEST's own relaxations and MD, and generates basis sets:
`docs/ase_calculator.rst <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/docs/ase_calculator.rst>`_.

Tutorials and documentation
===========================

`docs/README.rst <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/docs/README.rst>`_ lists everything in the order to read it.
In short:

* `examples/ <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/examples/README.md>`_: seven short scripts and a notebook,
  ``conquest_tools_tour.ipynb``, that read a finished run from Python. They
  need neither CONQUEST nor the GUI.
* `docs/advanced/hybrid_relax <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/docs/advanced/hybrid_relax/README.rst>`_:
  relaxations several times faster, pre-relaxed with the SevenNet
  machine-learned potential (needs CONQUEST, PyTorch and SevenNet).
* `CHANGELOG.rst <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/CHANGELOG.rst>`_: what changed in each version.

Development and tests
=====================

Install the package with its test and optional symmetry dependencies:

.. code-block:: bash

    python -m pip install -e '.[test,symmetry]'
    python -m pytest tests -q

No test runs CONQUEST unless asked to. With CONQUEST in the ``[conquest]``
section of the ASE configuration, this compares the forces and stress of a real
run with differences of its energies, in about a minute on four processes:

.. code-block:: bash

    CONQUEST_TOOLS_RUN_ENGINE=1 python -m pytest tests/test_engine_derivatives.py -q

GitHub Actions runs the full test suite on Ubuntu 24.04 with Python 3.10, 3.13
and 3.15 for every push and pull request, and once more on Python 3.10 with
every dependency at the oldest version ``pyproject.toml`` allows. The GUI tests
run under a virtual display. The calculator is also installed on its own,
without any graphical dependency, and tested against ASE 3.23, the current ASE
release and the ASE development branch.
On Windows and macOS it opens two of the viewers and runs the tests of the
readers, the physics, the commands and the LDOS panel, but not those of the
main window. A separate job builds the wheel and source distribution and checks
their package metadata. Test reports are available as workflow artifacts for
seven days. The workflow can also be started manually from the repository's
Actions tab.

On a Linux machine without a display, install the Qt display libraries and
Xvfb, then run:

.. code-block:: bash

    xvfb-run -a python -m pytest tests -q

`AGENTS.md <https://github.com/AugustinLu/CONQUEST-Tools/blob/main/AGENTS.md>`_ gives the layout and the conventions of the code, for
AI agents and for people.

Authors and licence
===================

CONQUEST-tools is written by Augustin Lu. The ASE interface to CONQUEST was written by J. Kane Shenton, Jack Baker,
J. Poulton, Zamaan Raza and Lionel A. Truflandier, and developed by
L. A. Truflandier as the
`ASE-CONQUEST fork <https://gitlab.com/lionelalexandre/ase-Conquest>`_.
The calculator here is a 2026 rewrite of their work.

CONQUEST-tools is distributed under the MIT licence (``LICENSE``), except the
files derived from the ASE-CONQUEST fork, which carry the licence of ASE, the
GNU Lesser General Public License version 2.1 or later
(``LICENSES/LGPL-2.1-or-later.txt``): ``conquest_tools/calculator.py``,
``conquest_tools/io/ase_io.py``, ``tests/test_ase_calculator.py`` and
``tests/test_ase_io.py``. Each of them says so in its first lines.

The ``Si.ion`` files in ``tests/`` and ``examples/`` come from the test suite
of CONQUEST, Copyright (c) 2019 Order N: CONQUEST linear scaling DFT, under the
MIT licence (``LICENSES/CONQUEST-MIT.txt``).
