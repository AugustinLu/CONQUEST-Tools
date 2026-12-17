=============
Documentation
=============

In the order to read it. Each step says what it needs.

.. list-table::
   :header-rows: 1
   :widths: 5 45 25 25

   * -
     - Page
     - For
     - Needs
   * - 1
     - `Installation <../README.rst#installation>`_
     - everyone
     - Python 3.10 or newer
   * - 2
     - `GUI and viewers <gui_and_viewers.rst>`_: prepare and follow a run; DOS,
       bands, basis sets, averaged potentials; input checker and converter
     - using the windows and commands
     - a CONQUEST run, or ``examples/data``
   * - 3
     - `Tour notebook <../examples/conquest_tools_tour.ipynb>`_ and the
       `seven scripts <../examples/README.md>`_ it is made of: input and
       structure, results, ion files, bands, PDOS, LDOS, potentials
     - reading results from Python
     - nothing more: the data is in the repository
   * - 4
     - `ASE calculator <ase_calculator.rst>`_: configuration, input, relaxation,
       MD, results
     - running CONQUEST from Python
     - a CONQUEST executable and its ion files
   * - 5
     - `Hybrid relaxation <advanced/hybrid_relax/README.rst>`_: two notebooks,
       with conjugate gradients, then with SQNM
     - faster relaxations (advanced)
     - step 4, PyTorch, SevenNet, vc-sqnm

Reference:

* `CONQUEST 1.6 <conquest_1_6.md>`_: which of its new inputs and outputs the
  tools know.
* `Changelog <../CHANGELOG.rst>`_.
