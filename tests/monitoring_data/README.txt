Monitoring excerpts from runs of the CONQUEST tutorials:

rocksalt-bands.out: cq_example_rocksalt_bands/Conquest_out
  static, IO.Iprint 2, minE.SelfConsistent F.
rocksalt-scf.out: cq_example_rocksalt_bands/Conquest_out_scf
  static, IO.Iprint 2, minE.SelfConsistent T.
rocksalt-cell.out: cq_example_rocksalt_optcell_cq/Conquest_out
  cg, IO.Iprint 2, three structured stress/enthalpy records.
phenol-sqnm.out: cq_example_phenol_optpos/Conquest_out
  sqnm, IO.Iprint 2, six structured force/energy records.
silicon-lbfgs.out: relaxation of an eight-atom silicon cell (not a tutorial run)
  lbfgs, IO.Iprint 2, sixteen force/energy records, without units.
silicon-pulay.out: complete output of a relaxation of eight displaced silicon
  atoms (CONQUEST 1.6-1-g0fb0a448, pulay, IO.Iprint 1): CONQUEST runs sqnm.

These are verbatim selected lines, including scalar energies and forces that
must not duplicate the structured geometry records. The existing
ase_calculator_data/h2o-relax-main.out supplies the 15-step CG regression.
Print-level-3 samples in the tests follow SelfCon_module.f90's output formats;
they are constructed samples, not claims of a new simulation run.
