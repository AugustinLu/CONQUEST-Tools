"""Forces and stress of a real run against differences of its energies.

Needs CONQUEST: set ``CONQUEST_TOOLS_RUN_ENGINE=1`` and give its command in the
``[conquest]`` section of the ASE configuration. Thirteen runs of eight atoms,
about a minute on four processes.

The energy differences know nothing of the signs, units and order in which
CONQUEST prints forces and stress, so this checks how they are read. Shear
stress is left out: standard CONQUEST refuses the sheared cells it would need.

Tolerances: with CONQUEST 1.6 and these settings the largest differences were
0.0011 eV/A and 0.07 GPa, on forces of 0.9 to 1.7 eV/A and stresses of 6 to
9 GPa. A trial at a cutoff of 150 Ha gave no better agreement. The limits are
three to five times those differences.
"""
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.units import GPa

SI_ION = Path(__file__).resolve().parent / 'test_si_cubic' / 'Si.ion'
ATOM = 1


@pytest.fixture
def silicon():
    """Si with three different cell lengths and one atom off its site."""
    atoms = bulk('Si', a=5.43, cubic=True)
    atoms.set_cell(atoms.cell * np.array([1.02, 1.0, 0.985])[:, None], scale_atoms=True)
    atoms.positions[ATOM] += (0.10, -0.06, 0.04)
    return atoms


@pytest.fixture
def run(conquest_factory, tmp_path):
    def run(atoms, name):
        atoms = atoms.copy()
        atoms.calc = conquest_factory.calc(
            directory=tmp_path / name, xc='PBE', grid_cutoff=80, kpts=(2, 2, 2),
            scf_tolerance=1e-9, basis={'Si': {'file': str(SI_ION)}})
        # The forces are the derivative of the free energy, not of E(0 K).
        return atoms, atoms.get_potential_energy(force_consistent=True)
    return run


def test_forces_and_stress_are_derivatives_of_the_energy(run, silicon):
    reference, _ = run(silicon, 'reference')
    forces, stress = reference.get_forces()[ATOM], reference.get_stress()[:3]
    assert np.abs(forces).min() > 0.5 and np.abs(stress).min() > 3 * GPa

    for axis, label in enumerate('xyz'):
        step, energies = 0.01, []
        for sign in (1, -1):
            moved = silicon.copy()
            moved.positions[ATOM, axis] += sign * step
            energies.append(run(moved, f'move_{label}{sign}')[1])
        assert forces[axis] == pytest.approx(
            -(energies[0] - energies[1]) / (2 * step), abs=0.005), label

        step, energies = 0.004, []
        for sign in (1, -1):
            strained = silicon.copy()
            scale = np.ones(3)
            scale[axis] += sign * step
            strained.set_cell(strained.cell * scale[:, None], scale_atoms=True)
            energies.append(run(strained, f'strain_{label}{sign}')[1])
        derivative = (energies[0] - energies[1]) / (2 * step) / silicon.get_volume()
        assert stress[axis] / GPa == pytest.approx(derivative / GPa, abs=0.2), label
