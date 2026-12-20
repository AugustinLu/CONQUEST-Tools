# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Derived from ase/test/calculator/conquest/test_conquest.py of a CONQUEST-enabled copy of
# ASE 3.29, and modified since. ASE is distributed under the LGPL; see
# LICENSES/LGPL-2.1-or-later.txt. The rest of CONQUEST-tools is MIT.
"""Normal ASE lifecycle, configuration, provenance, and failure regressions.

The CONQUEST tests were started by Lionel A. Truflandier in the ASE-CONQUEST
fork (https://gitlab.com/lionelalexandre/ase-Conquest), for the interface of
J. Kane Shenton, Jack Baker, J. Poulton, Zamaan Raza and L. A. Truflandier.
"""

import re
import shlex
import sys
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest

from ase.build import bulk
from ase.calculators.calculator import (
    CalculationFailed,
    PropertyNotImplementedError,
    ReadError,
)
from ase.config import Config
from ase.units import Bohr, GPa, Hartree

from conquest_tools import Conquest, ConquestProfile
from conquest_tools.io import read_conquest

DATA = Path(__file__).parent / 'ase_calculator_data'
ION = """Hamann
4.0 Valence
0 0 0 population
Radii: 7.0
"""


@pytest.fixture
def library(tmp_path):
    root = tmp_path / 'ions'
    root.mkdir()
    (root / 'Si.ion').write_text(ION)
    return root


@pytest.mark.parametrize(
    'text,version',
    [
        ('CONQUEST release 1.5.0', '1.5.0'),
        ('CONQUEST version 1.4.2', '1.4.2'),
        ('CONQUEST release 2.0-beta', '2.0-beta'),
        (
            'Version comment: Git Branch: develop; tag, hash: v1.6-1-g0fb0a448',
            '1.6-1-g0fb0a448',
        ),
    ],
)
def test_version(text, version):
    assert ConquestProfile.parse_version(text) == version


def test_unknown_version_is_not_invented():
    with pytest.raises(ReadError):
        ConquestProfile.parse_version('CONQUEST\nConcurrent DFT\n')


def test_version_probe_never_executes_engine(tmp_path, monkeypatch):
    # CONQUEST has no version flag; running it would start Conquest_input.
    marker = tmp_path / 'executed'
    script = tmp_path / 'engine.sh'
    script.write_text(f'#!/bin/sh\ntouch {marker}\n')
    script.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    assert ConquestProfile(command=str(script)).version() is None
    assert not marker.exists()


def test_no_default_time_limit():
    assert ConquestProfile().timeout is None
    assert ConquestProfile(timeout='none').timeout is None
    with pytest.raises(ValueError):
        ConquestProfile(timeout=0)


def test_engine_version_from_output(library, tmp_path, monkeypatch):
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    atoms = bulk('Si', cubic=True)
    atoms.calc = calc
    fake_execution(calc, monkeypatch)
    atoms.get_potential_energy()
    assert calc.get_engine_version() == '1.5-53-gead5c3b6'


def test_quoted_commands_and_config():
    profile = ConquestProfile(command='mpirun -np 4 "/opt/my bin/Conquest"')
    assert profile.get_command(None) == [
        'mpirun',
        '-np',
        '4',
        '/opt/my bin/Conquest',
    ]
    cfg = Config()
    cfg.parser.read_string(
        '[conquest]\ncommand = /a/Conquest\npseudo_path = /ions\n'
        'supports_general_cells = false\ntimeout = 20\n'
    )
    profile = ConquestProfile.from_config(cfg)
    assert not profile.supports_general_cells
    assert profile.timeout == 20
    assert profile.pseudo_path == '/ions'
    cfg = Config()
    cfg.parser.read_string(
        '[conquest]\nbinary = "/a path/Conquest"\n'
        '[parallel]\nbinary = mpirun\nnprocs = 4\nnprocs_kwarg_trans = -np\n'
    )
    assert ConquestProfile.from_config(cfg).get_command(None) == [
        'mpirun',
        '-np',
        '4',
        '/a path/Conquest',
    ]


def test_raw_user_flags_override_defaults(library, tmp_path):
    calc = Conquest(
        profile=ConquestProfile(pseudo_path=str(library)),
        directory=tmp_path,
        **{
            'Grid.GridCutoff': 150,
            'General.FunctionalType': -116133,
            'IO.FractionalAtomicCoords': False,
            'General.DistanceUnits': 'Ang',
        },
    )
    atoms = bulk('Si', cubic=True)
    calc.write_inputfiles(atoms, ['energy'])
    text = (tmp_path / 'Conquest_input').read_text()
    assert text.count('Grid.GridCutoff') == 1
    assert calc.parameters['gridgridcutoff'] == 150
    assert calc.parameters['generalfunctionaltype'] == -116133
    restored = read_conquest(
        tmp_path / 'Si8.in', fractional=False, units='Ang', atomic_order=['Si']
    )
    assert np.allclose(restored.positions, atoms.positions)


def test_missing_ion_is_an_error(tmp_path):
    calc = Conquest(directory=tmp_path, pseudo_path=str(tmp_path / 'missing'))
    with pytest.raises(FileNotFoundError, match='Missing ion'):
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])


def test_numeric_xc_and_custom_ion(library, tmp_path):
    (library / 'Si.ion').rename(library / 'Si_custom.ion')
    calc = Conquest(
        directory=tmp_path,
        xc=-116133,
        pseudo_path=str(library),
        basis={'Si': {'file': 'Si_custom.ion', 'Atom.NumberOfSupports': 7}},
    )
    calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    text = (tmp_path / 'Conquest_input').read_text()
    assert text.count('Atom.NumberOfSupports') == 1
    assert (
        next(
            line.split()[-1]
            for line in text.splitlines()
            if line.startswith('Atom.NumberOfSupports')
        )
        == '7'
    )


def test_general_cells_require_explicit_capability(library, tmp_path):
    atoms = bulk('Si')
    profile = ConquestProfile(pseudo_path=str(library))
    calc = Conquest(directory=tmp_path, profile=profile)
    with pytest.raises(ValueError, match='supports_general_cells'):
        calc.write_inputfiles(atoms, ['stress'])
    profile.supports_general_cells = True
    calc.write_inputfiles(atoms, ['stress'])
    assert 'AtomMove.FullStress' in (tmp_path / 'Conquest_input').read_text()


def fake_execution(calc, monkeypatch):
    calls = []

    def run(directory, profile):
        calls.append(1)
        main = directory / calc.template.parameters['iooutputfile']
        copy2(DATA / 'si-main.out', main)
        copy2(DATA / 'si-ase.out', directory / 'Conquest_out_ase')

    monkeypatch.setattr(calc.template, 'execute', run)
    return calls


def test_normal_lifecycle_and_cache(library, tmp_path, monkeypatch):
    calc = Conquest(
        directory=tmp_path,
        pseudo_path=str(library),
        **{'IO.OutputFile': 'custom.out'},
    )
    atoms = bulk('Si', cubic=True)
    atoms.calc = calc
    (tmp_path / 'Conquest_out').write_text('stale and corrupt')
    calls = fake_execution(calc, monkeypatch)
    assert atoms.get_potential_energy() == pytest.approx(
        -33.791719251978499 * Hartree
    )
    assert atoms.get_potential_energy(force_consistent=True) == pytest.approx(
        -33.801298024478093 * Hartree
    )
    assert calc.get_eigenvalues().shape == (104,)
    assert calc.get_eigenvalues()[0] == pytest.approx(-0.6017995 * Hartree)
    assert calc.get_ibz_k_points().shape == (4, 3)
    assert calc.get_k_point_weights().sum() == 1
    assert calc.get_fermi_level() == pytest.approx(-0.17880139914 * Hartree)
    assert calc.get_number_of_spins() == 1
    assert len(calls) == 1
    atoms.positions[0, 0] += 0.01
    atoms.get_forces()
    assert len(calls) == 2
    assert not calc._bands_loaded
    assert calc.get_eigenvalues().shape == (104,)


@pytest.mark.parametrize(
    'bad', ['missing', 'unfinished', 'unconverged', 'disagree']
)
def test_engine_failures(library, tmp_path, monkeypatch, bad):
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    if bad != 'missing':
        text = (DATA / 'si-main.out').read_text()
        if bad == 'unfinished':
            text = text.replace('Total run time was:', 'interrupted:')
        elif bad == 'unconverged':
            text = text.replace('Reached SCF tolerance', 'SCF failed')
        (tmp_path / 'Conquest_out').write_text(text)
        ase = (DATA / 'si-ase.out').read_text()
        if bad == 'disagree':
            ase = ase.replace('-33.791719251978499', '-31.791719251978499')
        (tmp_path / 'Conquest_out_ase').write_text(ase)
    with pytest.raises((ReadError, CalculationFailed)):
        calc.read_results()


def test_homogeneous_spin_and_explicit_af_error(library, tmp_path):
    atoms = bulk('Si', cubic=True)
    atoms.set_initial_magnetic_moments(np.ones(len(atoms)))
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calc.write_inputfiles(atoms, ['energy'])
    assert calc.get_number_of_spins() == 2
    text = (tmp_path / 'Conquest_input').read_text()
    assert 'Atom.SpinNeUp' in text and '2.5' in text
    assert 'Atom.SpinNeDn' in text and '1.5' in text
    atoms.set_initial_magnetic_moments([1, -1] * 4)
    with pytest.raises(ValueError, match='separate CONQUEST species'):
        calc.write_inputfiles(atoms, ['energy'])


def test_execution_timeout(tmp_path):
    import sys

    command = f'{sys.executable} -c "import time; time.sleep(5)"'
    profile = ConquestProfile(command=command, timeout=0.1)
    with pytest.raises(CalculationFailed, match='exceeded'):
        profile.run(tmp_path, 'Conquest_input', 'stdout', 'stderr')


@pytest.mark.parametrize('method', ['diagon', 'ordern'])
def test_missing_free_energy_depends_on_solver(
    library, tmp_path, monkeypatch, method
):
    calc = Conquest(
        directory=tmp_path,
        pseudo_path=str(library),
        **{'DM.SolutionMethod': method},
    )
    fake_execution(calc, monkeypatch)
    atoms = bulk('Si', cubic=True)
    atoms.calc = calc
    atoms.get_potential_energy()
    output = tmp_path / 'Conquest_out'
    output.write_text(
        '\n'.join(
            line
            for line in output.read_text().splitlines()
            if 'Free Energy' not in line
        )
    )
    calc.read_results()
    if method == 'ordern':
        assert calc.results['free_energy'] == calc.results['energy']
        with pytest.raises(ReadError, match='order-N'):
            calc.get_eigenvalues()
    else:
        assert 'free_energy' not in calc.results


@pytest.mark.parametrize('behavior', ['success', 'timeout', 'stale'])
def test_basis_generation_is_bounded_and_requires_fresh_output(
    library, tmp_path, behavior
):
    (library / 'Si.in').write_text('ONCV input fixture')
    (library / 'Si.pot').write_text('VKB fixture')
    directory = tmp_path / 'run'
    directory.mkdir()
    (directory / 'SiCQ.ion').write_text(ION)
    code = {
        'success': (
            f'from pathlib import Path; Path("SiCQ.ion").write_text({ION!r})'
        ),
        'timeout': 'import time; time.sleep(10)',
        'stale': 'pass',
    }[behavior]
    profile = ConquestProfile(
        pseudo_path=str(library),
        timeout=0.1 if behavior == 'timeout' else 5,
        gen_basis_cmd=shlex.join([sys.executable, '-c', code]),
    )
    calc = Conquest(
        directory=directory, profile=profile, basis={'Si': {'gen_basis': True}}
    )
    if behavior == 'timeout':
        with pytest.raises(CalculationFailed, match='MakeIonFiles.*exceeded'):
            calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    elif behavior == 'stale':
        with pytest.raises(FileNotFoundError, match='did not produce'):
            calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    else:
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
        assert (directory / 'Si.ion').read_text() == ION
        assert 'Atom.ValenceCharge' in (directory / 'Conquest_input').read_text()


def test_generated_ion_file_is_reused_until_its_input_changes(
    library, tmp_path
):
    (library / 'Si.in').write_text('ONCV input fixture')
    (library / 'Si.pot').write_text('VKB fixture')
    directory = tmp_path / 'run'
    code = (
        'from pathlib import Path; '
        f'Path("SiCQ.ion").write_text({ION!r}); '
        'Path("calls").open("a").write("x")'
    )
    profile = ConquestProfile(
        pseudo_path=str(library),
        gen_basis_cmd=shlex.join([sys.executable, '-c', code]),
    )

    def write(**spec):
        Conquest(
            directory=directory,
            profile=profile,
            basis={'Si': dict(spec, gen_basis=True)},
        ).write_inputfiles(bulk('Si', cubic=True), ['energy'])
        return len((directory / 'calls').read_text())

    assert write() == 1
    assert write() == 1  # same input: an optimiser step does not regenerate
    assert write(basis_size='small') == 2  # another basis does
    (library / 'Si.pot').write_text('another VKB fixture')
    assert write(basis_size='small') == 3  # so does another pseudopotential
    (directory / 'Si.ion').unlink()
    assert write(basis_size='small') == 4  # and a missing ion file
    # A pseudopotential changed without changing its size.
    (library / 'Si.pot').write_text('another VKB fixturE')
    assert write(basis_size='small') == 5
    # Another Si.ion copied over the one made here.
    (directory / 'Si.ion').write_text(ION.replace('Si', 'Si', 1) + '\n')
    assert write(basis_size='small') == 6


@pytest.mark.parametrize(
    'name', ['label', 'restart', 'ignore_bad_restart_file']
)
def test_unsupported_legacy_arguments(name):
    with pytest.raises(TypeError, match=name):
        Conquest(**{name: 'bad'})


def test_main(conquest_factory, tmp_path):
    atoms = bulk('Si', cubic=True)
    atoms.calc = conquest_factory.calc(
        directory=tmp_path, basis={'Si': {'file': 'Si.ion'}}, grid_cutoff=40
    )
    atoms.get_potential_energy()
    assert atoms.calc.get_eigenvalues() is not None


def test_order_n_minimiser_resets_are_reported(library, tmp_path):
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    text = (DATA / 'si-main.out').read_text()
    marker = 'lateDM: reset since failed to reduce residual after 26 iterations'
    (tmp_path / 'Conquest_out').write_text(marker + '\n' + text)
    copy2(DATA / 'si-ase.out', tmp_path / 'Conquest_out_ase')
    with pytest.warns(UserWarning, match='density-matrix minimisation'):
        calc.read_results()


MIXED_L_REACHED = 'lateDM: reached residual of     0.668180E-07 after  34'
MIXED_L_RESET = (
    'lateDM: reset since failed to reduce residual after 26 iterations'
)


def mixed_l(library, tmp_path, text=None, **flags):
    params = {
        'DM.SolutionMethod': 'ordern',
        'DM.L_range': 16.0,
        'minE.MixedLSelfConsistent': True,
    }
    params.update(flags)
    calc = Conquest(directory=tmp_path, pseudo_path=str(library), **params)
    calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    if text is None:
        text = (DATA / 'si-ordern-mixedl-main.out').read_text()
    (tmp_path / 'Conquest_out').write_text(text)
    copy2(DATA / 'si-ordern-mixedl-ase.out', tmp_path / 'Conquest_out_ase')
    return calc


def test_order_n_mixed_l_needs_no_scf_message(library, tmp_path):
    # CONQUEST turns its SCF loop off in this mode; only lateDM reports.
    text = (DATA / 'si-ordern-mixedl-main.out').read_text()
    assert 'Reached SCF tolerance' not in text
    assert 'Done ! Self-consistent' not in text
    calc = mixed_l(library, tmp_path)
    calc.read_results()
    assert calc.results['energy'] == pytest.approx(
        -33.560472917048017 * Hartree
    )
    assert calc.results['free_energy'] == calc.results['energy']
    assert calc.results['forces'].shape == (8, 3)


@pytest.mark.parametrize('ending', ['missing', 'reset'])
def test_order_n_mixed_l_requires_final_lateDM_convergence(
    library, tmp_path, ending
):
    text = (DATA / 'si-ordern-mixedl-main.out').read_text()
    assert MIXED_L_REACHED in text
    if ending == 'missing':
        text = text.replace(MIXED_L_REACHED, 'lateDM: stopped')
    else:
        # A converged minimisation followed by one that was reset: the last
        # one belongs to the reported energy.
        marker = 'Harris-Foulkes Energy'
        text = text.replace(marker, f'{MIXED_L_RESET}\n {marker}', 1)
    calc = mixed_l(library, tmp_path, text)
    with pytest.raises(CalculationFailed, match='density-matrix'):
        calc.read_results()


def test_order_n_mixed_l_earlier_reset_warns_only(library, tmp_path):
    text = (DATA / 'si-ordern-mixedl-main.out').read_text()
    calc = mixed_l(library, tmp_path, MIXED_L_RESET + '\n' + text)
    with pytest.warns(UserWarning, match='density-matrix minimisation'):
        calc.read_results()


def test_mixed_l_with_diagonalisation_still_needs_scf(library, tmp_path):
    # CONQUEST ignores minE.MixedLSelfConsistent with diagonalisation.
    text = (DATA / 'si-main.out').read_text()
    calc = mixed_l(
        library,
        tmp_path,
        text.replace('Reached SCF tolerance', 'SCF failed'),
        **{'DM.SolutionMethod': 'diagon'},
    )
    copy2(DATA / 'si-ase.out', tmp_path / 'Conquest_out_ase')
    with pytest.raises(CalculationFailed, match='SCF convergence'):
        calc.read_results()


NSCF_FLAGS = {'minE.SelfConsistent': False, 'General.LoadRho': True}


def pdos_calc(library, tmp_path, monkeypatch, **flags):
    calc = Conquest(directory=tmp_path, pseudo_path=str(library), **flags)

    def run(directory, profile):
        copy2(DATA / 'si-nscf-pdos-main.out', directory / 'Conquest_out')
        copy2(DATA / 'si-nscf-pdos-ase.out', directory / 'Conquest_out_ase')

    monkeypatch.setattr(calc.template, 'execute', run)
    return calc


@pytest.mark.parametrize('flag', ['IO.write_proj_DOS', 'IO.outputWF'])
def test_wavefunction_output_runs_have_no_forces(
    library, tmp_path, monkeypatch, flag
):
    # CONQUEST computes no forces in a static run that writes a projected DOS
    # or wavefunctions, self-consistent or not.
    text = (DATA / 'si-nscf-pdos-ase.out').read_text()
    assert 'force:' not in text
    atoms = bulk('Si', cubic=True)
    atoms.calc = pdos_calc(
        library, tmp_path, monkeypatch, **NSCF_FLAGS, **{flag: True}
    )
    assert atoms.get_potential_energy() == pytest.approx(
        -33.604592869923138 * Hartree
    )
    assert 'forces' not in atoms.calc.results
    assert atoms.calc.get_eigenvalues().shape == (32,)
    assert atoms.calc.get_fermi_level() == pytest.approx(
        -0.19749810420 * Hartree
    )
    with pytest.raises(PropertyNotImplementedError):
        atoms.get_forces()


def test_occupations_use_exact_k_point_weights(library, tmp_path, monkeypatch):
    # Conquest_out_ase prints the 32 weights of 1/32 as 0.031: a full band
    # came out with 2.016 electrons.
    atoms = bulk('Si', cubic=True)
    atoms.calc = pdos_calc(
        library, tmp_path, monkeypatch, **NSCF_FLAGS, **{'IO.outputWF': True}
    )
    atoms.get_potential_energy()
    assert atoms.calc.get_k_point_weights() == pytest.approx(np.full(32, 1 / 32))
    assert atoms.calc.get_occupation_numbers(0)[0] == pytest.approx(2.0)


def test_k_point_weights_come_from_eigenvalues_dat(library, tmp_path, monkeypatch):
    atoms = bulk('Si', cubic=True)
    atoms.calc = pdos_calc(
        library, tmp_path, monkeypatch, **NSCF_FLAGS, **{'IO.outputWF': True}
    )
    atoms.get_potential_energy()
    weights = [0.0625] * 16 + [0.0] * 16
    (tmp_path / 'eigenvalues.dat').write_text(
        '# Ef: 0.0\n# Format\n' + ''.join(
            f'{k + 1:6d}{0.0:12.5f}{0.0:12.5f}{0.0:12.5f}{w:17.10f}\n'
            f'     1     -0.5000000000   1.0000\n'
            for k, w in enumerate(weights)))
    assert atoms.calc.get_k_point_weights() == pytest.approx(weights)


def test_forces_still_required_without_wavefunction_output(
    library, tmp_path, monkeypatch
):
    atoms = bulk('Si', cubic=True)
    atoms.calc = pdos_calc(library, tmp_path, monkeypatch, **NSCF_FLAGS)
    with pytest.raises(ReadError, match='forces'):
        atoms.get_potential_energy()


ION_H = """Hamann
1.0 Valence
0 0 0 population
Radii: 6.0
"""
ION_O = """Hamann
6.0 Valence
0 0 0 population
Radii: 5.0
"""


def water(tmp_path, monkeypatch, case, **flags):
    from ase.build import molecule

    root = tmp_path / 'ions'
    root.mkdir()
    (root / 'H.ion').write_text(ION_H)
    (root / 'O.ion').write_text(ION_O)
    atoms = molecule('H2O')
    atoms.rattle(0.05, seed=1)
    atoms.center(vacuum=4.0)
    atoms.pbc = True
    calc = Conquest(
        directory=tmp_path / 'run',
        pseudo_path=str(root),
        kpts=None,
        **{'AtomMove.TypeOfRun': 'sqnm', **flags},
    )

    def run(directory, profile):
        copy2(DATA / f'{case}-main.out', directory / 'Conquest_out')
        copy2(DATA / f'{case}-ase.out', directory / 'Conquest_out_ase')
        copy2(DATA / f'{case}-coord_next.dat', directory / 'coord_next.dat')

    monkeypatch.setattr(calc.template, 'execute', run)
    atoms.calc = calc
    return atoms


def test_a_relaxation_is_read_back_by_a_new_calculator(tmp_path, monkeypatch):
    """read_results() with no structure given raised AttributeError."""
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    energy = atoms.get_potential_energy()
    relaxed = atoms.calc.template.relaxed_atoms
    fresh = Conquest(directory=tmp_path / 'run', kpts=None,
                     **{'AtomMove.TypeOfRun': 'sqnm'})
    fresh.read_results()
    assert fresh.results['energy'] == pytest.approx(energy)
    again = fresh.template.relaxed_atoms
    assert list(again.symbols) == list(relaxed.symbols)
    assert again.get_scaled_positions() == pytest.approx(
        relaxed.get_scaled_positions(), abs=1e-9)


def test_conquest_driven_relaxation(tmp_path, monkeypatch):
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    start = atoms.positions.copy()
    energy = atoms.get_potential_energy()
    assert energy == pytest.approx(-17.642364104065145 * Hartree)
    # Forces belong to the final structure and are below the tolerance used.
    assert np.abs(atoms.get_forces()).max() < 1e-3 * Hartree / 0.529177
    assert np.allclose(atoms.positions, start)  # ASE's atoms are untouched
    relaxed = atoms.calc.get_relaxed_atoms()
    assert list(relaxed.symbols) == list(atoms.symbols)
    assert not np.allclose(relaxed.positions, start, atol=1e-3)
    oxygen = [a.index for a in relaxed if a.symbol == 'O'][0]
    bonds = [
        relaxed.get_distance(oxygen, a.index, mic=True)
        for a in relaxed
        if a.symbol == 'H'
    ]
    assert bonds == pytest.approx([1.029, 1.029], abs=2e-3)


def test_results_read_after_a_user_launched_run(tmp_path, monkeypatch):
    # write_inputfiles(), CONQUEST run by the user, read_results(): the
    # results then belong to the structure the input was written for.
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    calc = atoms.calc
    calc.write_inputfiles(atoms, ['energy', 'forces'])
    calc.template.execute(calc.directory, calc.profile)

    def no_second_run(directory, profile):
        raise AssertionError('results were not taken from the files')

    monkeypatch.setattr(calc.template, 'execute', no_second_run)
    calc.read_results()
    assert atoms.get_potential_energy() == pytest.approx(
        -17.642364104065145 * Hartree
    )
    assert atoms.get_forces().shape == (3, 3)
    assert len(calc.get_relaxed_atoms()) == 3


def test_already_relaxed_structure_is_converged(tmp_path, monkeypatch):
    # Below the tolerance at the start, CONQUEST stops at iteration 0 and
    # prints only the threshold line, not "GeomOpt converged in N iterations".
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    run = atoms.calc.template.execute

    def run_without_iterations(directory, profile):
        run(directory, profile)
        path = directory / 'Conquest_out'
        lines = path.read_text().splitlines(keepends=True)
        kept = [line for line in lines if 'GeomOpt converged in' not in line]
        assert len(kept) == len(lines) - 1
        path.write_text(''.join(kept))

    monkeypatch.setattr(atoms.calc.template, 'execute', run_without_iterations)
    atoms.get_potential_energy()
    assert len(atoms.calc.get_relaxed_atoms()) == 3


def test_relaxed_atoms_stay_in_the_periodic_image_they_started_in(
    tmp_path, monkeypatch
):
    # CONQUEST returns coordinates wrapped into the cell. An atom that
    # started outside it must come back near where it started.
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    inside = atoms.positions.copy()
    atoms.positions += atoms.cell[0] - 2 * atoms.cell[2]
    atoms.positions[0] += atoms.cell[1]  # one atom in another image
    start = atoms.positions.copy()
    atoms.get_potential_energy()
    relaxed = atoms.calc.get_relaxed_atoms()
    moved = np.linalg.norm(relaxed.positions - start, axis=1)
    assert moved.max() < 0.5
    assert moved.max() > 1e-3
    # the same relaxation as for the molecule placed inside the cell
    atoms.positions = inside
    atoms.get_potential_energy()
    reference = atoms.calc.get_relaxed_atoms()
    assert np.allclose(
        relaxed.positions - start, reference.positions - inside, atol=1e-8
    )


def test_unconverged_relaxation_is_an_error(tmp_path, monkeypatch):
    atoms = water(
        tmp_path,
        monkeypatch,
        'h2o-relax-unconverged',
        **{'AtomMove.NumSteps': 1},
    )
    with pytest.raises(CalculationFailed, match='step limit'):
        atoms.get_potential_energy()


@pytest.mark.parametrize(
    'run,flags,ok',
    [
        # Measured with CONQUEST 1.6 on Si8: no 'DFT total energy' in the
        # main output for sqnm and cg at IO.Iprint 1, nor static at 0.
        ('sqnm', {'IO.Iprint': 1}, False),
        ('cg', {'IO.Iprint': 1}, False),
        ('static', {'IO.Iprint': 0}, False),
        ('sqnm', {'IO.Iprint': 2}, True),
        ('lbfgs', {'IO.Iprint': 1}, True),
        ('pulay', {'IO.Iprint': 1}, False),  # CONQUEST runs sqnm
        ('static', {'IO.Iprint': 1}, True),
        # IO.Iprint_gen, when given, is the level CONQUEST uses.
        ('sqnm', {'IO.Iprint': 3, 'IO.Iprint_gen': 1}, False),
        ('sqnm', {'IO.Iprint': 0, 'IO.Iprint_gen': 2}, True),
    ],
)
def test_print_level_must_show_the_energy(library, tmp_path, run, flags, ok):
    calc = Conquest(
        directory=tmp_path,
        pseudo_path=str(library),
        **{'AtomMove.TypeOfRun': run},
        **flags,
    )
    if ok:
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    else:
        with pytest.raises(ValueError, match='too low'):
            calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])


def test_static_run_has_no_relaxed_structure(library, tmp_path, monkeypatch):
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    atoms = bulk('Si', cubic=True)
    atoms.calc = calc
    fake_execution(calc, monkeypatch)
    atoms.get_potential_energy()
    with pytest.raises(ReadError, match='No relaxed structure'):
        calc.get_relaxed_atoms()


def test_unknown_run_type_is_refused(library, tmp_path):
    calc = Conquest(
        directory=tmp_path,
        pseudo_path=str(library),
        **{'AtomMove.TypeOfRun': 'dynamics'},
    )
    with pytest.raises(ValueError, match='not supported through ASE'):
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])


def test_conquest_molecular_dynamics(library, tmp_path, monkeypatch):
    calc = Conquest(
        directory=tmp_path,
        pseudo_path=str(library),
        **{
            'AtomMove.TypeOfRun': 'md',
            'MD.Ensemble': 'nve',
            'AtomMove.Timestep': 1.0,
            'AtomMove.NumSteps': 4,
        },
    )

    def run(directory, profile):
        copy2(DATA / 'si-md-main.out', directory / 'Conquest_out')
        copy2(DATA / 'si-md-ase.out', directory / 'Conquest_out_ase')
        copy2(DATA / 'si-md-coord_next.dat', directory / 'coord_next.dat')

    monkeypatch.setattr(calc.template, 'execute', run)
    atoms = bulk('Si', cubic=True)
    atoms.rattle(0.05, seed=7)
    start = atoms.positions.copy()
    atoms.calc = calc
    # No relaxation message is needed: MD stops after AtomMove.NumSteps.
    text = (DATA / 'si-md-main.out').read_text()
    assert not re.search(r'converged in|below threshold', text)
    # Energy and forces of the last step (MD step 4 of the output).
    assert atoms.get_potential_energy() == pytest.approx(
        -33.551326194842233 * Hartree
    )
    written = (tmp_path / 'Conquest_input').read_text()
    assert re.search(r'AtomMove\.TypeOfRun\s+md\b', written)
    assert atoms.get_forces().shape == (8, 3)
    assert np.allclose(atoms.positions, start)
    final = calc.get_relaxed_atoms()
    assert list(final.symbols) == list(atoms.symbols)
    moved = np.abs(final.positions - start).max()
    assert 1e-3 < moved < 0.1


def test_calculator_is_known_to_ase_by_name():
    from ase.calculators.calculator import get_calculator_class

    from conquest_tools import ConquestCalculator

    assert ConquestCalculator is Conquest
    assert get_calculator_class('conquest') is Conquest


def test_formats_are_provided_to_ase_by_this_package():
    from ase.io.formats import ioformats

    for name in ('conquest', 'conquest-input', 'conquest-out'):
        assert ioformats[name].module_name == 'conquest_tools.io'


@pytest.mark.parametrize('properties', [['energy'], ['energy', 'stress']])
def test_the_full_stress_is_always_asked_for(library, tmp_path, properties):
    """ASE keeps the stress of the first run: its shear must not be zero."""
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calc.write_inputfiles(bulk('Si', cubic=True), properties)
    text = (tmp_path / 'Conquest_input').read_text()
    assert re.search(r'AtomMove\.FullStress\s+T\b', text)


def test_shear_stress_after_the_energy(library, tmp_path, monkeypatch):
    atoms = bulk('Si', cubic=True)
    atoms.calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calls = fake_execution(atoms.calc, monkeypatch)
    atoms.get_potential_energy()
    assert atoms.get_stress()[5] == pytest.approx(-0.07832506 * GPa)
    assert len(calls) == 1


def test_a_diagonal_stress_is_not_returned_as_the_stress(
    tmp_path, monkeypatch
):
    atoms = water(
        tmp_path, monkeypatch, 'h2o-relax', **{'AtomMove.FullStress': False}
    )
    atoms.get_potential_energy()
    assert 'stress' not in atoms.calc.results


def test_a_density_converged_from_the_start_is_converged(library, tmp_path):
    """SelfCon_module.f90 then prints another message, in lower case."""
    calc = Conquest(directory=tmp_path, pseudo_path=str(library))
    calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])
    text = (DATA / 'si-main.out').read_text()
    (tmp_path / 'Conquest_out').write_text(
        text.replace('Reached SCF tolerance of', 'reached SCF residual of')
    )
    copy2(DATA / 'si-ase.out', tmp_path / 'Conquest_out_ase')
    calc.read_results()
    assert calc.results['energy'] == pytest.approx(
        -33.791719251978499 * Hartree
    )


def test_the_scf_of_the_last_geometry_must_converge(tmp_path, monkeypatch):
    """With SC.ContinueOnSCFail T only the last cycle may have failed."""
    atoms = water(tmp_path, monkeypatch, 'h2o-relax')
    calc = atoms.calc
    calc.write_inputfiles(atoms, ['energy'])
    calc.template.execute(calc.directory, calc.profile)
    main = calc.directory / 'Conquest_out'
    head, tail = main.read_text().rsplit('Reached SCF tolerance', 1)
    main.write_text(head + 'stopped' + tail)
    with pytest.raises(CalculationFailed, match='final structure'):
        calc.read_results()


def test_relaxed_cell_is_in_bohr_with_angstrom_input(tmp_path, monkeypatch):
    atoms = water(
        tmp_path, monkeypatch, 'h2o-relax',
        **{'General.DistanceUnits': 'Angstrom'},
    )
    atoms.get_potential_energy()
    first = (DATA / 'h2o-relax-coord_next.dat').read_text().split()[0]
    relaxed = atoms.calc.get_relaxed_atoms()
    assert relaxed.cell[0, 0] == pytest.approx(float(first) * Bohr)


def test_a_missing_launcher_puts_the_previous_results_aside(library, tmp_path):
    atoms = bulk('Si', cubic=True)
    atoms.calc = Conquest(
        profile=ConquestProfile(
            command='no-such-launcher Conquest', pseudo_path=str(library)
        ),
        directory=tmp_path,
    )
    (tmp_path / 'Conquest_out').write_text('previous run')
    with pytest.raises(FileNotFoundError, match='no-such-launcher'):
        atoms.get_potential_energy()
    # Not beside the new input, which they do not belong to.
    assert not (tmp_path / 'Conquest_out').exists()
    assert (tmp_path / 'Conquest_out.previous').read_text() == 'previous run'


def test_coord_next_is_reserved_for_conquest(library, tmp_path):
    calc = Conquest(
        directory=tmp_path, pseudo_path=str(library),
        **{'IO.Coordinates': 'coord_next.dat'},
    )
    with pytest.raises(ValueError, match='must differ'):
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])


@pytest.mark.parametrize('code', [127, 0])
def test_a_command_that_writes_nothing_leaves_the_previous_results_aside(
    library, tmp_path, code
):
    """mpirun exists, the CONQUEST behind it does not; or a wrapper exits 0.

    The previous results used to be put back beside the new input, or, after
    an exit code 0, deleted.
    """
    atoms = bulk('Si', cubic=True)
    atoms.calc = Conquest(
        profile=ConquestProfile(
            command=f'sh -c "exit {code}"', pseudo_path=str(library)
        ),
        directory=tmp_path,
    )
    for name in ('Conquest_out', 'coord_next.dat'):
        (tmp_path / name).write_text('previous run')
    with pytest.raises((CalculationFailed, ReadError)):
        atoms.get_potential_energy()
    for name in ('Conquest_out', 'coord_next.dat'):
        assert not (tmp_path / name).exists()
        assert (tmp_path / f'{name}.previous').read_text() == 'previous run'


def test_the_coordinates_cannot_take_the_name_of_a_put_aside_output(library, tmp_path):
    calc = Conquest(
        directory=tmp_path, pseudo_path=str(library),
        **{'IO.Coordinates': 'Conquest_out.previous'},
    )
    with pytest.raises(ValueError, match='must differ'):
        calc.write_inputfiles(bulk('Si', cubic=True), ['energy'])


def test_a_timeout_lets_the_command_end_by_itself(tmp_path, library):
    """mpirun stops its processes when asked, not when killed."""
    script = 'trap "echo ended > end; exit 1" TERM; sleep 30 & wait'
    profile = ConquestProfile(
        command=f"sh -c '{script}'", pseudo_path=str(library), timeout=1
    )
    with pytest.raises(CalculationFailed, match='exceeded 1'):
        profile.run(tmp_path, 'Conquest_input', 'out', errorfile='err')
    assert (tmp_path / 'end').read_text() == 'ended\n'


def test_a_timeout_gives_the_processes_their_grace_after_the_launcher_ends(
    tmp_path, library
):
    """The group was killed as soon as the launcher itself had ended."""
    child = ('import signal, sys, time\n'
             'def end(*_):\n'
             '    time.sleep(1); open("end", "w").write("ended"); sys.exit(0)\n'
             'signal.signal(signal.SIGTERM, end)\n'
             'open("ready", "w").close()\n'
             'time.sleep(30)\n')
    launcher = ('import subprocess, sys, time\n'
                f'subprocess.Popen([sys.executable, "-c", {child!r}])\n'
                'time.sleep(30)\n')
    profile = ConquestProfile(
        command=shlex.join([sys.executable, '-c', launcher]),
        pseudo_path=str(library), timeout=2,
    )
    with pytest.raises(CalculationFailed, match='exceeded 2'):
        profile.run(tmp_path, 'Conquest_input', 'out', errorfile='err')
    assert (tmp_path / 'ready').exists()
    assert (tmp_path / 'end').read_text() == 'ended'


def test_a_run_written_elsewhere_is_read_with_the_parameters_given(tmp_path):
    """read_results() without write_inputfiles()."""
    (tmp_path / 'Conquest_out').write_text('Total run time was: 1 seconds')
    calc = Conquest(directory=tmp_path, nspin=2, self_consistent=False)
    with pytest.raises(Exception):
        calc.read_results()
    assert calc.template.parameters['spinspinpolarised']
    assert not calc.template.parameters['mineselfconsistent']


def test_the_forces_below_the_threshold_do_not_end_a_cell_relaxation():
    from conquest_tools.calculator import _check_relaxation

    with pytest.raises(CalculationFailed, match='did not report'):
        _check_relaxation(
            'Maximum force below threshold; consider only optimising cell'
        )
    _check_relaxation('sqnm: maximum force below threshold:   0.00023 Ha/a0')
