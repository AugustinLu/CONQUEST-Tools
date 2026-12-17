"""Output-format regressions using portable excerpts from real calculations."""
import re
from pathlib import Path

import pytest

from conquest_tools.io import parse_conquest_out_metrics
from conquest_tools.io.out import RELAXATION_RUNS
from conquest_tools.units import BOHR_TO_ANGSTROM, HARTREE_TO_EV

DATA = Path(__file__).with_name('monitoring_data')


def test_print_two_scf_history_from_tutorial():
    metrics = parse_conquest_out_metrics(str(DATA / 'rocksalt-scf.out'), 'static')
    assert metrics['scf_iterations'] == [1, 2, 3, 4, 5, 6]
    assert metrics['scf_residuals'] == pytest.approx([
        0.14583E-02, 0.35995E-03, 0.13095E-03,
        0.17720E-04, 0.30917E-05, 0.71879E-07])
    assert metrics['scf_residual_label'] == 'Residual'


def test_print_three_ignores_absolute_residuals_and_incomplete_tail(tmp_path):
    output = tmp_path / 'Conquest_out'
    # SelfCon_module.f90 emits all three lines at IO.Iprint_SC > 2.
    output.write_text(''.join(
        f'    PulayMixSC: Pulay iteration {step:5d} {label}: {value}\n'
        for step, rms in [(1, '0.14583E-02'), (2, '0.35995D-03')]
        for label, value in [('RMS residual', rms),
                             ('absolute residual (tot) ', '0.12345E+00'),
                             ('absolute residual (frac)', '0.98765E-02')]
    ) + '    PulayMixSC: Pulay iteration     3 RMS residual: 0.12345E-')
    metrics = parse_conquest_out_metrics(str(output), 'static')
    assert metrics['scf_iterations'] == [1, 2]
    assert metrics['scf_residuals'] == pytest.approx([0.14583E-02, 0.35995E-03])
    assert metrics['scf_residual_label'] == 'RMS Residual'


def test_initial_scf_completion_is_in_latest_summary():
    metrics = parse_conquest_out_metrics(str(DATA / 'rocksalt-cell.out'), 'cg')
    assert metrics['summary']['scf_convergence'] == '1 iterations; residual 0.37235E-06'


def test_cg_force_records_are_not_duplicated():
    output = Path(__file__).with_name('ase_calculator_data') / 'h2o-relax-main.out'
    metrics = parse_conquest_out_metrics(str(output), 'cg')
    assert metrics['geometry_iterations'] == list(range(15))
    assert len(metrics['geometry_energies']) == len(metrics['geometry_forces']) == 15
    assert metrics['geometry_forces_x'] == list(range(15))
    assert metrics['geometry_forces_y'] == metrics['geometry_forces']
    assert metrics['geometry_energies'][0] == pytest.approx(-17.63340809)
    assert metrics['geometry_energies'][-1] == pytest.approx(-17.64236410)


def test_cell_records_do_not_mix_in_fallback_energies():
    metrics = parse_conquest_out_metrics(str(DATA / 'rocksalt-cell.out'), 'cg')
    assert metrics['geometry_iterations'] == [0, 1, 2]
    assert metrics['geometry_energies'] == pytest.approx([-248.91018765, -248.91206297, -248.91206340])
    assert metrics['geometry_stresses_x'] == [0, 1, 2]
    assert metrics['geometry_stresses_y'] == pytest.approx([1.54988277, 0.03411190, 0.00012148])
    assert metrics['geometry_forces_x'] == metrics['geometry_forces_y'] == []


def test_sqnm_records_from_tutorial():
    metrics = parse_conquest_out_metrics(str(DATA / 'phenol-sqnm.out'), 'sqnm')
    assert metrics['geometry_iterations'] == list(range(6))
    assert len(metrics['geometry_energies']) == len(metrics['geometry_forces']) == 6
    assert metrics['geometry_forces_y'][-1] == pytest.approx(0.00305561)


def test_lbfgs_records_have_no_units():
    """They are in Ha and Ha/a0, and the last one in another format."""
    metrics = parse_conquest_out_metrics(str(DATA / 'silicon-lbfgs.out'), 'lbfgs')
    assert metrics['geometry_iterations'] == list(range(16))
    assert metrics['geometry_energies'][0] == pytest.approx(-33.769239)
    assert metrics['geometry_energies'][-1] == pytest.approx(-33.81626391)
    assert metrics['geometry_forces_y'][0] == pytest.approx(0.04652623)
    assert metrics['geometry_forces_y'][-1] == pytest.approx(0.00045278)


def test_records_in_other_units_are_converted(tmp_path):
    """General.EnergyUnits eV and General.DistanceUnits A, in the format of
    sqnm (control.f90): constructed from the phenol run, not a real output."""
    def in_ev(match):
        factor = HARTREE_TO_EV / (BOHR_TO_ANGSTROM if match.group(2) else 1.0)
        return f"{float(match.group(1)) * factor:.8f} {'eV/A ' if match.group(2) else 'eV'}"
    original = (DATA / 'phenol-sqnm.out').read_text()
    output = tmp_path / 'Conquest_out'
    output.write_text(re.sub(r'(-?\d+\.\d+) Ha(/a0)?', in_ev, original))
    assert 'GeomOpt - Iter:    0 MaxF:   4.41' in output.read_text()
    expected = parse_conquest_out_metrics(str(DATA / 'phenol-sqnm.out'), 'sqnm')
    metrics = parse_conquest_out_metrics(str(output), 'sqnm')
    assert metrics['geometry_energies'] == pytest.approx(expected['geometry_energies'])
    assert metrics['geometry_forces_y'] == pytest.approx(expected['geometry_forces_y'], abs=1e-8)


@pytest.mark.parametrize('run_type', RELAXATION_RUNS)
def test_mixed_geometry_records_align_force_and_stress_axes(tmp_path, run_type):
    output = tmp_path / 'Conquest_out'
    output.write_text(
        'GeomOpt - Iter: 0 MaxF: 0.1 Ha/a0 E: -1.0 Ha\n'
        'GeomOpt - Iter: 0 MaxStr: 0.2 GPa H: -2.0 Ha\n'
        'GeomOpt + Iter: 1 MaxF: 0.03 Ha/a0 H: -3.0 Ha MaxS: 0.04 GPa\n'
        'GeomOpt - Iter: 2 MaxF: 0.01 Ha/a0 E: -4.0 Ha MaxS: 0.02 GPa\n'
        'GeomOpt + Iter: 3 MaxF: 0.005 Ha/a0 H: -5.0 Ha MaxS: 0.123E-'
    )
    metrics = parse_conquest_out_metrics(str(output), run_type)
    assert metrics['geometry_iterations'] == [0, 1, 2, 3]
    assert metrics['geometry_energies'] == [-1.0, -2.0, -3.0, -4.0]
    assert metrics['geometry_forces_x'] == [0, 2, 3]
    assert metrics['geometry_forces_y'] == [0.1, 0.03, 0.01]
    assert metrics['geometry_stresses_x'] == [1, 2, 3]
    assert metrics['geometry_stresses_y'] == [0.2, 0.04, 0.02]


@pytest.mark.parametrize('energy', [
    'CG step: 1 TotalEnergy: -10.0 Ha\nOpt step: 2 TotalEnergy: -11.0 Ha\n',
    'H: -10.0 Ha\nH: -11.0 Ha\n',
    'Total energy (Ha) = -10.0\nTotal energy (Ha) = -11.0\n',
])
def test_low_print_fallback_populates_force_plot_arrays(tmp_path, energy):
    output = tmp_path / 'Conquest_out'
    output.write_text(energy +
                      'force: Maximum force : 0.1(Ha/a0)\n'
                      'force: Maximum force : 0.01(Ha/a0)\n'
                      'force: Maximum force : 0.123E-')
    metrics = parse_conquest_out_metrics(str(output), 'cg')
    assert metrics['geometry_iterations'] == metrics['geometry_forces_x'] == [1, 2]
    assert metrics['geometry_energies'] == [-10.0, -11.0]
    assert metrics['geometry_forces'] == metrics['geometry_forces_y'] == [0.1, 0.01]


def test_incomplete_structured_record_does_not_trigger_fallback(tmp_path):
    output = tmp_path / 'Conquest_out'
    output.write_text('force: Maximum force : 0.1(Ha/a0)\n'
                      'H: -10.0 Ha\nGeomOpt - Iter: 0 MaxF: 0.1 Ha/a0 E: -10.')
    metrics = parse_conquest_out_metrics(str(output), 'cg')
    assert metrics['geometry_iterations'] == metrics['geometry_energies'] == []


def test_md_records_of_the_output_stand_in_for_a_missing_md_stats(tmp_path):
    """The format of control.f90, with the temperature line of IO.Iprint 1."""
    output = tmp_path / 'Conquest_out'
    output.write_text(''.join(
        f'\n    MD step: {step:6d} KE: {0.01 * step:18.8f} Ha IntEnergy: {-10 - step:20.8f} Ha '
        f'TotalEnergy: {-10 - 0.99 * step:20.8f} Ha\n'
        f'    Ionic temperature       : {300 + step:15.8f} K\n' for step in range(3)))
    md = parse_conquest_out_metrics(str(output), 'md')['md']
    assert md == {'steps': [0, 1, 2], 'kinetic_energy': [0.0, 0.01, 0.02],
                  'potential_energy': [-10.0, -11.0, -12.0],
                  'temperature': [300.0, 301.0, 302.0]}


def test_pulay_is_sqnm():
    """CONQUEST replaces it (initial_read_module.f90), and says so."""
    path = DATA / 'silicon-pulay.out'
    assert 'superceded by SQNM' in path.read_text()
    metrics = parse_conquest_out_metrics(str(path), 'pulay')
    assert metrics['geometry_iterations'] == list(range(8))
    assert metrics['geometry_energies'][-1] == pytest.approx(-33.67937679)
    assert metrics['geometry_forces_y'][-1] == pytest.approx(0.00022903)


def test_md_stats_is_where_conquest_ran(tmp_path):
    """IO.OutputFile can be in another directory; md.stats cannot."""
    (tmp_path / 'output').mkdir()
    (tmp_path / 'output' / 'Conquest_out').write_text('')
    (tmp_path / 'md.stats').write_text(
        "step pe ke H' T P\n 0 -1.0 0.1 -0.9 300.0 0.5\n")
    metrics = parse_conquest_out_metrics(
        str(tmp_path / 'output' / 'Conquest_out'), 'md', directory=str(tmp_path))
    assert metrics['md']['temperature'] == [300.0]
