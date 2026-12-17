"""``md.stats``: its columns depend on the ensemble (md_model_module.f90)."""
import numpy as np
import pytest

from conquest_tools.io import read_conquest_md_stats

# The formats of dump_stats, with the columns of each ensemble.
HEADERS = {
    'nve': ['step', 'pe', 'ke', "H'", 'T', 'P'],
    'nvt': ['step', 'pe', 'ke', 'thermostat', "H'", 'T', 'P'],
    'nph': ['step', 'pe', 'ke', 'barostat', 'pV', "H'", 'T', 'P', 'V'],
    'npt': ['step', 'pe', 'ke', 'thermostat', 'barostat', 'pV', "H'", 'T', 'P', 'V'],
}
NAMES = {
    'step': 'steps', 'pe': 'potential_energy', 'ke': 'kinetic_energy',
    'thermostat': 'thermostat_energy', 'barostat': 'barostat_energy', 'pV': 'pv',
    "H'": 'conserved_energy', 'T': 'temperature', 'P': 'pressure', 'V': 'volume',
}


def stats(header, n_steps):
    lines = [''.join(f'{name:>18s}' for name in header)]
    for step in range(n_steps):
        lines.append(f'{step:10d}' + ''.join(
            f'{100 * step + column:18.8e}' for column in range(1, len(header))))
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize('ensemble', HEADERS)
def test_every_column_of_every_ensemble_is_read(tmp_path, ensemble):
    path = tmp_path / 'md.stats'
    path.write_text(stats(HEADERS[ensemble], 3))

    data = read_conquest_md_stats(path)

    assert set(data) == {NAMES[name] for name in HEADERS[ensemble]}
    assert data['steps'] == [0, 1, 2]
    for column, name in enumerate(HEADERS[ensemble][1:], start=1):
        assert data[NAMES[name]] == [column, 100 + column, 200 + column]


def test_a_row_being_written_is_left_out_of_every_column(tmp_path):
    path = tmp_path / 'md.stats'
    path.write_text(stats(HEADERS['nvt'], 2) + '         2  -1.0e+01  2.0e')

    data = read_conquest_md_stats(path)

    assert {len(column) for column in data.values()} == {2}


def test_a_missing_file_gives_empty_columns(tmp_path):
    data = read_conquest_md_stats(tmp_path / 'md.stats')
    assert data['steps'] == data['potential_energy'] == data['conserved_energy'] == []


def test_the_constant_of_motion_is_not_called_the_total_energy(qtbot, tmp_path):
    """With a thermostat H' is constant while the total energy fluctuates."""
    from conquest_gui.monitor_plots import monitor_plots

    md = {'steps': [0, 1], 'potential_energy': [-10.0, -10.2], 'kinetic_energy': [1.0, 1.1],
          'thermostat_energy': [0.0, 0.1], 'conserved_energy': [-9.0, -9.0],
          'temperature': [300.0, 330.0], 'pressure': [0.0, 1.0]}
    plots = monitor_plots('md', {'md': md})
    for plot in plots:
        qtbot.addWidget(plot)

    curves = {curve.name(): list(curve.getData()[1]) for curve in plots[0].listDataItems()}
    assert curves["Constant of motion H'"] == [-9.0, -9.0]
    assert curves['Total (potential + kinetic)'] == pytest.approx([-9.0, -9.1])
    assert curves['Potential'] == [-10.0, -10.2]
    assert len(plots) == 2


@pytest.mark.parametrize('ensemble', HEADERS)
def test_rows_appended_by_a_restart_have_no_header(tmp_path, ensemble):
    """dump_stats writes the header only when it replaces the file."""
    path = tmp_path / 'md.stats'
    path.write_text(stats(HEADERS[ensemble], 3).split('\n', 1)[1])
    data = read_conquest_md_stats(path)
    assert set(data) == {NAMES[name] for name in HEADERS[ensemble]}
    assert data['conserved_energy'] == [
        HEADERS[ensemble].index("H'") + 100 * step for step in range(3)]


def test_a_restart_in_another_ensemble_keeps_every_step(tmp_path):
    path = tmp_path / 'md.stats'
    path.write_text(stats(HEADERS['nvt'], 2) + stats(HEADERS['npt'], 2).split('\n', 1)[1])
    data = read_conquest_md_stats(path)
    assert {len(column) for column in data.values()} == {4}
    assert data['temperature'] == [5, 105, 7, 107]
    # A column that the first ensemble does not have is not a number there.
    assert np.isnan(data['volume'][:2]).all() and not np.isnan(data['volume'][2:]).any()
    assert not np.isnan(data['thermostat_energy']).any()


def test_a_last_row_that_looks_complete_is_still_being_written(tmp_path):
    path = tmp_path / 'md.stats'
    path.write_text(stats(HEADERS['nve'], 2)[:-3])
    assert read_conquest_md_stats(path)['steps'] == [0]


def test_logarithmic_axes_show_the_values_themselves(qtbot):
    """pyqtgraph labelled an SCF residual axis "(x0.001)": a tick of 1e-4 meant 1e-7."""
    from conquest_gui.monitor_plots import monitor_plots

    plots = monitor_plots('static', {'scf_iterations': [1, 2, 3],
                                     'scf_residuals': [1e-3, 1e-5, 1e-7],
                                     'scf_residual_label': 'Residual'})
    assert plots
    for plot in plots:
        qtbot.addWidget(plot)
        plot.resize(400, 300)
        plot.show()
        for side in ('left', 'bottom', 'right'):
            axis = plot.getAxis(side)
            assert not axis.autoSIPrefix
            assert 'x0.' not in axis.labelString()
