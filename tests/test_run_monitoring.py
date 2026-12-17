"""Run-state detection and the main window's output monitoring."""
import os
import textwrap

import pytest

from conquest_gui import __version__, __release_date__
from conquest_gui.parameters import parameter_groups, system_information
from conquest_tools.input_schema import load_default_inputs
from conquest_tools.io import (
    RUN_ABORTED, RUN_FINISHED, combine_data, conquest_run_state, parse_conquest_out_metrics,
)

SCF_LINES = "".join(
    f"    PulayMixSC: Pulay iteration {i} residual: {10.0 ** -i:.5E}\n"
    for i in range(1, 4)
)
FINISHED_TAIL = (
    "\n    Max total mem use is            609.053 MB\n"
    "\n    Total run time was:              50.278 seconds\n"
)
ABORTED_TAIL = "  Error in process    1\n  Failed to converge SCF\n"
LOW_PRINT_LINES = (
    "    PulayMixSC: Reached SCF tolerance of  0.91858E-06 after      5 iterations\n"
    "    Fermi level=     -0.18233 Ha\n"
    "      |* Harris-Foulkes energy   =       -33.679289922260537 Ha\n"
    "    force: Maximum force :        0.00470228(Ha/a0) on atom 1 in z direction\n"
)


def test_low_print_summary_does_not_invent_iteration_history(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(LOW_PRINT_LINES + FINISHED_TAIL)
    metrics = parse_conquest_out_metrics(str(out), 'static')

    assert metrics['scf_iterations'] == metrics['scf_residuals'] == []
    assert metrics['summary'] == {
        'scf_convergence': '5 iterations; residual 0.91858E-06',
        'harris_foulkes_energy': '-33.679289922260537 Ha',
        'fermi_level': '-0.18233 Ha',
        'max_force': '0.00470228 Ha/a0',
        'runtime': '50.278 seconds',
        'peak_memory': '609.053 MB',
    }


def test_summary_keeps_the_latest_complete_values_and_printed_units(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(LOW_PRINT_LINES + (
        "Harris-Foulkes Energy : -9.20D+02 eV\n"
        "DFT total energy = -9.21e+02 eV\n"
        "Fermi level= -4.96 eV\n"
        "Harris-Foulkes energy = -9."
    ))
    summary = parse_conquest_out_metrics(str(out), 'static')['summary']

    assert summary['harris_foulkes_energy'] == '-9.20D+02 eV'
    assert summary['dft_total_energy'] == '-9.21e+02 eV'
    assert summary['fermi_level'] == '-4.96 eV'
    assert 'runtime' not in summary


def test_summary_does_not_mistake_energy_components_for_total_energy(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text('|* xc total energy = -1.23 Ha\n')

    assert parse_conquest_out_metrics(str(out), 'static')['summary'] == {}


def test_summary_does_not_read_the_next_line_as_a_missing_unit(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text('Harris-Foulkes energy = -33.0\nFermi level= -0.2 Ha\n')

    summary = parse_conquest_out_metrics(str(out), 'static')['summary']
    assert 'harris_foulkes_energy' not in summary
    assert summary['fermi_level'] == '-0.2 Ha'


def test_run_state_of_a_completed_run(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(SCF_LINES + FINISHED_TAIL)
    assert conquest_run_state(str(out)) == RUN_FINISHED


def test_run_state_of_an_aborted_run(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(SCF_LINES + ABORTED_TAIL)
    assert conquest_run_state(str(out)) == RUN_ABORTED


def test_run_state_of_a_running_or_missing_run(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(SCF_LINES)
    assert conquest_run_state(str(out)) is None
    assert conquest_run_state(str(tmp_path / 'absent')) is None


def test_run_state_reads_only_the_end_of_long_logs(tmp_path):
    out = tmp_path / 'Conquest_out'
    out.write_text(SCF_LINES * 5000 + FINISHED_TAIL)
    assert conquest_run_state(str(out)) == RUN_FINISHED


@pytest.fixture
def calculation(tmp_path):
    (tmp_path / 'Conquest_input').write_text(textwrap.dedent("""\
        IO.Coordinates coords.dat
        AtomMove.TypeOfRun static
        General.NumberOfSpecies 1
        %block ChemicalSpeciesLabel
        1  28.0855  Si
        %endblock ChemicalSpeciesLabel
        """))
    (tmp_path / 'coords.dat').write_text(
        "10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1 T T T\n")
    return tmp_path


@pytest.fixture
def gui(qtbot, tmp_path, monkeypatch):
    # Keep load_config away from the real ~/.config.
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    from conquest_gui.gui import ConquestGUI

    from PySide6.QtCore import QCoreApplication, QEvent

    window = ConquestGUI()
    yield window
    # Close and delete while the QApplication still exists: a structure
    # viewer outliving it crashes the interpreter on exit.
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _load(gui, calculation):
    gui.input_path_edit.setText(str(calculation / 'Conquest_input'))
    gui.load_data()


def _set_run_type(calculation, run_type):
    path = calculation / 'Conquest_input'
    path.write_text(path.read_text().replace(
        'AtomMove.TypeOfRun static', f'AtomMove.TypeOfRun {run_type}'))


def _monitor_text(gui):
    from PySide6.QtWidgets import QLabel
    return '\n'.join(label.text() for label in gui.monitor_content.findChildren(QLabel))


def _parameter_rows(gui):
    rows = []
    for index in range(gui.params_tree.topLevelItemCount()):
        group = gui.params_tree.topLevelItem(index)
        rows += [(group.text(0), group.child(child).text(0), group.child(child).text(1),
                  group.child(child).text(2)) for child in range(group.childCount())]
    return rows


def test_parameter_tree_knows_the_default_values(gui, calculation):
    """The defaults are data of conquest_tools; the window must find them there."""
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('Grid.GridCutoff 80\nIO.NotAKeyword T\n')
    _load(gui, calculation)
    rows = _parameter_rows(gui)

    # CONQUEST has no default for it: it stops without the keyword.
    assert ('IO', 'Coordinates', 'coords.dat', 'User') in rows
    assert ('Grid', 'GridCutoff', '80', 'User') in rows
    assert ('IO', 'NotAKeyword', 'T', 'User (Unrecognized)') in rows
    assert ('AtomMove', 'TypeOfRun', 'static', 'User (Default)') in rows
    assert len([row for row in rows if row[3] == 'Default']) > 300
    assert 'SCF Tolerance: Unknown' not in gui.sys_info_text.toPlainText()


def test_dft_plus_u_rows_are_values_of_the_input_not_unknown_keywords(gui, calculation):
    """The parser lays the block out as DFTplusU.<row>.<field>; the tree
    used to show every such row in red as an unrecognised keyword."""
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('DM.DFTplusU T\n%block DFTplusU\n1 3 2 1 0.0772\n1 3 2\n%endblock\n')
    _load(gui, calculation)
    rows = [row for row in _parameter_rows(gui) if row[0] == 'DFTplusU']

    assert rows == [
        ('DFTplusU', '1.U', '0.0772', 'User'),
        ('DFTplusU', '1.l', '2', 'User'),
        ('DFTplusU', '1.n', '3', 'User'),
        ('DFTplusU', '1.species', '1', 'User'),
        ('DFTplusU', '1.zeta', '1', 'User'),
        ('DFTplusU', '2.error', 'expected 5 fields: species n l zeta U', 'User (Invalid)'),
    ]
    assert ('DM', 'DFTplusU', 'T', 'User') in _parameter_rows(gui)


def test_low_print_panel_displays_available_results(gui, calculation):
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('IO.Iprint 0\n')
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES + FINISHED_TAIL)

    _load(gui, calculation)
    text = _monitor_text(gui)

    assert not gui.monitor_plot_widgets
    assert gui.monitor_status_label.text() == 'Latest output summary'
    assert 'Simulation finished.' in text
    assert '5 iterations; residual 0.91858E-06' in text
    assert '-33.679289922260537 Ha' in text
    assert '50.278 seconds' in text
    assert '609.053 MB' in text
    assert 'IO.Iprint_SC 1' in text
    assert 'not started yet' not in text
    assert gui.windowTitle() == f'CONQUEST-GUI v{__version__} ({__release_date__})'


@pytest.mark.parametrize('tail, state', [('', 'not finished'),
                                       (ABORTED_TAIL, 'stopped with an error'),
                                       (FINISHED_TAIL, 'finished.')])
def test_panel_without_plot_history_reports_the_actual_run_state(gui, calculation, tail, state):
    (calculation / 'Conquest_out').write_text('Starting CONQUEST\n' + tail)
    _load(gui, calculation)

    text = _monitor_text(gui)
    assert state in text
    assert 'No plot data.' not in text
    assert 'iprint not high enough' not in text
    assert not gui.monitor_plot_widgets


def test_explicit_scf_print_level_is_not_blended_with_general_level(gui, calculation):
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('io.iprint 0\nio.iprint_sc 1\n')
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES)
    _load(gui, calculation)

    assert 'No SCF iteration history' in _monitor_text(gui)
    assert 'disabled' not in _monitor_text(gui)


def test_low_print_summary_updates_and_is_replaced_when_plots_arrive(gui, calculation):
    out = calculation / 'Conquest_out'
    out.write_text(LOW_PRINT_LINES)
    _load(gui, calculation)

    out.write_text(LOW_PRINT_LINES + 'Harris-Foulkes energy = -34.0 Ha\n')
    gui.update_monitor_dashboard()
    assert '-34.0 Ha' in _monitor_text(gui)

    out.write_text(LOW_PRINT_LINES + SCF_LINES)
    gui.update_monitor_dashboard()
    assert gui.monitor_plot_widgets
    assert 'Last completed SCF:' not in _monitor_text(gui)


def test_summary_status_updates_when_a_gui_run_ends_without_new_output(gui, calculation):
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES)
    _load(gui, calculation)
    gui._run_active = True
    gui.results_label.setText('Running...')
    gui.update_monitor_dashboard()
    assert 'Running...' in _monitor_text(gui)

    gui.results_label.setText('Finished Successfully.')
    gui.on_run_finished()

    assert 'Finished Successfully.' in _monitor_text(gui)


@pytest.mark.parametrize('run_type, explanation', [('cg', 'No convergence history'),
                                                 ('md', 'md.stats')])
def test_no_history_explanation_follows_the_run_type(gui, calculation, run_type, explanation):
    _set_run_type(calculation, run_type)
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('IO.Iprint 0\n')
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES)
    _load(gui, calculation)

    assert explanation in _monitor_text(gui)
    assert 'IO.Iprint_SC 1' not in _monitor_text(gui)


def test_results_say_not_started_without_an_output(gui, calculation):
    _load(gui, calculation)
    assert gui.results_label.text() == "Simulation not started."


def test_a_finished_run_is_not_polled(gui, calculation):
    (calculation / 'Conquest_out').write_text(SCF_LINES + FINISHED_TAIL)
    _load(gui, calculation)

    assert not gui.monitor_timer.isActive()
    assert gui.results_label.text() == "Simulation finished."


def test_polling_stops_when_the_run_finishes(gui, calculation):
    out = calculation / 'Conquest_out'
    out.write_text(SCF_LINES)
    _load(gui, calculation)

    assert gui.monitor_timer.isActive()
    assert "not finished" in gui.results_label.text()

    out.write_text(SCF_LINES + FINISHED_TAIL)
    gui.update_monitor_dashboard()

    assert not gui.monitor_timer.isActive()
    assert gui.results_label.text() == "Simulation finished."


def test_an_aborted_run_is_reported(gui, calculation):
    (calculation / 'Conquest_out').write_text(SCF_LINES + ABORTED_TAIL)
    _load(gui, calculation)

    assert not gui.monitor_timer.isActive()
    assert "error" in gui.results_label.text()


def test_a_stale_end_marker_is_ignored_while_a_run_is_active(gui, calculation):
    # The previous run's output is only truncated once the new process starts.
    (calculation / 'Conquest_out').write_text(SCF_LINES + FINISHED_TAIL)
    _load(gui, calculation)

    gui._run_active = True
    gui.results_label.setText("Running...")
    gui.monitor_timer.start(30000)
    gui.update_monitor_dashboard()

    # The run thread owns the Results box while CONQUEST is running.
    assert gui.monitor_timer.isActive()
    assert gui.results_label.text() == "Running..."

    # ...and its summary, exit code included, is kept afterwards.
    gui.results_label.setText("Running... | Finished Successfully.")
    gui.on_run_finished()
    assert not gui.monitor_timer.isActive()
    assert gui.results_label.text() == "Running... | Finished Successfully."


def test_an_unchanged_output_is_not_replotted(gui, calculation):
    out = calculation / 'Conquest_out'
    out.write_text(SCF_LINES)
    _load(gui, calculation)
    first = list(gui.monitor_plot_widgets)
    assert first

    gui.update_monitor_dashboard()
    assert gui.monitor_plot_widgets == first

    out.write_text(SCF_LINES + "    PulayMixSC: Pulay iteration 4 residual: 1.0E-05\n")
    gui.update_monitor_dashboard()
    assert gui.monitor_plot_widgets != first

    # "Refresh Now" always redraws.
    second = list(gui.monitor_plot_widgets)
    gui.refresh_monitor_btn.click()
    assert gui.monitor_plot_widgets != second


def test_polling_stops_when_a_gui_run_ends_without_an_end_marker(gui, calculation):
    (calculation / 'Conquest_out').write_text(SCF_LINES)
    _load(gui, calculation)

    gui._run_active = True
    gui.monitor_timer.start(30000)
    gui.results_label.setText("Running... | Terminated or Crashed (Exit Code: -15).")
    gui.on_run_finished()

    assert not gui.monitor_timer.isActive()
    assert "Exit Code: -15" in gui.results_label.text()


def _write_trajectory(path, n_frames):
    from ase import Atoms
    from ase.io import write

    frames = [
        Atoms('Si2', positions=[(0, 0, 0), (1.0 + 0.1 * i, 1.0, 1.0)],
              cell=[5.0, 5.0, 5.0], pbc=True)
        for i in range(n_frames)
    ]
    write(str(path), frames, format='extxyz')


@pytest.fixture
def md_calculation(calculation):
    text = (calculation / 'Conquest_input').read_text()
    (calculation / 'Conquest_input').write_text(
        text.replace('AtomMove.TypeOfRun static', 'AtomMove.TypeOfRun md'))
    (calculation / 'Conquest_out').write_text("    MD run starting\n")
    _write_trajectory(calculation / 'trajectory.xyz', 2)
    return calculation


def _bump_mtime(path):
    # Filesystems with coarse timestamps could otherwise hide a rewrite.
    info = os.stat(path)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000_000))


def test_trajectory_grows_while_the_run_is_going(gui, md_calculation):
    trajectory = md_calculation / 'trajectory.xyz'
    _load(gui, md_calculation)
    assert len(gui.current_trajectory) == 2
    assert gui.frame_slider.value() == 0

    _write_trajectory(trajectory, 3)
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()

    # A user looking at an earlier frame is left there.
    assert len(gui.current_trajectory) == 3
    assert gui.frame_slider.maximum() == 2
    assert gui.frame_slider.value() == 0

    gui.frame_slider.setValue(2)
    _write_trajectory(trajectory, 4)
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()

    # ...but one watching the newest frame keeps following it.
    assert gui.frame_slider.maximum() == 3
    assert gui.frame_slider.value() == 3
    assert gui.frame_label.text() == "Frame: 3"


def test_a_rewritten_trajectory_with_as_many_frames_replaces_the_old(gui, md_calculation):
    """Another run of the same length was ignored."""
    from ase.io import write
    trajectory = md_calculation / 'trajectory.xyz'
    _load(gui, md_calculation)
    first = gui.current_trajectory[1].positions.copy()
    frames = [frame.copy() for frame in gui.current_trajectory]
    for frame in frames:
        frame.positions[1, 0] += 0.5
    write(str(trajectory), frames, format='extxyz')
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()
    assert len(gui.current_trajectory) == 2
    assert gui.current_trajectory[1].positions[1, 0] == pytest.approx(first[1, 0] + 0.5)


def test_trajectory_appears_once_a_second_frame_is_written(gui, md_calculation):
    trajectory = md_calculation / 'trajectory.xyz'
    _write_trajectory(trajectory, 1)
    _load(gui, md_calculation)
    assert gui.current_trajectory is None
    assert not gui.frame_slider.isEnabled()

    _write_trajectory(trajectory, 2)
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()

    assert gui.frame_slider.isEnabled()
    assert gui.frame_slider.value() == 1


def test_slider_and_live_trajectory_updates_keep_the_camera(gui, md_calculation, monkeypatch):
    _load(gui, md_calculation)
    updates = []
    monkeypatch.setattr(gui, 'render_structure',
                        lambda frame=0, preserve_view=False:
                        updates.append((frame, preserve_view)))

    gui.frame_slider.setValue(1)
    trajectory = md_calculation / 'trajectory.xyz'
    _write_trajectory(trajectory, 3)
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()

    assert updates == [(1, True), (2, True)]

    _load(gui, md_calculation)
    # An explicit load still fits the newly loaded structure.
    assert updates[-1] == (0, False)


def test_md_stats_remain_plottable_with_zero_print_level(gui, md_calculation):
    with (md_calculation / 'Conquest_input').open('a') as stream:
        stream.write('IO.Iprint 0\n')
    (md_calculation / 'md.stats').write_text(
        "step pe ke h' t p\n1 -100.0 1.0 -99.0 300.0 1.0\n"
        "2 -100.1 1.1 -99.0 310.0 1.1\n")
    _load(gui, md_calculation)

    assert len(gui.monitor_plot_widgets) == 2
    assert 'Updated' in gui.monitor_status_label.text()
    assert 'No MD history' not in _monitor_text(gui)


@pytest.mark.parametrize('value', ['F', 'false', '.FALSE.', 'n', 'No'])
@pytest.mark.parametrize('print_level', [0, 2, 3])
def test_non_self_consistent_panel_explains_absent_history(gui, calculation, value, print_level):
    from pathlib import Path

    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write(f'mInE.sElFcOnSiStEnT {value}\nIO.Iprint {print_level}\n')
    fixture = Path(__file__).with_name('monitoring_data') / 'rocksalt-bands.out'
    (calculation / 'Conquest_out').write_text(fixture.read_text())
    _load(gui, calculation)
    text = _monitor_text(gui)

    assert 'Non-self-consistent static calculation' in text
    assert 'SCF iteration history is not expected for a non-self-consistent run.' in text
    assert 'No SCF iteration history' not in text
    assert 'IO.Iprint_SC 1' not in text
    assert 'Simulation finished.' in text
    assert '-248.891905446187735 Ha' in text
    assert '-248.757266057106364 Ha' in text
    assert '7.692 seconds' in text
    assert '677.853 MB' in text
    assert not gui.monitor_plot_widgets


@pytest.mark.parametrize('value', [None, 'T', 'true', '.TRUE.', 'y', 'Yes'])
def test_self_consistency_default_and_true_spellings(gui, calculation, value):
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('IO.Iprint 2\n')
        if value is not None:
            stream.write(f'mine.selfconsistent {value}\n')
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES + FINISHED_TAIL)
    _load(gui, calculation)
    text = _monitor_text(gui)
    assert 'Static calculation' in text
    assert 'Non-self-consistent static calculation' not in text
    assert 'No SCF iteration history' in text


@pytest.mark.parametrize('rms, label', [('', 'Residual'), ('RMS ', 'RMS Residual')])
def test_scf_axis_label_matches_printed_residual(gui, calculation, rms, label):
    (calculation / 'Conquest_out').write_text(
        f'PulayMixSC: Pulay iteration 1 {rms}residual: 0.14583E-02\n' + FINISHED_TAIL)
    _load(gui, calculation)
    plot = gui.monitor_plot_widgets[0]
    assert plot.getAxis('left').labelText == label
    assert gui.results_label.text() == 'Simulation finished.'
    assert not gui.monitor_timer.isActive()


def test_sqnm_dashboard_plots_and_refreshes_trajectory(gui, calculation, monkeypatch):
    from pathlib import Path

    _set_run_type(calculation, 'SQNM')
    with (calculation / 'Conquest_input').open('a') as stream:
        stream.write('IO.Iprint 2\n')
    fixture = Path(__file__).with_name('monitoring_data') / 'phenol-sqnm.out'
    (calculation / 'Conquest_out').write_text(fixture.read_text())
    refreshed = []
    monkeypatch.setattr(gui, 'refresh_trajectory', refreshed.append)
    _load(gui, calculation)

    # load_data already loads the trajectory and skips a second read.
    assert refreshed == []
    gui.update_monitor_dashboard(force=True)
    assert refreshed == [str(calculation)]
    assert len(gui.monitor_plot_widgets) == 2
    energy, force = gui.monitor_plot_widgets
    assert energy.getAxis('bottom').labelText == 'Optimization Step'
    assert force.getAxis('bottom').labelText == 'Optimization Step'
    x, y = energy.listDataItems()[0].getData()
    assert list(x) == list(range(6))
    assert len(y) == 6
    assert 'sqnm' in gui.monitor_status_label.text()
    assert gui.results_label.text() == 'Simulation finished.'
    assert not gui.monitor_timer.isActive()

    first = list(gui.monitor_plot_widgets)
    gui.refresh_monitor_btn.click()
    assert gui.monitor_plot_widgets != first
    assert refreshed == [str(calculation), str(calculation)]


def test_sqnm_summary_names_the_actual_method(gui, calculation):
    _set_run_type(calculation, 'sqnm')
    (calculation / 'Conquest_out').write_text(LOW_PRINT_LINES + FINISHED_TAIL)
    _load(gui, calculation)
    assert 'Geometry optimization (SQNM)' in _monitor_text(gui)


def test_low_print_geometry_dashboard_has_force_plot(gui, calculation):
    _set_run_type(calculation, 'cg')
    (calculation / 'Conquest_out').write_text(
        'CG step: 1 TotalEnergy: -10.0 Ha\n'
        'force: Maximum force : 0.1(Ha/a0)\n' + FINISHED_TAIL)
    _load(gui, calculation)
    assert len(gui.monitor_plot_widgets) == 2
    force = gui.monitor_plot_widgets[1]
    assert force.getAxis('left').labelText == 'Max Force (Ha/a0)'


def test_sqnm_refresh_picks_up_new_trajectory_frames(gui, md_calculation):
    path = md_calculation / 'Conquest_input'
    path.write_text(path.read_text().replace('AtomMove.TypeOfRun md', 'AtomMove.TypeOfRun sqnm'))
    _load(gui, md_calculation)
    assert len(gui.current_trajectory) == 2
    gui.frame_slider.setValue(1)
    trajectory = md_calculation / 'trajectory.xyz'
    _write_trajectory(trajectory, 3)
    _bump_mtime(trajectory)
    gui.update_monitor_dashboard()
    assert len(gui.current_trajectory) == 3
    assert gui.frame_slider.value() == 2


def test_a_relative_input_path_finds_its_output(gui, calculation, monkeypatch):
    (calculation / 'Conquest_out').write_text(SCF_LINES + FINISHED_TAIL)
    monkeypatch.chdir(calculation.parent)
    gui.input_path_edit.setText(f'{calculation.name}/Conquest_input')
    for _ in range(2):
        gui.load_data()
        assert gui.monitor_plot_widgets
        assert gui.results_label.text() == 'Simulation finished.'


def test_an_unreadable_trajectory_is_reported(gui, calculation):
    (calculation / 'trajectory.xsf').write_text('ANIMSTEPS 2\nCRYSTAL\nnonsense\n')
    gui.input_path_edit.setText(str(calculation / 'Conquest_input'))
    gui.load_data()
    assert gui.frame_label.text().startswith('trajectory.xsf cannot be read')
    assert not gui.frame_slider.isEnabled()


# What the window says about its input.

def test_files_follow_the_selected_input(gui, calculation):
    """The structure is the one the selected input names, in its units."""
    cell = '10 0 0\n0 10 0\n0 0 10\n1\n5.0 5.0 5.0 1 T T T\n'
    (calculation / 'other.dat').write_text(cell)
    (calculation / 'input_2').write_text(
        'IO.Coordinates other.dat\nIO.FractionalAtomicCoords F\nGeneral.DistanceUnits Ang\n'
        '%block ChemicalSpeciesLabel\n1 28.0 Si\n%endblock\n')
    gui.input_path_edit.setText(str(calculation / 'input_2'))
    gui.load_data()
    assert gui.coords_path_edit.text() == str(calculation / 'other.dat')
    coords = gui.last_loaded_data['coords']
    assert coords['coordinates_are_fractional'] is False
    assert coords['coordinate_units'] == 'angstrom'


def test_an_unreadable_file_is_named_and_the_rest_is_shown(gui, calculation):
    (calculation / 'coords.dat').write_text('one\ntwo\nthree\nfour\n')
    (calculation / 'Si.ion').write_text('cut')
    _load(gui, calculation)
    text = gui.sys_info_text.toPlainText()
    assert 'coords.dat is not a CONQUEST coordinate file' in text
    assert 'Si.ion is not' in text
    assert gui.params_tree.topLevelItemCount() > 0


@pytest.mark.parametrize('settings, line', [
    ('Diag.MPMesh T\nDiag.MPMeshX 3\nDiag.MPMeshY 2\nDiag.GammaCentred T\n',
     'K-Point Grid: 3x2x1 (Gamma-centered)'),
    ('Diag.KspaceLines T\nDiag.NumKptLines 4\nDiag.NumKpts 5\n', 'K-Points: 4 lines of 5'),
    ('Diag.NumKpts 3\n', 'K-Points: 3, listed in the input or Gamma'),
])
def test_the_kpoints_are_described_as_conquest_takes_them(settings, line, tmp_path):
    (tmp_path / 'Conquest_input').write_text(settings)
    data = combine_data(str(tmp_path / 'Conquest_input'), '', [])
    assert line in system_information(data, load_default_inputs()).splitlines()


def test_two_species_of_one_element_keep_their_own_basis(tmp_path):
    from conquest_tools.io.ion import IonData
    (tmp_path / 'Conquest_input').write_text(
        'General.PAOFromFiles T\n'
        '%block ChemicalSpeciesLabel\n1 28.0 Si_1 small.ion\n2 28.0 Si_2 large.ion\n%endblock\n'
        '%block Si_1\nAtom.LFDRange 5.0\n%endblock\n')
    data = combine_data(str(tmp_path / 'Conquest_input'), '', [])
    pao = {'is_pol': 0}
    data['ion_files'] = {
        'large.ion': IonData(symbol='Si', paos=[{'z': 2, **pao}, {'z': 1, 'is_pol': 1}]),
        'small.ion': IonData(symbol='Si', paos=[{'z': 1, **pao}])}
    text = system_information(data, load_default_inputs())
    assert 'Si_1: Mass=28.0, LFD Range=5.0, Basis=SZ (minimal), Ion=small.ion' in text
    assert 'Basis=DZP (medium), Ion=large.ion' in text


def test_a_species_has_one_group_whatever_its_parameters():
    """A dot in the name of a parameter used to start a species of its own."""
    user = {'ChemicalSpecies.Si.LFDRange': '5', 'ChemicalSpecies.Si.Mesh.Size': '3'}
    assert parameter_groups(user, {}) == {
        'ChemicalSpecies.Si': [('LFDRange', '5', 'User'), ('Mesh.Size', '3', 'User')]}


def test_a_viewer_that_cannot_open_says_so(gui, calculation, monkeypatch):
    shown = []
    monkeypatch.setattr('conquest_gui.gui.QMessageBox.critical',
                        lambda parent, title, text: shown.append((title, text)))
    def broken(viewer_class):
        raise RuntimeError('no such backend')
    monkeypatch.setattr(gui, '_show_viewer', broken)
    _load(gui, calculation)
    gui.open_pdos_gui()
    assert shown == [('Cannot open the PDOS viewer', 'no such backend')]


def test_an_mpi_command_with_an_open_quote_is_reported(gui, calculation):
    _load(gui, calculation)
    gui.config['mpi_command'] = 'mpirun "--host'
    gui.run_simulation()
    assert 'mpi_command' in gui.results_label.text()
    assert gui.run_thread is None


def test_a_second_calculation_does_not_keep_the_files_of_the_first(gui, calculation, tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    for name in ('Conquest_input', 'coords.dat'):
        (other / name).write_text((calculation / name).read_text().replace('10.0', '12.0'))
    _load(gui, calculation)
    _load(gui, other)
    assert gui.coords_path_edit.text() == str(other / 'coords.dat')
    assert gui.ion_dir_edit.text() == str(other)
    # A file the user chose stays.
    chosen = str(calculation / 'coords.dat')
    gui.coords_path_edit.setText(chosen)
    _load(gui, other)
    assert gui.coords_path_edit.text() == chosen


def test_only_conquest_input_can_be_run(gui, calculation):
    """CONQUEST reads no other file name, and would run the one that is there."""
    (calculation / 'Conquest_input.nscf').write_text((calculation / 'Conquest_input').read_text())
    gui.input_path_edit.setText(str(calculation / 'Conquest_input.nscf'))
    gui.load_data()
    gui.run_simulation()
    assert 'only reads a file named Conquest_input' in gui.results_label.text()
    assert gui.run_thread is None


def test_the_plots_of_the_previous_run_are_not_shown_for_the_new_one(gui, calculation):
    (calculation / 'Conquest_out').write_text(SCF_LINES + FINISHED_TAIL)
    _load(gui, calculation)
    assert gui.monitor_plot_widgets
    output = gui.get_output_file_path()
    gui._run_active = True
    gui._old_output = gui._files_signature([output])
    gui.update_monitor_dashboard(force=True)
    assert not gui.monitor_plot_widgets and 'Waiting' in gui.monitor_status_label.text()
    (calculation / 'Conquest_out').write_text(SCF_LINES)
    gui.update_monitor_dashboard(force=True)
    assert gui.monitor_plot_widgets
    gui._run_active = False
