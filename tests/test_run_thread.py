"""Launching CONQUEST from the main window, with a script in place of mpirun."""
import json
import stat
import sys
import time

import psutil
import pytest

from conquest_gui import run_thread
from conquest_gui.config import DEFAULTS, launch_command, load_config
from conquest_gui.run_thread import RunThread

pytestmark = pytest.mark.skipif(sys.platform == 'win32', reason='needs a shell')


@pytest.fixture
def launch(qtbot, tmp_path):
    """Run a shell script as the launcher; returns what the thread reported."""
    output = tmp_path / 'Conquest_out'

    def run(script=None, stop=False):
        launcher = tmp_path / 'launcher'
        if script is not None:
            launcher.write_text('#!/bin/sh\n' + script)
            launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
        thread = RunThread([str(launcher)], str(tmp_path), str(output), '2')
        lines, results = [], []
        thread.log_signal.connect(lines.append)
        thread.result_signal.connect(results.append)
        with qtbot.waitSignal(thread.finished, timeout=20000):
            thread.start()
            if stop:
                qtbot.waitUntil(lambda: 'started' in lines, timeout=10000)
                thread.stop()
        thread.wait()
        return lines, results

    return output, run


def test_a_launcher_that_is_missing_keeps_the_previous_output(launch):
    output, run = launch
    output.write_text('hours of work\n')

    lines, results = run()

    assert output.read_text() == 'hours of work\n'
    assert lines == []
    assert len(results) == 1 and results[0].startswith('Cannot launch')


def test_only_the_output_of_the_new_run_is_relayed(launch):
    output, run = launch
    output.write_text('an earlier run\n')

    lines, results = run(
        'echo "threads $OMP_NUM_THREADS" > Conquest_out\n'
        'sleep 0.3\necho "Total energy -1.0 Ha" >> Conquest_out\necho "last" >> Conquest_out\n'
        'echo "some ERROR of mpirun"\n')

    assert [line for line in lines if not line.startswith('STDOUT')] == [
        'threads 2', 'Total energy -1.0 Ha', 'last']
    assert 'STDOUT: some ERROR of mpirun' in lines
    assert results[-1] == 'Finished successfully.'


def test_a_run_that_fails_before_writing_keeps_the_previous_output(launch):
    output, run = launch
    output.write_text('hours of work\n')

    lines, results = run('exit 3\n')

    assert output.read_text() == 'hours of work\n'
    assert lines == []
    assert results == ['Terminated or crashed (exit code: 3).']


def test_a_run_can_be_stopped(launch):
    _, run = launch
    _, results = run('echo started > Conquest_out\nexec sleep 30\n', stop=True)
    assert results == ['Stopped (exit code: -15).']


def test_stopping_reaches_the_processes_of_the_launcher(launch, tmp_path):
    """mpirun used to be the only one asked to end."""
    _, run = launch
    run('sleep 30 &\necho $! > child\necho started > Conquest_out\nwait\n', stop=True)
    child = int((tmp_path / 'child').read_text())
    for _ in range(50):
        if not psutil.pid_exists(child) or psutil.Process(child).status() == 'zombie':
            return
        time.sleep(0.1)
    pytest.fail('the child of the launcher is still running')


def test_a_run_that_ignores_the_request_is_killed(launch, monkeypatch):
    monkeypatch.setattr(run_thread, 'STOP_GRACE_SECONDS', 0.3)
    _, run = launch
    _, results = run("trap '' TERM\necho started > Conquest_out\n"
                     "while true; do sleep 0.1; done\n", stop=True)
    assert results == ['Stopped (exit code: -9).']


def test_a_stop_asked_before_the_process_exists_is_not_lost(qtbot, tmp_path):
    thread = RunThread(['sleep', '30'], str(tmp_path), str(tmp_path / 'Conquest_out'))
    results = []
    thread.result_signal.connect(results.append)
    with qtbot.waitSignal(thread.finished, timeout=20000):
        thread.stop()
        thread.start()
    thread.wait()
    assert results == ['Stopped (exit code: -15).']


def test_what_the_launcher_says_is_shown(launch):
    """Only lines with the word "error" were."""
    _, run = launch
    lines, _ = run('echo "There are not enough slots available" >&2\nexit 1\n')
    assert lines == ['STDOUT: There are not enough slots available']


# The settings file.

@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.chdir(tmp_path)
    user = tmp_path / 'home' / '.config' / 'conquest-gui' / 'config.json'
    user.parent.mkdir(parents=True)
    return user


@pytest.mark.parametrize('text', ['{\"executable\": ', '["Conquest"]'])
def test_a_settings_file_that_cannot_be_read_is_named_and_passed_over(home, tmp_path, capsys, text):
    home.write_text(text)
    (tmp_path / 'config.json').write_text('{"executable": "/opt/Conquest"}')
    assert load_config()['executable'] == '/opt/Conquest'
    assert str(home) in capsys.readouterr().err
    assert home.read_text() == text


def test_the_example_is_copied_once_and_gives_the_defaults(home):
    assert load_config() == DEFAULTS
    assert json.loads(home.read_text()) == DEFAULTS


@pytest.mark.parametrize('mpi_command, expected', [
    ('mpirun', ['mpirun', '-n', '4', 'Conquest']),
    ('srun --exclusive', ['srun', '--exclusive', '-n', '4', 'Conquest']),
    ('', ['Conquest']),
])
def test_launch_command(mpi_command, expected):
    assert launch_command({**DEFAULTS, 'mpi_command': mpi_command}, '4') == expected


def test_paths_in_the_home_directory(home, tmp_path):
    command = launch_command({'mpi_command': '~/bin/mpirun', 'executable': '~/My Codes/Conquest'}, 2)
    assert command == [str(tmp_path / 'home/bin/mpirun'), '-n', '2',
                       str(tmp_path / 'home/My Codes/Conquest')]


def test_stop_reaches_what_outlives_the_launcher(launch, tmp_path):
    """mpirun may be gone before the processes it started."""
    _, run = launch
    begin = time.monotonic()
    run('sleep 30 &\necho $! > child\necho started > Conquest_out\nsleep 0.5\n', stop=True)
    assert time.monotonic() - begin < 15
    child = int((tmp_path / 'child').read_text())
    assert not psutil.pid_exists(child) or psutil.Process(child).status() == 'zombie'


def test_stop_after_the_launcher_has_ended(launch, qtbot, tmp_path):
    """What it started keeps the thread waiting, so it must still hear Stop."""
    launcher = tmp_path / 'launcher'
    launcher.write_text('#!/bin/sh\nsleep 30 &\necho $! > child\n')
    launcher.chmod(0o755)
    thread = RunThread([str(launcher)], str(tmp_path), str(tmp_path / 'Conquest_out'))
    with qtbot.waitSignal(thread.finished, timeout=15000):
        thread.start()
        qtbot.waitUntil((tmp_path / 'child').exists, timeout=5000)
        qtbot.wait(1000)
        thread.stop()
    thread.wait()


def test_a_launcher_that_writes_nothing_is_no_success(launch):
    """It was reported as "Finished successfully." over the old output."""
    output, run = launch
    output.write_text('an earlier run\n')
    _, results = run('exit 0\n')
    assert results[0].startswith('Ended without writing Conquest_out')


def test_a_stopped_run_is_stopped_whatever_its_exit_code(launch):
    _, run = launch
    _, results = run("trap 'exit 0' TERM\necho started > Conquest_out\n"
                     "while true; do sleep 0.1; done\n", stop=True)
    assert results == ['Stopped (exit code: 0).']
