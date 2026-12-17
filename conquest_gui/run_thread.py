"""Threads of the main window: the CONQUEST process and the resource monitor."""

import os
import signal
import subprocess
import threading
import time

import psutil
from PySide6.QtCore import QThread, Signal


class ResourceMonitor(QThread):
    """Emits the CPU, memory and disk use of the machine every second."""

    update_stats = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self._stopped = threading.Event()

    def run(self):
        while not self._stopped.is_set():
            cpu = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory().percent
            disk = psutil.disk_usage('/').percent
            self.update_stats.emit(f'CPU: {cpu}%', f'Memory: {memory}%', f'Disk: {disk}%')
            self._stopped.wait(1.0)

    def stop(self):
        self._stopped.set()


#: How long a run that was asked to end may take before it is killed.
STOP_GRACE_SECONDS = 5.0


def _file_state(path):
    """What changes when a file is written again; ``None`` if it is absent."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def _signal_group(process, signal_number):
    """Send a signal to ``process`` and to all the processes it started.

    Returns whether any of them is left; signal 0 only asks.
    """
    try:
        if hasattr(os, 'killpg'):
            # The process leads its group, whose number is its own.
            os.killpg(process.pid, signal_number)
        elif process.poll() is None:
            if signal_number:
                process.terminate()
        else:
            return False
    except (ProcessLookupError, PermissionError):
        # macOS refuses when only zombies are left of a group.
        return False
    return True


class RunThread(QThread):
    """Runs one CONQUEST calculation and relays its output file line by line.

    The output of an earlier run is left alone: CONQUEST replaces it when it
    starts, and a launch that fails (a missing ``mpirun``, say) keeps it.
    """

    log_signal = Signal(str)
    result_signal = Signal(str)

    def __init__(self, command, directory, output_path, omp_threads='1'):
        super().__init__()
        self.command = command
        self.directory = directory
        self.output_path = output_path
        self.omp_threads = str(omp_threads)
        self._stop_requested = threading.Event()
        self._ended = threading.Event()

    def stop(self):
        """Ask the run to end; :meth:`run` returns once it has."""
        self._stop_requested.set()

    def _stop_when_asked(self, process):
        """End the launcher and everything it started, politely first.

        The launcher may end before what it started, so the group is what
        counts, and it is watched until the run is over.
        """
        while not self._stop_requested.wait(0.1):
            if self._ended.is_set():
                return
        _signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + STOP_GRACE_SECONDS
        while time.monotonic() < deadline:
            process.poll()  # or it stays in the group, as a zombie
            if not _signal_group(process, 0):
                return
            time.sleep(0.1)
        _signal_group(process, getattr(signal, 'SIGKILL', signal.SIGTERM))

    def run(self):
        before = _file_state(self.output_path)
        try:
            process = subprocess.Popen(
                self.command, cwd=self.directory,
                env={**os.environ, 'OMP_NUM_THREADS': self.omp_threads},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors='replace',
                # A process group of its own, so that stopping reaches the
                # MPI processes and not this program.
                start_new_session=True)
        except (OSError, ValueError) as error:
            self.result_signal.emit(f'Cannot launch {self.command[0]}: {error}')
            return
        stopper = threading.Thread(target=self._stop_when_asked, args=(process,),
                                   daemon=True)
        stopper.start()
        follower = threading.Thread(target=self._follow_output, args=(process, before),
                                    daemon=True)
        follower.start()
        # What mpirun and the system print; CONQUEST writes to its output file.
        for line in process.stdout:
            if line.strip():
                self.log_signal.emit(f'STDOUT: {line.strip()}')
        code = process.wait()
        self._ended.set()
        follower.join()
        stopper.join()

        # A launcher that handles the request may still exit with 0; and one
        # that exits with 0 may not have run CONQUEST at all.
        if self._stop_requested.is_set():
            self.result_signal.emit(f'Stopped (exit code: {code}).')
        elif code == 0 and _file_state(self.output_path) in (None, before):
            self.result_signal.emit(
                f'Ended without writing {os.path.basename(self.output_path)} '
                '(exit code: 0); the results shown are not of a new run.')
        elif code == 0:
            self.result_signal.emit('Finished successfully.')
        else:
            self.result_signal.emit(f'Terminated or crashed (exit code: {code}).')

    def _follow_output(self, process, before):
        """Relay the output file from the moment the new run writes it."""
        while _file_state(self.output_path) in (None, before):
            if process.poll() is not None:
                break
            time.sleep(0.1)
        if _file_state(self.output_path) in (None, before):
            return

        with open(self.output_path, encoding='utf-8', errors='replace') as handle:
            ended = False
            while True:
                line = handle.readline()
                if line:
                    self._relay(line)
                elif ended:
                    return
                else:
                    # One more pass once the process is gone reads its last lines.
                    ended = process.poll() is not None
                    if not ended:
                        time.sleep(0.1)

    def _relay(self, line):
        line = line.strip()
        self.log_signal.emit(line)
        if 'Total energy' in line:
            self.result_signal.emit(f'Running... {line}')
