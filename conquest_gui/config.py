"""The settings file of the main window: which programs it launches, and how."""

import json
import os
import shlex
import shutil
import sys

DEFAULTS = {
    'executable': 'Conquest',
    'mpi_command': 'mpirun',
    'default_mpi_processes': 4,
    'default_omp_threads': 1,
}

_PACKAGE = os.path.dirname(__file__)


def user_config_path():
    return os.path.expanduser('~/.config/conquest-gui/config.json')


def config_paths():
    """Where ``config.json`` is looked for; the first that can be read is used."""
    return (user_config_path(), os.path.join(os.getcwd(), 'config.json'),
            os.path.join(_PACKAGE, 'config.json'))


def load_config():
    """The settings, with the defaults for what the file does not give.

    Without any file, the example is copied to the user's configuration
    directory, so that there is one to edit.
    """
    config = dict(DEFAULTS)
    for path in config_paths():
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding='utf-8') as handle:
                settings = json.load(handle)
            if not isinstance(settings, dict):
                raise ValueError('it does not hold a set of "name": value pairs')
        except (OSError, ValueError) as error:
            print(f'{path} is ignored, it cannot be read: {error}', file=sys.stderr)
            continue
        config.update(settings)
        return config
    if os.path.exists(user_config_path()):
        return config

    try:
        os.makedirs(os.path.dirname(user_config_path()), exist_ok=True)
        shutil.copy2(os.path.join(_PACKAGE, 'config.json.example'), user_config_path())
    except OSError as error:
        print(f'Cannot create {user_config_path()}: {error}', file=sys.stderr)
    return config


def launch_command(config, processes, efficiency_cores=False):
    """The command that starts CONQUEST, as a list of arguments.

    ``mpi_command`` can have options of its own.  When it is empty CONQUEST is
    started directly, on one process.
    """
    command = [os.path.expanduser(part) for part in shlex.split(config['mpi_command'] or '')]
    if command:
        # mpirun, mpiexec and srun all take -n.
        command += ['-n', str(processes)]
    if efficiency_cores:
        command += ['taskpolicy', '-b']
    return [*command, os.path.expanduser(config['executable'])]
