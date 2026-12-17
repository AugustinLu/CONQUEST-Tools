"""The documented conquest-basis API and headless --save path."""
import os
import subprocess
import sys

from conquest_tools.io.ion import parse_ion_file

ION_FILE = os.path.join(os.path.dirname(__file__), 'test_si_cubic', 'Si.ion')
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_documented_python_api_works():
    ion = parse_ion_file(ION_FILE)

    assert ion.symbol == 'Si'
    assert ion.mass > 0.0
    assert ion.valence_charge > 0.0
    assert len(ion.paos) > 0


def test_save_runs_without_a_display(tmp_path):
    """--save exists for headless machines, so it must not need a Qt display."""
    environment = dict(os.environ)
    environment.pop('DISPLAY', None)
    environment['QT_QPA_PLATFORM'] = 'minimal'
    environment['MPLBACKEND'] = 'Agg'
    # Run the checkout under test, not whatever copy the environment has
    # installed: the subprocess starts in tmp_path, away from the repository.
    environment['PYTHONPATH'] = os.pathsep.join(
        filter(None, [REPO_ROOT, environment.get('PYTHONPATH')]))

    result = subprocess.run(
        [sys.executable, '-m', 'conquest_gui.basis_main', ION_FILE, '--save'],
        cwd=tmp_path, capture_output=True, text=True, env=environment,
    )

    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'Si_PAOs.png').exists()
