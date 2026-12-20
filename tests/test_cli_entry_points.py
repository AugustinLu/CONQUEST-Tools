"""The three viewers should agree on how a target is given on the command line."""
import importlib
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("module_name", [
    "conquest_gui.bands_main", "conquest_gui.pdos_main", "conquest_gui.potential_gui",
])
def test_viewers_accept_an_optional_calculation_directory(module_name, monkeypatch, tmp_path):
    module = importlib.import_module(module_name)
    loaded = []

    class FakeWindow:
        def __init__(self, *args, **kwargs):
            pass

        def show(self):
            pass

        def load_directory_path(self, directory):
            loaded.append(directory)

    fake_app = lambda parser, arguments: type("App", (), {"exec": lambda self: 0})()
    monkeypatch.setattr(module, "application", fake_app)
    if "bands" in module_name:
        window_attr = "BandStructureWindow"
    elif "pdos" in module_name:
        window_attr = "PDOSGUI"
    else:
        window_attr = "PotentialGUI"
    monkeypatch.setattr(module, window_attr, FakeWindow)
    monkeypatch.setattr(module.sys, "argv", ["viewer", str(tmp_path)])
    monkeypatch.setattr(module.sys, "exit", lambda code: None)

    module.main()

    assert loaded == [str(tmp_path)]


@pytest.mark.parametrize("name", ["main", "bands_main", "pdos_main", "basis_main",
                                  "ldos_main", "potential_gui"])
def test_a_misspelt_option_is_refused_and_qt_keeps_its_own(name):
    """It used to be handed to Qt, which ignored it."""
    code = f"from conquest_gui.{name} import main; main(['-style=fusion', '--broadning=1'])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=120, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert result.returncode == 2
    assert result.stderr.strip().endswith("unrecognized arguments: --broadning=1")


def test_the_web_engine_files_of_conda_on_windows_are_named(tmp_path, monkeypatch):
    """The process that draws the 3D view does not find them by itself."""
    from conquest_gui import _app

    library, pyside = tmp_path / 'Library', tmp_path / 'PySide6'
    resources = library / 'share' / 'qt6' / 'resources'
    locales = library / 'share' / 'qt6' / 'translations' / 'qtwebengine_locales'
    for folder in (pyside, resources, locales, library / 'lib' / 'qt6'):
        folder.mkdir(parents=True)
    assert _app.conda_webengine_files(str(tmp_path), str(pyside)) == {}

    (library / 'lib' / 'qt6' / 'QtWebEngineProcess.exe').touch()
    files = _app.conda_webengine_files(str(tmp_path), str(pyside))
    assert files == {'QTWEBENGINE_RESOURCES_PATH': str(resources),
                     'QTWEBENGINE_LOCALES_PATH': str(locales)}

    # The PySide6 of pip has its own, also inside a conda environment.
    (pyside / 'QtWebEngineProcess.exe').touch()
    assert _app.conda_webengine_files(str(tmp_path), str(pyside)) == {}


def test_the_sandbox_is_never_switched_off_and_a_choice_is_kept():
    code = ("import os; from conquest_gui import _app; "
            "_app.conda_webengine_files = lambda: {'QTWEBENGINE_RESOURCES_PATH': 'found', "
            "'QTWEBENGINE_LOCALES_PATH': 'found'}; _app.application(None, []); "
            "print([os.environ.get('QTWEBENGINE_' + name) for name in "
            "('RESOURCES_PATH', 'LOCALES_PATH', 'DISABLE_SANDBOX')])")
    environment = {name: value for name, value in os.environ.items()
                   if not name.startswith('QTWEBENGINE_')}
    environment.update(QT_QPA_PLATFORM='offscreen', QTWEBENGINE_RESOURCES_PATH='chosen')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                            timeout=120, env=environment)
    assert "['chosen', 'found', None]" in result.stdout, result.stderr
