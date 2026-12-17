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
