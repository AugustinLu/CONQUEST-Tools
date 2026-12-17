"""The graphical commands explain a missing or unusable graphical dependency."""
import types

import pytest

from conquest_gui import _launch


def test_missing_graphical_dependency_is_explained(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError("No module named 'PySide6'", name="PySide6.QtWidgets")

    monkeypatch.setattr(_launch.importlib, "import_module", missing)
    with pytest.raises(SystemExit) as exit_info:
        _launch.gui()
    message = str(exit_info.value)
    assert "PySide6, which is not installed" in message
    assert "pip install PySide6 pyqtgraph py3Dmol matplotlib psutil" in message


def test_graphical_dependency_that_cannot_be_loaded_is_explained(monkeypatch):
    # What CentOS 7 gives: the package is there, its compiled part does not load.
    def unloadable(name):
        raise ImportError("/lib64/libstdc++.so.6: version `CXXABI_1.3.9' not found",
                          name="shiboken6.Shiboken")

    monkeypatch.setattr(_launch.importlib, "import_module", unloadable)
    with pytest.raises(SystemExit) as exit_info:
        _launch.bands()
    message = str(exit_info.value)
    assert "shiboken6, which is installed but cannot be loaded" in message
    assert "CXXABI_1.3.9" in message


def test_other_import_errors_are_not_hidden(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError("No module named 'conquest_gui.gone'", name="conquest_gui.gone")

    monkeypatch.setattr(_launch.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        _launch.pdos()


def test_command_runs_the_main_function_of_its_module(monkeypatch):
    called = []
    module = types.SimpleNamespace(main=lambda: called.append("main") or 0)
    monkeypatch.setattr(_launch.importlib, "import_module", lambda name: called.append(name) or module)
    assert _launch.potential() == 0
    assert called == ["conquest_gui.potential_gui", "main"]
