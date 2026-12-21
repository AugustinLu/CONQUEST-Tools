"""Camera stability when a trajectory replaces the displayed atomic model."""
import os
import signal

import pytest
from ase import Atoms
from PySide6.QtQml import QJSEngine

from conquest_gui.structure_view import update_script


@pytest.fixture
def viewer(qapp):
    # Execute the actual update script without a network-dependent WebGL page.
    engine = QJSEngine()
    engine.evaluate("""
        var originalView = [-5, -5, -5, -40, 0.3, -0.1, 0.2, 0.9];
        var camera = originalView.slice();
        var zoomCalls = 0;
        var models = [];
        var window = {viewer_test: {
            getView: function() { return camera.slice(); },
            setView: function(view) { camera = view.slice(); },
            removeAllModels: function() { models = []; },
            removeAllShapes: function() {},
            removeAllLabels: function() {},
            addModel: function(model, format) { models.push([model, format]); },
            setStyle: function(style) {},
            addUnitCell: function() {},
            zoomTo: function() {
                zoomCalls++;
                camera = [0, 0, 0, -10, 0.3, -0.1, 0.2, 0.9];
            },
            render: function() {}
        }};
    """)

    return engine


def execute(engine, script):
    result = engine.evaluate(script)
    assert not result.isError(), result.toString()


FRAMES = [
    Atoms('Si2', positions=[(x, 2, 2), (5, 5, 5)], cell=[10, 10, 10], pbc=True)
    for x in (9.9, 0.1)
]


def test_periodic_boundary_crossing_preserves_the_camera(viewer):
    models = []
    for frame in (0, 1, 0):
        execute(viewer, update_script(FRAMES[frame], preserve_view=True))
        assert viewer.evaluate('camera').toVariant() == pytest.approx(
            viewer.evaluate('originalView').toVariant())
        assert viewer.evaluate('zoomCalls').toInt() == 0
        models.append(viewer.evaluate('models[0][0]').toString())
        assert viewer.evaluate('models[0][1]').toString() == 'cif'
    assert models[0] != models[1]
    assert models[0] == models[2]


def test_loading_a_structure_refits_the_existing_viewer(viewer):
    execute(viewer, update_script(FRAMES[1]))

    assert viewer.evaluate('zoomCalls').toInt() == 1
    assert viewer.evaluate('camera').toVariant() != viewer.evaluate(
        'originalView').toVariant()


def end_page_process(qtbot, page):
    """Ends the process that draws the page, as a crash does.

    On Linux with recent Qt, the process asked to crash by chrome://crash
    stays alive, so it is killed instead where Qt gives its number.
    """
    if not hasattr(page, 'renderProcessPid'):
        from PySide6.QtCore import QUrl
        page.load(QUrl('chrome://crash'))
        return
    qtbot.waitUntil(lambda: page.renderProcessPid() > 0, timeout=30000)
    os.kill(page.renderProcessPid(), getattr(signal, 'SIGKILL', signal.SIGTERM))


def test_a_crash_of_the_web_engine_is_explained(qtbot, monkeypatch):
    """The view stayed blank, with nothing to say why."""
    from PySide6.QtWebEngineCore import QWebEnginePage

    from conquest_gui import structure_view

    monkeypatch.setattr(structure_view, 'page_html', lambda atoms: '<p>a page</p>')
    view = structure_view.StructureView()
    qtbot.addWidget(view)
    view.show_atoms(FRAMES[0])
    view._web_engine_ended(
        QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus, 0)
    assert view.web_view is not None and view.label.isHidden()

    end_page_process(qtbot, view.web_view.page())
    qtbot.waitUntil(lambda: view.web_view is None, timeout=30000)
    assert not view.label.isHidden()
    assert 'The 3D view stopped' in view.label.text()

    # The next structure, or frame, does not bring the blank page back.
    view.clear()
    view.show_atoms(FRAMES[1])
    assert view.web_view is None and 'The 3D view stopped' in view.label.text()


def test_a_late_crash_of_a_discarded_page_leaves_the_new_one(qtbot, monkeypatch):
    from PySide6.QtWebEngineWidgets import QWebEngineView

    from conquest_gui import structure_view

    monkeypatch.setattr(structure_view, 'page_html', lambda atoms: '<p>a page</p>')
    view = structure_view.StructureView()
    qtbot.addWidget(view)
    view.show_atoms(FRAMES[0])
    old = view.web_view
    old.deleteLater = lambda: None      # as when its deletion is still waiting
    view.clear()
    view.show_atoms(FRAMES[1])
    new = view.web_view
    if hasattr(old.page(), 'renderProcessPid'):
        qtbot.waitUntil(lambda: new.page().renderProcessPid() > 0, timeout=30000)
        assert old.page().renderProcessPid() != new.page().renderProcessPid()

    with qtbot.waitSignal(old.page().renderProcessTerminated, timeout=30000):
        end_page_process(qtbot, old.page())
    assert view.web_view is new and view.failure is None
    view.clear()
    QWebEngineView.deleteLater(old)


@pytest.mark.parametrize('conda', [False, True])
def test_the_way_out_is_named_for_conda_on_windows_only(monkeypatch, conda):
    """Its PySide6 ends with code 0xC0000135, which Qt gives as a negative number."""
    from PySide6.QtWebEngineCore import QWebEnginePage

    from conquest_gui import structure_view

    monkeypatch.setattr(structure_view, 'conda_webengine_files',
                        lambda: {'QTWEBENGINE_RESOURCES_PATH': 'x'} if conda else {})
    monkeypatch.delenv('QTWEBENGINE_DISABLE_SANDBOX', raising=False)
    crash = QWebEnginePage.RenderProcessTerminationStatus.CrashedTerminationStatus, -1073741515
    message = structure_view.failure_message(*crash)
    assert 'CrashedTerminationStatus, code 0xc0000135' in message
    assert ('QTWEBENGINE_DISABLE_SANDBOX=1' in message) is conda

    # PySide6 6.2 gives the name as bytes.
    class Status:
        name = b'CrashedTerminationStatus'
    assert 'CrashedTerminationStatus, code' in structure_view.failure_message(Status, 1)

    # No use in advising what is already done.
    monkeypatch.setenv('QTWEBENGINE_DISABLE_SANDBOX', '1')
    message = structure_view.failure_message(*crash)
    assert 'QTWEBENGINE_DISABLE_SANDBOX' not in message
    assert ('PySide6 comes from pip' in message) is conda
