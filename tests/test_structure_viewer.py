"""Camera stability when a trajectory replaces the displayed atomic model."""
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
