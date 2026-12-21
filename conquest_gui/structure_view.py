"""The 3D view of the main window, drawn by 3Dmol.js in a web view.

The page py3Dmol makes loads 3Dmol.js from the Internet, so the view needs a
connection; everything else in the window works without one.
"""

import io
import json
import os

import py3Dmol
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import write
from PySide6.QtCore import Qt
from PySide6.QtWebEngineCore import QWebEnginePage
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from conquest_tools.io.structure import cell_and_positions

from ._app import conda_webengine_files

_STYLE = {'sphere': {'radius': 0.5}, 'stick': {'radius': 0.15}}

_FIND_VIEWER = """
    var viewerName = Object.keys(window).find(
        k => k.startsWith('viewer_') && window[k] !== null);
"""

# Buttons over the page that turn the view along x, y or z, or refit it.  The
# quaternions are those of 3Dmol's getView().
_CONTROLS = """
<style>
    .axis-button { color: white; border: none; padding: 5px 10px; border-radius: 4px;
                   font-weight: bold; cursor: pointer; }
</style>
<div style="position: absolute; top: 10px; left: 10px; z-index: 10; display: flex;
            flex-direction: column; gap: 5px;">
    <button class="axis-button" style="background-color: #d9534f;"
            onclick="setCamera([0, -0.70710678, 0, 0.70710678])">X</button>
    <button class="axis-button" style="background-color: #5cb85c;"
            onclick="setCamera([0.70710678, 0, 0, 0.70710678])">Y</button>
    <button class="axis-button" style="background-color: #0275d8;"
            onclick="setCamera([0, 0, 0, 1])">Z</button>
</div>
<div style="position: absolute; bottom: 10px; right: 10px; z-index: 10;">
    <button class="axis-button" onclick="resetView()"
            style="background-color: rgba(255, 255, 255, 0.8); color: #333;
                   border: 1px solid #ccc;">Reset View</button>
</div>
<script>
    function getViewer() {
        %s
        return window[viewerName];
    }
    function setCamera(quaternion) {
        var viewer = getViewer();
        if (!viewer) return;
        // The centre and the distance stay; only the direction changes.
        viewer.setView(viewer.getView().slice(0, 4).concat(quaternion));
        viewer.render();
    }
    function resetView() {
        var viewer = getViewer();
        if (!viewer) return;
        viewer.zoomTo();
        viewer.render();
    }
</script>
""" % _FIND_VIEWER


def atoms_of(coords):
    """The structure of :func:`conquest_tools.io.combine_data` as ASE atoms."""
    symbols = [atom['clean_label'] if atom['clean_label'] in atomic_numbers else 'X'
               for atom in coords['atoms']]
    lattice, fractional = cell_and_positions(coords)
    if lattice is None:
        # A molecule: ASE gave its positions in Angstrom, without a cell.
        return Atoms(symbols, positions=[[atom[axis] for axis in 'xyz']
                                         for atom in coords['atoms']])
    return Atoms(symbols, cell=lattice, scaled_positions=fractional,
                 pbc=coords['periodic'])


def model_text(atoms):
    """``(text, format)`` of the atoms, for 3Dmol.js."""
    if atoms.pbc.any():
        stream = io.BytesIO()
        write(stream, atoms, format='cif')
        return stream.getvalue().decode('utf-8'), 'cif'
    stream = io.StringIO()
    write(stream, atoms, format='xyz')
    return stream.getvalue(), 'xyz'


def update_script(atoms, preserve_view=False):
    """JavaScript that replaces the model of a page that is already loaded.

    ``preserve_view`` keeps the camera, for the next frame of a trajectory;
    otherwise the view is fitted to the new model.
    """
    text, model_format = model_text(atoms)
    return f"""
    {_FIND_VIEWER}
    if (viewerName) {{
        var viewer = window[viewerName];
        var currentView = {'viewer.getView()' if preserve_view else 'null'};
        viewer.removeAllModels();
        viewer.removeAllShapes();
        viewer.removeAllLabels();
        viewer.addModel({json.dumps(text)}, "{model_format}");
        viewer.setStyle({json.dumps(_STYLE)});
        {'viewer.addUnitCell();' if atoms.pbc.any() else ''}
        if (currentView) {{ viewer.setView(currentView); }} else {{ viewer.zoomTo(); }}
        viewer.render();
    }}
    """


def page_html(atoms):
    """The page that shows ``atoms``, with the buttons over it."""
    text, model_format = model_text(atoms)
    view = py3Dmol.view(width='100%', height='100%')
    view.addModel(text, model_format)
    view.setStyle(_STYLE)
    if atoms.pbc.any():
        view.addUnitCell()
    view.zoomTo()
    style = '<style>html, body { margin: 0; height: 100%; overflow: hidden; }</style>'
    return f'{style}<div style="position: relative; height: 100%;">' \
           f'{view._make_html()}{_CONTROLS}</div>'


def failure_message(status, code):
    """Why there is no 3D view, once the process that draws it has ended."""
    name = status.name
    if isinstance(name, bytes):     # as PySide6 6.2 gives it
        name = name.decode()
    message = (f'The 3D view stopped: the web engine of Qt ended ({name}, code '
               f'{code & 0xFFFFFFFF:#x}). Everything else in this window works.')
    if conda_webengine_files():
        # Not done for the user: the sandbox protects them, and the page
        # loads a script from the Internet.
        message += (
            '\n\nThis is a known problem of the PySide6 of conda on Windows. Install '
            'CONQUEST-tools in an environment where PySide6 comes from pip')
        if not os.environ.get('QTWEBENGINE_DISABLE_SANDBOX'):
            message += (
                ', or set QTWEBENGINE_DISABLE_SANDBOX=1 before starting conquest-gui; this '
                'switches off a protection of the web engine')
        message += ('. See "3D view" in https://github.com/AugustinLu/CONQUEST-Tools/blob/main/'
                    'docs/gui_and_viewers.rst')
    return message


class StructureView(QWidget):
    """Shows one structure, or a message when there is none."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel('No structure loaded.')
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.label)
        self.web_view = None
        self.failure = None

    def show_atoms(self, atoms, preserve_view=False):
        if self.failure is not None:
            self.clear(self.failure)
            return
        if self.web_view is not None:
            self.web_view.page().runJavaScript(update_script(atoms, preserve_view))
            return
        self.label.hide()
        self.web_view = QWebEngineView()
        self.web_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.web_view.page().renderProcessTerminated.connect(self._web_engine_ended)
        self.web_view.setHtml(page_html(atoms))
        self.layout().addWidget(self.web_view)

    def _web_engine_ended(self, status, code):
        """Say so: the page would stay blank, and so would the next one."""
        normal = QWebEnginePage.RenderProcessTerminationStatus.NormalTerminationStatus
        if status != normal and self.web_view is not None:
            self.failure = failure_message(status, code)
            self.clear(self.failure)

    def clear(self, message='No atomic coordinates loaded.'):
        """Show ``message`` and release the web page.

        Qt WebEngine must do so before the QApplication goes, or it complains
        at exit and can crash on the way out.
        """
        if self.web_view is not None:
            # Deleted later: until then its process can still end, which is
            # no failure of the view that replaces it.
            self.web_view.page().renderProcessTerminated.disconnect(self._web_engine_ended)
            self.web_view.deleteLater()
            self.web_view = None
        self.label.setText(message)
        self.label.show()
