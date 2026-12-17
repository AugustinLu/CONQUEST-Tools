"""LDOS profile tab of the PDOS viewer.

The computation is :func:`conquest_tools.ldos.compute_ldos` and the drawing
:func:`conquest_gui.ldos_plot.draw_ldos`; this module only holds the controls.
The profile is computed when the tab is first shown, not when a directory is
loaded, so that the DOS tab stays as quick to open as before.
"""

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QVBoxLayout, QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from conquest_tools.ldos import (load_atomic_pdos, compute_ldos, plane_geometry,
                                 flat_profile_warning)
from .ldos_plot import COLORMAPS, DEFAULT_COLORMAP, draw_ldos

DIRECTIONS = ('c', 'b', 'a')
CUSTOM_DIRECTION = 'Miller indices (h k l)'
MILLER_TOOLTIP = ("Miller indices of planes of the simulation cell (the cell of "
                  "the coordinate file), not of the crystal's conventional cell. "
                  "Any integers but 0 0 0 give a periodic profile. For hexagonal "
                  "(h k i l) indices, leave out i and enter h k l.")
SPIN_SUM = 'Sum of spins'
SPIN_UNPOLARISED = 'Both spins (not polarised)'
CHANNEL_LABELS = {'total': 'All orbitals', 's': 's', 'p': 'p', 'd': 'd', 'f': 'f'}

# Delay before recomputing, so that spinning a value does not queue a
# computation per step.
RECOMPUTE_DELAY_MS = 250


class LDOSPanel(QWidget):
    """Controls, map and slice DOS of the LDOS profile."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.directory = None
        self.pdos_data = None
        self.data = None
        self.profile = None
        self.error = None
        self._stale_data = False
        self._stale_profile = False
        self._drag_start = None
        self._axes = {}
        self._cell_view = None
        self._species_boxes = {}

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.recompute)

        self.init_ui()
        self.set_controls_enabled(False)

    # --- Layout -----------------------------------------------------------

    def init_ui(self):
        layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        sidebar = QWidget()
        side = QVBoxLayout(sidebar)

        self.info_label = QLabel("Load a directory to compute the LDOS profile.")
        self.info_label.setWordWrap(True)
        side.addWidget(self.info_label)

        geometry = QGroupBox("Direction")
        form = QFormLayout(geometry)
        self.direction_combo = QComboBox()
        self.direction_combo.addItems(list(DIRECTIONS) + [CUSTOM_DIRECTION])
        self.direction_combo.setToolTip(
            "The profile runs along the normal of these lattice planes: along c "
            "it is the distance from the ab plane. For the orthorhombic cells of "
            "standard CONQUEST, a, b and c are x, y and z. Miller indices give "
            "any other family of planes of the simulation cell.")
        self.direction_combo.currentIndexChanged.connect(self.on_direction_changed)
        form.addRow("Along:", self.direction_combo)
        miller = QHBoxLayout()
        self.miller_boxes = []
        for default in (0, 0, 1):
            box = QSpinBox()
            box.setRange(-9, 9)
            box.setValue(default)
            box.valueChanged.connect(self.schedule_recompute)
            box.setToolTip(MILLER_TOOLTIP)
            miller.addWidget(box)
            self.miller_boxes.append(box)
        form.addRow("h k l:", miller)
        self.period_label = QLabel("")
        self.period_label.setToolTip("The spacing of the planes, which is the period "
                                     "of the profile: d = 1/|G|, G = h b1 + k b2 + l b3.")
        form.addRow("Period d:", self.period_label)
        self.period_warning = QLabel("")
        self.period_warning.setWordWrap(True)
        self.period_warning.setStyleSheet("color: #b85e10;")
        self.period_warning.hide()
        form.addRow(self.period_warning)
        self.shift_spin = QDoubleSpinBox()
        self.shift_spin.setRange(0.0, 0.999)
        self.shift_spin.setSingleStep(0.05)
        self.shift_spin.setDecimals(3)
        self.shift_spin.setToolTip("Move the origin by this fraction of the period, "
                                   "to bring a region that crosses the cell boundary "
                                   "into one piece.")
        self.shift_spin.valueChanged.connect(self.schedule_recompute)
        form.addRow("Origin shift (fraction):", self.shift_spin)
        side.addWidget(geometry)

        smoothing = QGroupBox("Profile")
        form = QFormLayout(smoothing)
        self.sigma_z_spin = QDoubleSpinBox()
        self.sigma_z_spin.setRange(0.05, 20.0)
        self.sigma_z_spin.setSingleStep(0.1)
        self.sigma_z_spin.setDecimals(2)
        self.sigma_z_spin.setValue(1.0)
        self.sigma_z_spin.setToolTip(
            "Width of the Gaussian each atom's DOS is spread over along the "
            "profile. About one interlayer spacing gives a smooth profile; much "
            "less resolves single atoms, not the space between them.")
        self.sigma_z_spin.valueChanged.connect(self.schedule_recompute)
        form.addRow("Spatial width σz (Å):", self.sigma_z_spin)
        self.sigma_e_spin = QDoubleSpinBox()
        self.sigma_e_spin.setRange(0.0, 2.0)
        self.sigma_e_spin.setSingleStep(0.02)
        self.sigma_e_spin.setDecimals(3)
        self.sigma_e_spin.setToolTip(
            "Gaussian broadening in energy, added to any the DOS files already "
            "have (PostProcessCQ's Process.sigma_DOS).")
        self.sigma_e_spin.valueChanged.connect(self.schedule_recompute)
        form.addRow("Energy broadening σE (eV):", self.sigma_e_spin)
        self.emin_spin = QDoubleSpinBox()
        self.emax_spin = QDoubleSpinBox()
        for box, value in ((self.emin_spin, -6.0), (self.emax_spin, 6.0)):
            box.setRange(-100.0, 100.0)
            box.setSingleStep(0.5)
            box.setValue(value)
            box.valueChanged.connect(self.schedule_recompute)
        form.addRow("E min (eV):", self.emin_spin)
        form.addRow("E max (eV):", self.emax_spin)
        self.spin_combo = QComboBox()
        self.spin_combo.currentIndexChanged.connect(self.schedule_recompute)
        form.addRow("Spin:", self.spin_combo)
        self.channel_combo = QComboBox()
        self.channel_combo.currentIndexChanged.connect(self.schedule_recompute)
        form.addRow("Orbitals:", self.channel_combo)
        side.addWidget(smoothing)

        self.species_group = QGroupBox("Species in the map")
        self.species_layout = QVBoxLayout(self.species_group)
        side.addWidget(self.species_group)

        slice_group = QGroupBox("DOS of a slice (right panel)")
        form = QFormLayout(slice_group)
        self.whole_cell_check = QCheckBox("Whole cell")
        self.whole_cell_check.setChecked(True)
        self.whole_cell_check.toggled.connect(self.on_window_changed)
        form.addRow(self.whole_cell_check)
        self.window_low_spin = QDoubleSpinBox()
        self.window_high_spin = QDoubleSpinBox()
        for box in (self.window_low_spin, self.window_high_spin):
            box.setRange(0.0, 1000.0)
            box.setSingleStep(0.5)
            box.setDecimals(2)
            box.valueChanged.connect(self.on_window_changed)
        form.addRow("From (Å):", self.window_low_spin)
        form.addRow("To (Å):", self.window_high_spin)
        hint = QLabel("Or drag across the map. From > To wraps around the cell; "
                      "From = To shows the whole cell.")
        hint.setWordWrap(True)
        form.addRow(hint)
        side.addWidget(slice_group)

        display = QGroupBox("Display")
        form = QFormLayout(display)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(COLORMAPS)
        self.colormap_combo.setCurrentText(DEFAULT_COLORMAP)
        self.colormap_combo.currentIndexChanged.connect(self.redraw)
        form.addRow("Colour map:", self.colormap_combo)
        self.log_check = QCheckBox("Logarithmic colour scale")
        self.log_check.toggled.connect(self.redraw)
        form.addRow(self.log_check)
        self.saturation_spin = QSpinBox()
        self.saturation_spin.setRange(1, 100)
        self.saturation_spin.setValue(100)
        self.saturation_spin.setSuffix(" %")
        self.saturation_spin.setToolTip("Top of the colour scale, as a share of the "
                                        "largest value of the map.")
        self.saturation_spin.valueChanged.connect(self.redraw)
        form.addRow("Colour scale max:", self.saturation_spin)
        self.structure_check = QCheckBox("Show structure")
        self.structure_check.setChecked(True)
        self.structure_check.toggled.connect(self.redraw)
        form.addRow(self.structure_check)
        self.cell_check = QCheckBox("3D cell with the planes")
        self.cell_check.setChecked(True)
        self.cell_check.setToolTip(
            "A small 3D view of the cell in the top right corner, with the planes "
            "of the slice (red) or of the origin (orange) and the plane normal. "
            "Drag it to turn it. Very elongated cells are drawn compressed.")
        self.cell_check.toggled.connect(self.redraw)
        self.structure_check.toggled.connect(self.cell_check.setEnabled)
        form.addRow(self.cell_check)
        self.edges_check = QCheckBox("Local band edges")
        self.edges_check.setToolTip(
            "Nearest energies below and above the Fermi level where the LDOS "
            "exceeds the threshold. They move with the threshold and both "
            "broadenings: compare positions, not absolute values.")
        self.edges_check.toggled.connect(self.redraw)
        form.addRow(self.edges_check)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.001, 0.9)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setValue(0.05)
        self.threshold_spin.setToolTip("Share of the largest cell-averaged LDOS.")
        self.threshold_spin.valueChanged.connect(self.redraw)
        form.addRow("Edge threshold:", self.threshold_spin)
        side.addWidget(display)

        buttons = QHBoxLayout()
        self.export_data_btn = QPushButton("Export Data")
        self.export_data_btn.clicked.connect(self.export_data)
        self.export_plot_btn = QPushButton("Export Plot")
        self.export_plot_btn.clicked.connect(self.export_plot)
        buttons.addWidget(self.export_data_btn)
        buttons.addWidget(self.export_plot_btn)
        side.addLayout(buttons)
        side.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(sidebar)
        splitter.addWidget(scroll)

        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)
        self.figure = Figure(figsize=(9, 7), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)
        splitter.addWidget(plot_widget)
        splitter.setSizes([360, 940])
        layout.addWidget(splitter)

        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.on_direction_changed()

    def set_controls_enabled(self, enabled):
        for widget in (self.direction_combo, self.shift_spin, self.sigma_z_spin,
                       self.sigma_e_spin, self.emin_spin, self.emax_spin,
                       self.channel_combo, self.whole_cell_check,
                       self.colormap_combo, self.log_check, self.saturation_spin,
                       self.structure_check, self.edges_check, self.threshold_spin,
                       self.cell_check,
                       self.export_data_btn, self.export_plot_btn):
            widget.setEnabled(enabled)
        self.spin_combo.setEnabled(enabled and self.spin_combo.count() > 1)
        for box in self.miller_boxes:
            box.setEnabled(enabled and self.direction_combo.currentText() == CUSTOM_DIRECTION)
        manual = enabled and not self.whole_cell_check.isChecked()
        self.window_low_spin.setEnabled(manual)
        self.window_high_spin.setEnabled(manual)

    # --- Data -------------------------------------------------------------

    def set_source(self, directory, pdos_data=None):
        """Use the calculation in ``directory``; computed when next shown.

        ``pdos_data`` is the PDOS viewer's :func:`load_all_pdos` result for the
        same directory, which saves reading the files twice.
        """
        self.directory = directory
        self.pdos_data = pdos_data
        self._stale_data = True
        if self.isVisible():
            self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        """Load and compute whatever is out of date."""
        if self._stale_data:
            self.load()
        if self._stale_profile:
            self.recompute()

    def load(self):
        self._stale_data = False
        # Reloading the same calculation keeps the user's choices.
        keep = self.data is not None and self.data.directory == self.directory
        checked = {label: box.isChecked() for label, box in self._species_boxes.items()}
        if not keep:
            self._cell_view = None
            self._axes = {}
        self.data = None
        self.profile = None
        self.error = None
        if not self.directory:
            return
        try:
            self.data = load_atomic_pdos(self.directory, pdos_data=self.pdos_data)
        except (OSError, ValueError) as error:
            self.error = str(error)
            self.info_label.setText(self.error)
            self.set_controls_enabled(False)
            self.figure.clear()
            self.canvas.draw_idle()
            return

        for box in (self.sigma_e_spin, self.spin_combo, self.channel_combo):
            box.blockSignals(True)
        if not keep:
            self.sigma_e_spin.setValue(self.data.default_energy_sigma)
        spin_choice = self.spin_combo.currentData()
        channel_choice = self.channel_combo.currentData()
        self.spin_combo.clear()
        if len(self.data.spins) > 1:
            self.spin_combo.addItem(SPIN_SUM, 'sum')
            for spin in self.data.spins:
                self.spin_combo.addItem('Spin %d' % spin, spin)
        else:
            # The one channel of a non-spin-polarised run holds both spins.
            self.spin_combo.addItem(SPIN_UNPOLARISED, self.data.spins[0])
        self.channel_combo.clear()
        for channel in self.data.channels:
            self.channel_combo.addItem(CHANNEL_LABELS[channel], channel)
        if keep:
            for combo, choice in ((self.spin_combo, spin_choice),
                                  (self.channel_combo, channel_choice)):
                index = combo.findData(choice)
                if index >= 0:
                    combo.setCurrentIndex(index)
        for box in (self.sigma_e_spin, self.spin_combo, self.channel_combo):
            box.blockSignals(False)

        self.clear_species()
        for label in self.data.species_labels:
            box = QCheckBox(label)
            box.setChecked(checked.get(label, True) if keep else True)
            box.toggled.connect(self.redraw)
            self.species_layout.addWidget(box)
            self._species_boxes[label] = box

        self.update_info()
        self.set_controls_enabled(True)
        self._stale_profile = True

    def clear_species(self):
        for box in self._species_boxes.values():
            self.species_layout.removeWidget(box)
            box.deleteLater()
        self._species_boxes = {}

    def update_info(self):
        data = self.data
        counts = {}
        for label in data.species:
            counts[label] = counts.get(label, 0) + 1
        text = "%d atoms (%s)\nProjected DOS from %s" % (
            data.n_atoms, ', '.join('%s %d' % item for item in counts.items()), data.source)
        if data.source_broadening:
            text += ", already broadened by %g eV" % data.source_broadening
        missing = int(np.count_nonzero(~data.has_data))
        if missing:
            text += "\n%d atoms have no projected DOS and count as empty." % missing
        self.info_label.setText(text)

    def direction(self):
        text = self.direction_combo.currentText()
        if text == CUSTOM_DIRECTION:
            return tuple(box.value() for box in self.miller_boxes)
        return text

    def on_direction_changed(self):
        custom = self.direction_combo.currentText() == CUSTOM_DIRECTION
        for box in self.miller_boxes:
            box.setEnabled(custom and self.data is not None)
        self.schedule_recompute()

    def schedule_recompute(self):
        self._stale_profile = True
        if self.data is not None and self.isVisible():
            self._timer.start(RECOMPUTE_DELAY_MS)

    def update_period(self, period=None):
        """Show the period of the chosen planes and warn when it is short."""
        if period is None:
            self.period_label.setText("")
            self.period_warning.hide()
            return
        self.period_label.setText("%.3f \u00c5" % period)
        warning = flat_profile_warning(period, self.sigma_z_spin.value())
        self.period_warning.setText(warning or "")
        self.period_warning.setVisible(bool(warning))

    def recompute(self):
        self._timer.stop()
        if self.data is None:
            return
        self._stale_profile = False
        low, high = self.emin_spin.value(), self.emax_spin.value()
        try:
            direction = self.direction()
            period = plane_geometry(self.data.lattice, direction)[2]
            self.update_period(period)
            self.profile = compute_ldos(
                self.data, direction=direction,
                sigma_z=self.sigma_z_spin.value(),
                sigma_e=self.sigma_e_spin.value(),
                energy_window=(min(low, high), max(low, high)),
                spin=self.spin_combo.currentData() or 'sum',
                channel=self.channel_combo.currentData() or 'total',
                shift=self.shift_spin.value())
        except ValueError as error:
            self.profile = None
            self.update_period(None)
            self.figure.clear()
            self.figure.text(0.5, 0.5, str(error), ha='center', va='center', wrap=True)
            self.canvas.draw_idle()
            return
        if self.profile.energy.size < 2:
            self.profile = None
            self.figure.clear()
            self.figure.text(0.5, 0.5, 'No DOS data between %g and %g eV.' % (low, high),
                             ha='center', va='center')
            self.canvas.draw_idle()
            return
        for box in (self.window_low_spin, self.window_high_spin):
            box.blockSignals(True)
            box.setMaximum(period)
            box.blockSignals(False)
        if self.window_high_spin.value() == 0.0:
            self.window_high_spin.blockSignals(True)
            self.window_high_spin.setValue(period)
            self.window_high_spin.blockSignals(False)
        self.redraw()

    # --- Drawing ----------------------------------------------------------

    def window(self):
        """The slice of the right-hand panel; ``None`` for the whole cell.

        A slice with From = To holds no position, so it stands for the whole
        cell rather than leaving the panel empty.
        """
        if self.whole_cell_check.isChecked():
            return None
        low, high = self.window_low_spin.value(), self.window_high_spin.value()
        if abs(high - low) < 1e-9:
            return None
        return (low, high)

    def selected_species(self):
        return [label for label, box in self._species_boxes.items() if box.isChecked()]

    def on_window_changed(self):
        manual = not self.whole_cell_check.isChecked() and self.data is not None
        self.window_low_spin.setEnabled(manual)
        self.window_high_spin.setEnabled(manual)
        self.redraw()

    def redraw(self):
        if self.profile is None:
            return
        self.profile.selected = self.selected_species()
        # Keep the angle the user turned the 3D cell to.
        cell = self._axes.get('cell')
        if cell is not None:
            self._cell_view = (cell.elev, cell.azim)
        self._axes = draw_ldos(
            self.figure, self.profile, data=self.data, window=self.window(),
            show_edges=self.edges_check.isChecked(),
            threshold=self.threshold_spin.value(),
            colormap=self.colormap_combo.currentText(),
            log_scale=self.log_check.isChecked(),
            saturation=self.saturation_spin.value() / 100.0,
            show_structure=self.structure_check.isChecked(),
            show_cell=self.cell_check.isChecked(), cell_view=self._cell_view)
        self.canvas.draw_idle()

    # Dragging across the map picks the slice of the right-hand panel, unless
    # the toolbar is zooming or panning.

    def _map_event(self, event):
        return (self.profile is not None and event.inaxes is not None
                and event.inaxes in (self._axes.get('map'), self._axes.get('structure'))
                and not self.toolbar.mode and event.xdata is not None)

    def on_press(self, event):
        self._drag_start = event.xdata if self._map_event(event) else None

    def on_release(self, event):
        if self._drag_start is None or not self._map_event(event):
            self._drag_start = None
            return
        low, high = sorted((self._drag_start, event.xdata))
        self._drag_start = None
        if high - low < 0.02 * self.profile.period:
            return
        period = self.profile.period
        for box, value in ((self.window_low_spin, low), (self.window_high_spin, high)):
            box.blockSignals(True)
            box.setValue(min(max(value, 0.0), period))
            box.blockSignals(False)
        self.whole_cell_check.setChecked(False)
        self.on_window_changed()

    # --- Export -----------------------------------------------------------

    def export_data(self):
        if self.profile is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save LDOS Data", "ldos_profile.dat",
            "Text, gnuplot pm3d blocks (*.dat);;NumPy archive (*.npz)")
        if path:
            self.profile.save(path)
            QMessageBox.information(self, "Success", "LDOS data saved to:\n%s" % path)

    def export_plot(self):
        if self.profile is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Plot", "ldos_profile.png", "PNG Images (*.png);;PDF Files (*.pdf)")
        if path:
            self.figure.savefig(path, dpi=300)
            QMessageBox.information(self, "Success", "Plot saved to:\n%s" % path)
