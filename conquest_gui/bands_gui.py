"""Interactive projected band structure ("fat bands") viewer for CONQUEST."""

import os

import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QScrollArea, QCheckBox, QGroupBox,
    QMessageBox, QSplitter, QDoubleSpinBox, QSpinBox, QFormLayout
)
from PySide6.QtCore import Qt

import matplotlib.colors
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from conquest_tools.io.bands import load_band_structure
from conquest_tools.io.pdos import load_all_pdos
from conquest_tools.ldos import DEFAULT_ENERGY_SIGMA, HISTOGRAM_SOURCES, gaussian_broaden
from . import __version__, __release_date__

MODE_NONE = "None (Total Bands)"
MODE_SPECIES = "By Species"
MODE_ANGULAR = "By Angular Momentum"
MODE_ATOM_ORBITAL = "By Specific Atom & Orbital"
MODE_RGB = "Tri-Colour RGB Mixing"

STYLE_FAT = "Fat Bands"
STYLE_COLORMAP = "Colormap Line Segments"

#: Where the DOS panel gets its curves.
DOS_PROJECTED = 'projected'
DOS_FILES = 'files'
# The computed DOS is a sum of Gaussians, so it cannot be left unbroadened:
# with the control at zero the states are given this width in eV.
MIN_COMPUTED_BROADENING = 0.01

PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
           '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

# Marker area in points^2 for a state whose selected weight is 1.0.
MAX_MARKER_AREA = 120.0


class BandsCanvas(FigureCanvas):
    """Band structure on the left, an aligned DOS panel on the right."""

    def __init__(self, parent=None, width=11, height=7, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        grid = self.fig.add_gridspec(1, 2, width_ratios=[4, 1], wspace=0.03)
        self.band_axes = self.fig.add_subplot(grid[0, 0])
        self.dos_axes = self.fig.add_subplot(grid[0, 1], sharey=self.band_axes)
        super().__init__(self.fig)
        self.setParent(parent)


class BandStructureWindow(QWidget):
    """Projected band structure viewer.

    Loads a CONQUEST calculation directory and plots ``E(k)`` coloured by the
    Mulliken weights read from the wavefunction files, alongside a PDOS panel
    that shares the energy axis.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        version = __version__
        self.setWindowTitle(f"CONQUEST Band Structure Viewer v{version} ({__release_date__})")
        self.resize(1400, 850)

        self.bands = None
        self.pdos = None
        self.dos_error = None
        self.dos_bands = None
        self.dos_directory = None
        # A DOS directory picked by hand, kept across reloads of the same
        # calculation so that "Reload" does not silently fall back.
        self._chosen_dos_directory = None
        self.current_directory = None
        self.checkboxes = {}
        self.selectors = {}
        self._hover_annotation = None
        self._hover_marker = None
        self._picker = None
        # Colour actually used for each projection in the band panel, so the
        # DOS panel can match it instead of choosing its own.
        self._band_colours = {}

        self.init_ui()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def init_ui(self):
        main_layout = QVBoxLayout(self)

        top_bar = QHBoxLayout()
        self.load_btn = QPushButton("Load Directory")
        self.load_btn.clicked.connect(self.load_directory)

        self.reload_btn = QPushButton("Reload")
        self.reload_btn.clicked.connect(self.reload_directory)
        self.reload_btn.setEnabled(False)

        self.export_btn = QPushButton("Export Plot")
        self.export_btn.clicked.connect(self.export_plot)
        self.export_btn.setEnabled(False)

        self.status_label = QLabel("No directory loaded.")

        self.exit_btn = QPushButton("Exit")
        self.exit_btn.clicked.connect(self.close)
        self.exit_btn.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")

        top_bar.addWidget(self.load_btn)
        top_bar.addWidget(self.reload_btn)
        top_bar.addWidget(self.export_btn)
        top_bar.addWidget(self.status_label)
        top_bar.addStretch()
        top_bar.addWidget(self.exit_btn)
        main_layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)

        sidebar_widget = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_widget)

        sys_info_group = QGroupBox("System Information")
        sys_info_layout = QVBoxLayout(sys_info_group)
        self.sys_info_label = QLabel("No system loaded.")
        self.sys_info_label.setWordWrap(True)
        sys_info_layout.addWidget(self.sys_info_label)
        sidebar_layout.addWidget(sys_info_group)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([MODE_NONE, MODE_SPECIES, MODE_ANGULAR,
                                  MODE_ATOM_ORBITAL, MODE_RGB])
        self.mode_combo.currentIndexChanged.connect(self.update_controls)
        self.mode_combo.setEnabled(False)
        sidebar_layout.addWidget(QLabel("Projection Mode:"))
        sidebar_layout.addWidget(self.mode_combo)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.controls_widget = QWidget()
        self.controls_layout = QVBoxLayout(self.controls_widget)
        self.controls_layout.setAlignment(Qt.AlignTop)
        self.scroll_area.setWidget(self.controls_widget)
        sidebar_layout.addWidget(self.scroll_area, 1)

        sidebar_layout.addWidget(self._build_display_group())
        splitter.addWidget(sidebar_widget)

        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)
        self.canvas = BandsCanvas(self)
        self.toolbar = NavigationToolbar(self.canvas, self)
        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)
        splitter.addWidget(plot_widget)

        splitter.setSizes([380, 1020])
        main_layout.addWidget(splitter)

        self.canvas.mpl_connect('motion_notify_event', self.on_hover)

    def _build_display_group(self):
        group = QGroupBox("Display")
        form = QFormLayout(group)

        self.style_combo = QComboBox()
        self.style_combo.addItems([STYLE_FAT, STYLE_COLORMAP])
        self.style_combo.currentIndexChanged.connect(self.plot_data)
        form.addRow("Rendering:", self.style_combo)

        self.emin_spin = QDoubleSpinBox()
        self.emin_spin.setRange(-500.0, 500.0)
        self.emin_spin.setDecimals(2)
        self.emin_spin.setSingleStep(0.5)
        self.emin_spin.setValue(-10.0)
        self.emin_spin.valueChanged.connect(self.plot_data)
        form.addRow("E min (eV):", self.emin_spin)

        self.emax_spin = QDoubleSpinBox()
        self.emax_spin.setRange(-500.0, 500.0)
        self.emax_spin.setDecimals(2)
        self.emax_spin.setSingleStep(0.5)
        self.emax_spin.setValue(10.0)
        self.emax_spin.valueChanged.connect(self.plot_data)
        form.addRow("E max (eV):", self.emax_spin)

        self.fermi_checkbox = QCheckBox("Align to Fermi level")
        self.fermi_checkbox.setChecked(True)
        self.fermi_checkbox.stateChanged.connect(self.plot_data)
        form.addRow(self.fermi_checkbox)

        self.spin_combo = QComboBox()
        self.spin_combo.addItem("Spin 1", 0)
        self.spin_combo.setEnabled(False)
        self.spin_combo.currentIndexChanged.connect(self.plot_data)
        form.addRow("Spin channel:", self.spin_combo)

        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.1, 20.0)
        self.scale_spin.setSingleStep(0.5)
        self.scale_spin.setValue(1.0)
        self.scale_spin.valueChanged.connect(self.plot_data)
        form.addRow("Marker scale:", self.scale_spin)

        self.dos_checkbox = QCheckBox("Show DOS panel")
        self.dos_checkbox.setChecked(True)
        self.dos_checkbox.stateChanged.connect(self.plot_data)
        form.addRow(self.dos_checkbox)

        self.dos_source_combo = QComboBox()
        self.dos_source_combo.addItem("Projected (computed)", DOS_PROJECTED)
        self.dos_source_combo.addItem("Total, from DOS files", DOS_FILES)
        self.dos_source_combo.currentIndexChanged.connect(self.plot_data)
        form.addRow("DOS source:", self.dos_source_combo)

        self.dos_dir_btn = QPushButton("DOS from another run...")
        self.dos_dir_btn.setToolTip(
            "A band-structure k-path does not sample the Brillouin zone, so its "
            "DOS is not a real DOS. Point this at a Monkhorst-Pack run of the "
            "same system to get one that is.")
        self.dos_dir_btn.clicked.connect(self.choose_dos_directory)
        form.addRow(self.dos_dir_btn)

        self.broadening_spin = QDoubleSpinBox()
        self.broadening_spin.setRange(0.0, 10.0)
        self.broadening_spin.setSingleStep(0.05)
        self.broadening_spin.setDecimals(3)
        self.broadening_spin.setValue(0.0)
        self.broadening_spin.setToolTip(
            "Gaussian broadening of the DOS panel. At 0 a DOS read from files "
            "is shown as it is and the computed one uses %g eV."
            % MIN_COMPUTED_BROADENING)
        self.broadening_spin.valueChanged.connect(self.plot_data)
        form.addRow("DOS broadening σ (eV):", self.broadening_spin)

        return group

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load_directory(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select a CONQUEST calculation directory")
        if directory:
            self._load_data(directory)

    def load_directory_path(self, directory, preserve_state=False):
        """Load a known output directory without showing the file picker."""
        if directory:
            self._load_data(directory, preserve_state=preserve_state)

    def reload_directory(self):
        if self.current_directory:
            self._load_data(self.current_directory, preserve_state=True)

    def _load_data(self, directory, preserve_state=False):
        self.status_label.setText(f"Loading band structure from {directory}...")
        self.repaint()

        try:
            self.bands = load_band_structure(directory)
        except Exception as error:
            QMessageBox.critical(self, "Error", f"Failed to load band structure:\n{error}")
            self.status_label.setText("Error loading data.")
            return

        if directory != self.current_directory or not preserve_state:
            self._chosen_dos_directory = None
        self.current_directory = directory

        self.mode_combo.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.reload_btn.setEnabled(True)

        self.spin_combo.blockSignals(True)
        self.spin_combo.clear()
        for spin in range(self.bands.n_spins):
            self.spin_combo.addItem(f"Spin {spin + 1}", spin)
        self.spin_combo.setEnabled(self.bands.n_spins > 1)
        self.spin_combo.blockSignals(False)

        if not self.bands.has_projections:
            self.mode_combo.setCurrentIndex(0)

        # A "pdos" subdirectory, if there is one, holds the Monkhorst-Pack run
        # whose k-points actually sample the Brillouin zone; prefer it over the
        # band path for the DOS panel.
        self.dos_bands = self.bands
        self.dos_directory = directory
        notes = []
        companion = os.path.join(directory, 'pdos')
        if os.path.exists(os.path.join(companion, 'eigenvalues.dat')):
            self._take_dos_from(companion, notes)

        # A reload keeps the run the user pointed the DOS panel at.
        chosen = self._chosen_dos_directory
        if chosen and chosen != self.dos_directory and not self._take_dos_from(chosen, notes):
            self._chosen_dos_directory = None

        # The file-based DOS must come from the same run as the projected one:
        # the band path's own eigenvalues do not sample the Brillouin zone.
        self.pdos = self._load_dos_files(self.dos_directory)

        # Individual states are unreadable unbroadened.
        if (not preserve_state and self.broadening_spin.value() == 0.0
                and self._dos_is_unbroadened()):
            self.broadening_spin.blockSignals(True)
            self.broadening_spin.setValue(DEFAULT_ENERGY_SIGMA)
            self.broadening_spin.blockSignals(False)

        self.update_system_info()
        self._update_controls(preserve_state=preserve_state)

        message = f"Loaded: {directory}"
        if not self.bands.has_projections:
            notes.insert(0, "no usable wavefunction files, showing plain bands")
        self.status_label.setText("  -  ".join([message, *notes]))

    def _take_dos_from(self, directory, notes):
        """Use the run in ``directory`` for the DOS panel if it fits this one.

        Returns whether it does; otherwise the reason is added to ``notes``.
        """
        try:
            candidate = load_band_structure(directory)
        except Exception as error:
            # The bands are still worth showing without this run.
            notes.append(f"DOS of {os.path.basename(directory)} not used: {error}")
            return False
        if candidate.basis_map.n_atoms != self.bands.basis_map.n_atoms:
            notes.append(f"DOS of {os.path.basename(directory)} not used: "
                         "a different number of atoms")
            return False
        self.dos_bands = candidate
        self.dos_directory = directory
        return True

    def choose_dos_directory(self):
        """Take the DOS panel from a different calculation of the same system.

        A band structure runs along lines in the Brillouin zone, which is not a
        sample of it, so the honest DOS comes from a separate Monkhorst-Pack
        run.  That run needs the same wavefunction output flags.
        """
        directory = QFileDialog.getExistingDirectory(
            self, "Select a Monkhorst-Pack calculation to take the DOS from")
        if not directory:
            return

        try:
            candidate = load_band_structure(directory)
        except Exception as error:
            QMessageBox.critical(self, "Error", f"Failed to load a DOS from there:\n{error}")
            return

        if self.bands is not None and candidate.basis_map.n_atoms != self.bands.basis_map.n_atoms:
            QMessageBox.warning(
                self, "Different system",
                "That calculation has %d atoms and this one has %d, so its DOS "
                "does not describe the same system."
                % (candidate.basis_map.n_atoms, self.bands.basis_map.n_atoms))
            return

        self.dos_bands = candidate
        self.dos_directory = directory
        self._chosen_dos_directory = directory
        self.pdos = self._load_dos_files(directory)
        self.dos_source_combo.setCurrentIndex(0)
        self.update_system_info()
        self.plot_data()

    def _dos_is_unbroadened(self):
        """Whether the DOS panel shows states that carry no broadening yet."""
        if self.dos_source_combo.currentData() == DOS_PROJECTED and self.dos_bands is not None:
            return True
        return (self.pdos or {}).get('total_dos_source') in HISTOGRAM_SOURCES

    def _load_dos_files(self, directory):
        """PostProcessCQ/eigenvalue DOS of ``directory``, or None.

        The DOS panel is a convenience, so a missing or broken PDOS data set
        must not stop the band structure from being shown; the information
        box says what is wrong with it.
        """
        self.dos_error = None
        try:
            # The projected DOS is computed from the same wavefunctions here,
            # so only the PostProcessCQ and eigenvalue files are wanted.
            return load_all_pdos(directory, project_wavefunctions=False)
        except Exception as error:
            self.dos_error = str(error)
            return None

    def update_system_info(self):
        if self.bands is None:
            self.sys_info_label.setText("No system loaded.")
            return

        basis = self.bands.basis_map
        counts = {}
        for label in basis.species_of_atom:
            counts[label] = counts.get(label, 0) + 1

        lines = [f"Atoms: {basis.n_atoms}"]
        for label in sorted(counts):
            orbitals = len(basis.orbitals_by_species.get(label, []))
            lines.append(f"- {label}: {counts[label]} ({orbitals} PAOs each)")
        lines.append(f"k-points: {self.bands.n_kpoints}")
        lines.append(f"Bands: {self.bands.n_bands}")
        fermi = ", ".join(f"{value:.3f}" for value in self.bands.fermi_level)
        lines.append(f"E_F: {fermi} eV")

        if self.bands.has_projections:
            first = self.bands.projected_bands[0]
            last = self.bands.projected_bands[-1]
            lines.append(f"Projections: bands {first}-{last}")
        else:
            lines.append("Projections: none (%s)" % (
                self.bands.projection_error or "need Process*WF.dat"))
        if self.dos_error:
            lines.append(f"DOS files not read: {self.dos_error}")
        lines.append(f"k-points from: {self.bands.sources.get('kpath', 'unknown')}")
        if not self.bands.is_kpoint_path:
            lines.append("This is a k-point sample, not a path: the x axis is "
                         "the k-point index and there are no high-symmetry "
                         "labels. The DOS panel is the meaningful output.")

        # A band-structure run samples lines through the Brillouin zone, so a
        # DOS histogrammed from those eigenvalues is not a real DOS.
        if (self.pdos or {}).get('rotated_projection'):
            lines.append("Note: the DOS files were projected onto rotated local "
                         "axes (Process.RotatePDOS T). The band projections here "
                         "are always in the simulation-cell frame.")

        if self.dos_bands is not None and not self.dos_bands.is_brillouin_zone_sample():
            lines.append("Warning: the DOS comes from a k-point path, which does "
                         "not sample the Brillouin zone. Use 'DOS from another "
                         "run' to point it at a Monkhorst-Pack calculation.")
        elif self.dos_directory and self.dos_directory != self.current_directory:
            lines.append("DOS from: %s" % os.path.basename(
                self.dos_directory.rstrip(os.sep)))

        self.sys_info_label.setText("\n".join(lines))

    # ------------------------------------------------------------------
    # Dynamic controls
    # ------------------------------------------------------------------
    def clear_layout(self, layout):
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
                else:
                    self.clear_layout(item.layout())

    def update_controls(self):
        self._update_controls(preserve_state=False)

    def _update_controls(self, preserve_state=False):
        if self.bands is None:
            return

        saved_state = {}
        if preserve_state:
            saved_state = {key: box.isChecked() for key, box in self.checkboxes.items()}

        self.clear_layout(self.controls_layout)
        self.checkboxes = {}
        self.selectors = {}

        mode = self.mode_combo.currentText()
        basis = self.bands.basis_map

        if mode != MODE_NONE and not self.bands.has_projections:
            label = QLabel(
                "No projections available. Rerun CONQUEST with IO.outputWF T, "
                "IO.write_proj_DOS T and IO.MatrixFile.BinaryFormat F.")
            label.setWordWrap(True)
            self.controls_layout.addWidget(label)

        elif mode == MODE_NONE:
            label = QLabel("Plotting unweighted band energies.")
            label.setWordWrap(True)
            self.controls_layout.addWidget(label)

        elif mode == MODE_SPECIES:
            group = QGroupBox("Select species")
            box = QVBoxLayout(group)
            for species in basis.species:
                checkbox = QCheckBox(species)
                checkbox.setChecked(saved_state.get(species, True))
                checkbox.stateChanged.connect(self.plot_data)
                box.addWidget(checkbox)
                self.checkboxes[species] = checkbox
            self.controls_layout.addWidget(group)

        elif mode == MODE_ANGULAR:
            group = QGroupBox("Select angular momentum")
            box = QVBoxLayout(group)
            for symbol in basis.angular_momenta():
                checkbox = QCheckBox(symbol)
                checkbox.setChecked(saved_state.get(symbol, True))
                checkbox.stateChanged.connect(self.plot_data)
                box.addWidget(checkbox)
                self.checkboxes[symbol] = checkbox
            self.controls_layout.addWidget(group)

        elif mode == MODE_ATOM_ORBITAL:
            group = QGroupBox("Atom")
            box = QVBoxLayout(group)
            atom_spin = QSpinBox()
            atom_spin.setRange(1, max(1, basis.n_atoms))
            atom_spin.setValue(1)
            atom_spin.valueChanged.connect(self._on_atom_changed)
            box.addWidget(QLabel("Atom index (1-based):"))
            box.addWidget(atom_spin)
            self.selectors['atom'] = atom_spin
            self.controls_layout.addWidget(group)

            orbital_group = QGroupBox("Orbitals")
            orbital_box = QVBoxLayout(orbital_group)
            self.selectors['orbital_container'] = orbital_box
            self.controls_layout.addWidget(orbital_group)
            self._populate_orbital_checkboxes(saved_state)

        elif mode == MODE_RGB:
            group = QGroupBox("Assign channels")
            form = QFormLayout(group)
            options = self._projection_options()
            for channel, colour in (('R', 'Red'), ('G', 'Green'), ('B', 'Blue')):
                combo = QComboBox()
                for label, payload in options:
                    combo.addItem(label, payload)
                combo.currentIndexChanged.connect(self.plot_data)
                form.addRow(f"{colour}:", combo)
                self.selectors[channel] = combo
            self._preselect_rgb(options)
            self.controls_layout.addWidget(group)

        self.controls_layout.addStretch()
        self.plot_data()

    def _projection_options(self):
        """Selectable projections offered to the RGB channel combo boxes."""
        basis = self.bands.basis_map
        options = [("(none)", None)]
        for species in basis.species:
            options.append((f"Species {species}", ('species', species, None)))
        for symbol in basis.angular_momenta():
            options.append((f"All {symbol}", ('orbital', None, symbol)))
        for species in basis.species:
            for symbol in sorted({orbital.angular_momentum
                                  for orbital in basis.orbitals_by_species.get(species, [])}):
                options.append((f"{species} {symbol}", ('species_orbital', species, symbol)))
        return options

    def _preselect_rgb(self, options):
        """Default the RGB channels to three projections that partition the total.

        Angular momenta are preferred over species because they add up to the
        whole basis, so the resulting hue is a genuine mix even when the cell
        holds a single element.
        """
        payload_indices = [index for index, (_, payload) in enumerate(options)
                           if payload and payload[0] == 'orbital']
        if len(payload_indices) < 3:
            payload_indices = [index for index, (_, payload) in enumerate(options) if payload]
        for position, channel in enumerate(('R', 'G', 'B')):
            combo = self.selectors.get(channel)
            if combo is None:
                continue
            combo.blockSignals(True)
            if position < len(payload_indices):
                combo.setCurrentIndex(payload_indices[position])
            combo.blockSignals(False)

    def _on_atom_changed(self):
        self._populate_orbital_checkboxes({})
        self.plot_data()

    def _populate_orbital_checkboxes(self, saved_state):
        container = self.selectors.get('orbital_container')
        if container is None:
            return

        self.clear_layout(container)
        self.checkboxes = {}

        atom_index = self.selectors['atom'].value() - 1
        basis = self.bands.basis_map
        labels = []
        for orbital in basis.orbitals_for_atom(atom_index):
            if orbital.label not in labels:
                labels.append(orbital.label)

        for label in labels:
            checkbox = QCheckBox(label)
            checkbox.setChecked(saved_state.get(label, True))
            checkbox.stateChanged.connect(self.plot_data)
            container.addWidget(checkbox)
            self.checkboxes[label] = checkbox

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------
    def _current_spin(self):
        value = self.spin_combo.currentData()
        return 0 if value is None else int(value)

    def _fermi_level(self, spin):
        return float(self.bands.fermi_level[min(spin, len(self.bands.fermi_level) - 1)])

    def _energy_offset(self, spin):
        """Energy subtracted from every band before plotting."""
        return self._fermi_level(spin) if self.fermi_checkbox.isChecked() else 0.0

    def _dos_shift(self, fermi_level):
        """What to add to energies counted from ``fermi_level``.

        That is the level of the run and the spin channel the DOS comes from,
        which need not be the one of the bands.
        """
        return 0.0 if self.fermi_checkbox.isChecked() else float(fermi_level)

    def _energy_reference(self, spin):
        """Where the Fermi level sits on the plotted energy axis."""
        return 0.0 if self.fermi_checkbox.isChecked() else self._fermi_level(spin)

    def _selected_projections(self):
        """The projections to draw, as ``(label, colour, weights)`` triples.

        ``weights`` has shape ``(n_kpoints, n_projected_bands)``.
        """
        mode = self.mode_combo.currentText()
        if mode == MODE_NONE or not self.bands.has_projections:
            return []

        spin = self._current_spin()
        selections = []

        if mode == MODE_SPECIES:
            for species, checkbox in self.checkboxes.items():
                if checkbox.isChecked():
                    selections.append((species, self.bands.get_weights(
                        'species', target=species, spin=spin)))

        elif mode == MODE_ANGULAR:
            for symbol, checkbox in self.checkboxes.items():
                if checkbox.isChecked():
                    selections.append((symbol, self.bands.get_weights(
                        'orbital', target=symbol, spin=spin)))

        elif mode == MODE_ATOM_ORBITAL:
            atom_index = self.selectors['atom'].value() - 1
            species = self.bands.basis_map.species_of_atom[atom_index]
            for label, checkbox in self.checkboxes.items():
                if checkbox.isChecked():
                    selections.append((
                        f"{species}{atom_index + 1} {label}",
                        self.bands.get_weights('atom_orbital', atom_id=atom_index,
                                               orbital=label, spin=spin)))

        elif mode == MODE_RGB:
            for channel in ('R', 'G', 'B'):
                combo = self.selectors.get(channel)
                payload = combo.currentData() if combo else None
                if payload is None:
                    selections.append((None, None))
                    continue
                kind, target, orbital = payload
                selections.append((
                    combo.currentText(),
                    self.bands.get_weights(kind, target=target, orbital=orbital, spin=spin)))
            return selections

        colours = [PALETTE[index % len(PALETTE)] for index in range(len(selections))]
        return [(label, colour, weights)
                for (label, weights), colour in zip(selections, colours)]

    def plot_data(self):
        if self.bands is None:
            return

        axes = self.canvas.band_axes
        dos_axes = self.canvas.dos_axes
        axes.clear()
        dos_axes.clear()
        self._hover_annotation = None
        self._hover_marker = None

        spin = self._current_spin()
        offset = self._energy_offset(spin)
        energies = self.bands.energies[spin] - offset
        kpath = self.bands.kpath
        self._band_colours = {}

        if self.bands.is_kpoint_path:
            # Grey backbone for every band, drawn line by line so a
            # discontinuous k-path is not bridged by a spurious segment.
            for start, end in self.bands.segments:
                axes.plot(kpath[start:end + 1], energies[start:end + 1],
                          color='#999999', lw=0.8, zorder=1)
        else:
            # A mesh has no path: consecutive k-points are not neighbours in
            # reciprocal space, so joining them would draw a dispersion that
            # does not exist. Show the eigenvalues as points against the index.
            axes.plot(np.repeat(kpath[:, None], energies.shape[1], axis=1),
                      energies, ls='none', marker='.', ms=1.6,
                      color='#999999', zorder=1)

        mode = self.mode_combo.currentText()
        if mode == MODE_RGB and self.bands.has_projections:
            self._plot_rgb(axes, spin, offset)
        else:
            self._plot_weighted(axes, spin, offset)

        self._format_band_axes(axes, spin)
        self._plot_dos(dos_axes, spin)
        self._prepare_picker(spin, offset)

        self.canvas.draw_idle()

    def _projected_energies(self, spin, offset):
        """Energies of the projected bands, aligned with the weight arrays."""
        positions = [self.bands.band_indices.index(band)
                     for band in self.bands.projected_bands
                     if band in self.bands.band_indices]
        return self.bands.energies[spin][:, positions] - offset

    def _plot_weighted(self, axes, spin, offset):
        selections = self._selected_projections()
        if not selections:
            return

        energies = self._projected_energies(spin, offset)
        kpath = self.bands.kpath
        style = self.style_combo.currentText()
        scale = self.scale_spin.value()

        for label, colour, weights in selections:
            if weights is None:
                continue
            self._band_colours[label] = colour
            if style == STYLE_COLORMAP and self.bands.is_kpoint_path:
                self._draw_colormap_segments(axes, kpath, energies, weights, colour, label)
            else:
                finite = np.isfinite(weights) & (weights > 1e-4)
                if not np.any(finite):
                    continue
                x = np.repeat(kpath[:, None], energies.shape[1], axis=1)
                sizes = np.clip(weights, 0.0, None) * MAX_MARKER_AREA * scale
                axes.scatter(x[finite], energies[finite], s=sizes[finite],
                             color=colour, alpha=0.55, edgecolors='none',
                             label=label, zorder=3)

        handles, labels = axes.get_legend_handles_labels()
        if labels:
            axes.legend(loc='upper right', frameon=True, fontsize=9, markerscale=0.6)

    def _draw_colormap_segments(self, axes, kpath, energies, weights, colour, label):
        """Draw each band as segments whose opacity follows the weight."""
        base = matplotlib.colors.to_rgb(colour)
        for band in range(energies.shape[1]):
            y = energies[:, band]
            w = weights[:, band]
            for start, end in self.bands.segments:
                x_seg = kpath[start:end + 1]
                y_seg = y[start:end + 1]
                w_seg = w[start:end + 1]
                if len(x_seg) < 2 or not np.any(np.isfinite(w_seg)):
                    continue
                points = np.array([x_seg, y_seg]).T.reshape(-1, 1, 2)
                segments = np.concatenate([points[:-1], points[1:]], axis=1)
                midpoint = np.nan_to_num((w_seg[:-1] + w_seg[1:]) / 2.0)
                alpha = np.clip(midpoint, 0.0, 1.0)
                colours = np.tile(base + (0.0,), (len(segments), 1))
                colours[:, 3] = alpha
                collection = LineCollection(segments, colors=colours, linewidths=2.4, zorder=3)
                axes.add_collection(collection)
        axes.plot([], [], color=colour, lw=2.4, label=label)

    def _draw_rgb_segments(self, axes, energies, channels, visible):
        """Mix endpoint weights into segment colours within each k-path leg."""
        for band in range(energies.shape[1]):
            for start, end in self.bands.segments:
                points = np.column_stack((self.bands.kpath[start:end + 1],
                                          energies[start:end + 1, band]))
                valid = visible[start:end + 1, band] & np.isfinite(points).all(axis=1)
                connected = valid[:-1] & valid[1:]
                if not np.any(connected):
                    continue
                segments = np.stack((points[:-1], points[1:]), axis=1)[connected]
                weights = channels[start:end + 1, band]
                midpoint = ((weights[:-1] + weights[1:]) / 2.0)[connected]
                total = midpoint.sum(axis=1, keepdims=True)
                colours = np.column_stack((midpoint / total,
                                           np.clip(total[:, 0], 0.0, 1.0)))
                axes.add_collection(LineCollection(
                    segments, colors=colours, linewidths=2.4, zorder=3))

    def _plot_rgb(self, axes, spin, offset):
        """Colour each state by mixing three projections into R, G and B."""
        selections = self._selected_projections()
        if not selections:
            return

        energies = self._projected_energies(spin, offset)
        channels = []
        labels = []
        for entry in selections:
            label, weights = entry[0], entry[-1]
            labels.append(label)
            channels.append(np.zeros(energies.shape) if weights is None
                            else np.nan_to_num(np.clip(weights, 0.0, 1.0)))

        stacked = np.stack(channels, axis=-1)
        total = stacked.sum(axis=-1, keepdims=True)
        # Normalise the mix so that the hue shows the ratio of the three
        # channels; the total weight controls marker size or segment opacity.
        with np.errstate(invalid='ignore', divide='ignore'):
            colours = np.where(total > 1e-6, stacked / np.maximum(total, 1e-12), 0.0)

        weight_sum = total[..., 0]
        visible = weight_sum > 1e-4
        if not np.any(visible):
            return

        line_segments = (self.style_combo.currentText() == STYLE_COLORMAP
                         and self.bands.is_kpoint_path)
        if line_segments:
            self._draw_rgb_segments(axes, energies, stacked, visible)
        else:
            x = np.repeat(self.bands.kpath[:, None], energies.shape[1], axis=1)
            sizes = weight_sum * MAX_MARKER_AREA * self.scale_spin.value()
            axes.scatter(x[visible], energies[visible], s=sizes[visible],
                         c=colours[visible], alpha=0.75, edgecolors='none', zorder=3)

        for label, colour in zip(labels, ('#ff0000', '#00ff00', '#0000ff')):
            if label:
                axes.plot([], [], '-' if line_segments else 'o', color=colour, label=label)
                self._band_colours[label] = colour
        if any(labels):
            axes.legend(loc='upper right', frameon=True, fontsize=9)

    def _format_band_axes(self, axes, spin):
        reference = self._energy_reference(spin)
        axes.set_xlim(self.bands.kpath[0], self.bands.kpath[-1])
        # The window spinboxes are always read relative to the Fermi level, so
        # switching the alignment off shifts the view rather than losing it.
        axes.set_ylim(self.emin_spin.value() + reference,
                      self.emax_spin.value() + reference)

        if self.bands.ticks:
            axes.set_xticks([position for position, _ in self.bands.ticks])
            axes.set_xticklabels([label for _, label in self.bands.ticks])
            for position, _ in self.bands.ticks[1:-1]:
                axes.axvline(position, color='#666666', lw=0.8)
        else:
            # No high-symmetry points to mark: say what the axis really is.
            axes.set_xticks(np.linspace(0, max(self.bands.kpath[-1], 1), 5))
            axes.set_xlabel(self.bands.kpath_label)

        axes.axhline(reference, color='#d62728', linestyle='--', lw=1.0)

        label = '$E - E_F$ (eV)' if self.fermi_checkbox.isChecked() else '$E$ (eV)'
        axes.set_ylabel(label, fontsize=12)
        axes.grid(True, axis='y', linestyle=':', alpha=0.4)

    def _plot_dos(self, axes, spin):
        axes.set_visible(self.dos_checkbox.isChecked())
        if not self.dos_checkbox.isChecked():
            return

        axes.tick_params(labelleft=False)
        axes.grid(True, linestyle=':', alpha=0.4)

        source = self.dos_source_combo.currentData()
        if source == DOS_PROJECTED and self.dos_bands is not None:
            self._plot_projected_dos(axes, spin)
        else:
            self._plot_file_dos(axes, spin)

        axes.set_xlabel(self._dos_axis_label(), fontsize=8)
        axes.axhline(self._energy_reference(spin),
                     color='#d62728', linestyle='--', lw=1.0)

    def _plot_projected_dos(self, axes, spin):
        """DOS computed from the projection cube, decomposed like the bands.

        The same Mulliken weights that colour the bands are broadened onto an
        energy grid, so the panel answers the same question the plot does.
        The grid covers the energy window on display, at a spacing set by the
        broadening, whatever the range of the eigenvalues.
        """
        grouping = self._dos_grouping()
        try:
            grid, curves = self.dos_bands.density_of_states(
                sigma=max(self.broadening_spin.value(), MIN_COMPUTED_BROADENING),
                spin=min(spin, self.dos_bands.n_spins - 1),
                grouping=grouping,
                relative=True,
                window=(self.emin_spin.value(), self.emax_spin.value()))
        except Exception as error:
            axes.text(0.5, 0.5, 'DOS failed:\n%s' % error, transform=axes.transAxes,
                      ha='center', va='center', color='#888888', fontsize=8)
            axes.set_xticks([])
            return

        grid = grid + self._dos_shift(
            self.dos_bands.fermi_level[min(spin, self.dos_bands.n_spins - 1)])

        axes.plot(curves['Total'], grid, color='#333333', lw=1.2, label='Total')
        axes.fill_betweenx(grid, 0, curves['Total'], color='#333333', alpha=0.10)
        maximum = self._visible_maximum(grid, curves['Total'], spin)

        # Order by peak height so the legend reads top-down, but take the
        # colour from the band panel wherever the same projection is drawn
        # there, so the two halves of the figure agree.
        ordered = sorted((item for item in curves.items() if item[0] != 'Total'),
                         key=lambda item: -float(np.max(item[1])))
        spare = [colour for colour in PALETTE
                 if colour not in self._band_colours.values()]
        for index, (name, curve) in enumerate(ordered):
            colour = self._band_colours.get(name)
            if colour is None:
                colour = spare[index % len(spare)] if spare else PALETTE[index % len(PALETTE)]
            axes.plot(curve, grid, color=colour, lw=1.0, label=name)
            maximum = max(maximum, self._visible_maximum(grid, curve, spin))

        if maximum > 0:
            axes.set_xlim(0, maximum * 1.1)
        handles, labels = axes.get_legend_handles_labels()
        if len(labels) > 1:
            axes.legend(loc='upper right', fontsize=7, frameon=True, handlelength=1.0)

    def _plot_file_dos(self, axes, spin):
        """Total DOS read from the PostProcessCQ output files."""
        curves = self._dos_curves(spin)
        if not curves:
            axes.text(0.5, 0.5, 'No DOS data', transform=axes.transAxes,
                      ha='center', va='center', color='#888888', fontsize=9)
            axes.set_xticks([])
            return

        maximum = 0.0
        for energy, values, colour in curves:
            axes.plot(values, energy, color=colour, lw=1.2)
            axes.fill_betweenx(energy, 0, values, color=colour, alpha=0.15)
            maximum = max(maximum, self._visible_maximum(energy, values, spin))

        if maximum > 0:
            axes.set_xlim(0, maximum * 1.1)

    def _visible_maximum(self, energy, values, spin):
        """Largest value of a DOS curve inside the energy window on display.

        The panel is scaled to it, so that a peak outside the window, a
        semicore level for instance, does not flatten the curve that is shown.
        """
        reference = self._energy_reference(spin)
        low, high = sorted((self.emin_spin.value() + reference,
                            self.emax_spin.value() + reference))
        inside = (energy >= low) & (energy <= high)
        return float(np.max(values[inside])) if np.any(inside) else 0.0

    def _dos_grouping(self):
        """Decompose the DOS the way the bands are projected."""
        mode = self.mode_combo.currentText()
        if mode == MODE_SPECIES:
            return 'species'
        if mode in (MODE_ANGULAR, MODE_RGB):
            return 'angular_momentum'
        if mode == MODE_ATOM_ORBITAL:
            return 'atom'
        return None

    def _dos_axis_label(self):
        source = self.dos_source_combo.currentData()
        if source == DOS_PROJECTED and self.dos_bands is not None:
            origin = 'this calculation'
            if self.dos_directory and self.dos_directory != self.current_directory:
                origin = os.path.basename(self.dos_directory.rstrip(os.sep))
            label = 'DOS (states/eV)\nprojected, from %s' % origin
            if not self.dos_bands.is_brillouin_zone_sample():
                label += '\n(k-path only, not a BZ sample)'
            return label
        origin = (self.pdos or {}).get('total_dos_source')
        if origin and self.dos_directory and self.dos_directory != self.current_directory:
            origin = '%s/%s' % (os.path.basename(self.dos_directory.rstrip(os.sep)), origin)
        return 'DOS (states/eV)' if not origin else 'DOS (states/eV)\nfrom %s' % origin

    def _dos_curves(self, spin):
        """DOS curves on the same energy reference as the band panel.

        ``load_all_pdos`` refers the energies of each spin channel to the
        Fermi level of that channel, so an unaligned band panel needs that
        level added back.
        """
        if not self.pdos:
            return []

        total = self.pdos.get('total_dos') or {}
        sigma = self.broadening_spin.value()

        curves = []
        for channel, data in total.items():
            if not isinstance(channel, int):
                continue
            level = data.get('fermi_level', total.get('fermi_level', self._fermi_level(spin)))
            energy = np.asarray(data['energy']) + self._dos_shift(level)
            values = gaussian_broaden(energy, np.asarray(data['total']), sigma)
            curves.append((energy, np.abs(values), '#333333' if channel == 1 else '#777777'))
        return curves

    # ------------------------------------------------------------------
    # Hover
    # ------------------------------------------------------------------
    def _prepare_picker(self, spin, offset):
        """Cache the point cloud the hover handler searches."""
        if self.bands is None:
            self._picker = None
            return

        energies = self.bands.energies[spin] - offset
        self._picker = {
            'spin': spin,
            'offset': offset,
            'energies': energies,
            'kpath': self.bands.kpath,
        }

    def on_hover(self, event):
        axes = self.canvas.band_axes
        if self._picker is None or event.inaxes is not axes:
            if self._clear_hover():
                self.canvas.draw_idle()
            return

        kpath = self._picker['kpath']
        energies = self._picker['energies']

        x_range = axes.get_xlim()[1] - axes.get_xlim()[0]
        y_range = axes.get_ylim()[1] - axes.get_ylim()[0]
        if x_range <= 0 or y_range <= 0:
            return

        # Search in axis-normalised coordinates so the two very different units
        # contribute comparably to the distance.
        dx = (kpath - event.xdata) / x_range
        dy = (energies - event.ydata) / y_range
        distance = np.sqrt(dx[:, None] ** 2 + dy ** 2)
        kpoint, band = np.unravel_index(int(np.argmin(distance)), distance.shape)

        if distance[kpoint, band] > 0.03:
            if self._clear_hover():
                self.canvas.draw_idle()
            return

        self._show_hover(kpoint, band)
        self.canvas.draw_idle()

    def _clear_hover(self):
        cleared = False
        if self._hover_annotation is not None:
            self._hover_annotation.remove()
            self._hover_annotation = None
            cleared = True
        if self._hover_marker is not None:
            self._hover_marker.remove()
            self._hover_marker = None
            cleared = True
        return cleared

    def _show_hover(self, kpoint, band):
        self._clear_hover()

        axes = self.canvas.band_axes
        energy = self._picker['energies'][kpoint, band]
        x = self._picker['kpath'][kpoint]
        band_number = self.bands.band_indices[band]

        lines = [f"Band {band_number}"]
        if self.bands.kpoints_fractional is not None:
            fractional = self.bands.kpoints_fractional[kpoint]
            lines.append("k = (%.3f, %.3f, %.3f)" % tuple(fractional))
        lines.append("k-dist = %.3f $\\AA^{-1}$" % x)
        prefix = "$E - E_F$" if self.fermi_checkbox.isChecked() else "$E$"
        lines.append("%s = %.3f eV" % (prefix, energy))
        lines.extend(self._contribution_lines(kpoint, band_number))

        self._hover_marker = axes.plot([x], [energy], 'o', markersize=8,
                                       markerfacecolor='none',
                                       markeredgecolor='#d62728', zorder=6)[0]
        self._hover_annotation = axes.annotate(
            "\n".join(lines), xy=(x, energy), xytext=(12, 12),
            textcoords='offset points', fontsize=8.5, zorder=7,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#ffffe0',
                      edgecolor='#888888', alpha=0.95))

    def _hover_breakdown(self):
        """How to aggregate the tooltip percentages, for the current mode.

        The tooltip should answer the question the plot is asking: in species
        mode it breaks the state down by species, in angular-momentum mode by
        s/p/d, and only in atom-and-orbital mode does it name individual
        orbitals.  ``count`` of ``None`` lists every group, which is what you
        want when there are only a handful.
        """
        mode = self.mode_combo.currentText()
        if mode == MODE_SPECIES:
            return 'species', None
        if mode == MODE_ANGULAR:
            return 'angular_momentum', None
        if mode == MODE_ATOM_ORBITAL:
            return 'atom_orbital', 3
        if len(self.bands.basis_map.species) > 1:
            # No projection selected: species is the most informative summary,
            # unless there is only one, in which case angular momentum is.
            return 'species', None
        return 'angular_momentum', None

    def _contribution_lines(self, kpoint, band_number):
        """Break the hovered state down the way the current mode projects it."""
        if not self.bands.has_projections:
            return []
        if band_number not in self.bands.projected_bands:
            return ["(outside the projected energy window)"]

        position = self.bands.projected_bands.index(band_number)
        if self.mode_combo.currentText() == MODE_RGB:
            return self._rgb_contribution_lines(kpoint, position)

        grouping, count = self._hover_breakdown()
        contributions = self.bands.top_contributions(
            kpoint, position, spin=self._current_spin(),
            count=count, grouping=grouping)
        if not contributions:
            return ["(no coefficients at this k-point)"]
        return ["%s: %.1f%%" % (label, 100.0 * fraction)
                for label, fraction in contributions]

    def _rgb_contribution_lines(self, kpoint, position):
        """Report the three mixed channels, since those are what is coloured."""
        lines = []
        for entry in self._selected_projections():
            label, weights = entry[0], entry[-1]
            if label is None or weights is None:
                continue
            value = weights[kpoint, position]
            if not np.isfinite(value):
                return ["(no coefficients at this k-point)"]
            lines.append("%s: %.1f%%" % (label, 100.0 * value))
        return lines or ["(no channels selected)"]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def export_plot(self):
        if self.bands is None:
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Save Plot", "band_structure.pdf",
            "PDF Files (*.pdf);;SVG Images (*.svg);;PNG Images (*.png)")

        if filepath:
            self.canvas.fig.savefig(filepath, bbox_inches='tight', dpi=300)
            QMessageBox.information(self, "Success", f"Plot saved to:\n{filepath}")
