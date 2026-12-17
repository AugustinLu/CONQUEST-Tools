"""The PDOS viewer, with the LDOS profile as its second tab."""

import os

import numpy as np
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QScrollArea, QCheckBox, QGroupBox,
    QMessageBox, QSplitter, QDoubleSpinBox, QTabWidget
)
from PySide6.QtCore import Qt

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from conquest_tools.io.pdos import (
    SHELLS, WAVEFUNCTION_SOURCE, common_grid, load_all_pdos, rebin, resolve_dos_directory)
from conquest_tools.ldos import DEFAULT_ENERGY_SIGMA, HISTOGRAM_SOURCES, gaussian_broaden
from . import __version__, __release_date__
from .ldos_gui import LDOSPanel

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

# Energies (eV, from the Fermi level) shown before the user zooms.
ENERGY_WINDOW = (-10.0, 10.0)

SPIN_BOTH = "Both (up / down)"
SPIN_UP_ONLY = "Spin 1 (up) only"
SPIN_DOWN_ONLY = "Spin 2 (down) only"
SPIN_DIFFERENCE = "Difference (up - down)"


class PDOSGUI(QWidget):
    def __init__(self, initial_broadening=None):
        super().__init__()
        # A broadening given on the command line, 0 included, is kept.
        self.broadening_given = initial_broadening is not None
        self.initial_broadening = initial_broadening or 0.0

        self.setWindowTitle(f"CONQUEST PDOS Viewer v{__version__} ({__release_date__})")
        self.resize(1300, 800)

        self.data = None
        self.current_directory = None
        self._double_broadening_warning_active = False

        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout(self)

        # --- Top Bar ---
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

        # --- Splitter for Sidebar and Plot ---
        splitter = QSplitter(Qt.Horizontal)

        # --- Sidebar ---
        sidebar_widget = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_widget)

        # System Info GroupBox
        sys_info_group = QGroupBox("System Information")
        sys_info_layout = QVBoxLayout(sys_info_group)
        self.sys_info_label = QLabel("No system loaded.")
        self.sys_info_label.setWordWrap(True)
        sys_info_layout.addWidget(self.sys_info_label)
        sidebar_layout.addWidget(sys_info_group)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems([
            "Total DOS",
            "Species-resolved DOS",
            "Orbital-resolved DOS",
            "Atom-resolved DOS"
        ])
        self.mode_combo.currentIndexChanged.connect(self.update_controls)
        self.mode_combo.setEnabled(False)
        sidebar_layout.addWidget(QLabel("Plot Mode:"))
        sidebar_layout.addWidget(self.mode_combo)

        # Spin channel selection.  Only meaningful for a spin-polarised
        # calculation, so it stays disabled until one is loaded.
        self.spin_combo = QComboBox()
        self.spin_combo.addItems([
            SPIN_BOTH,
            SPIN_UP_ONLY,
            SPIN_DOWN_ONLY,
            SPIN_DIFFERENCE,
        ])
        self.spin_combo.currentIndexChanged.connect(self.on_spin_mode_changed)
        self.spin_combo.setEnabled(False)
        sidebar_layout.addWidget(QLabel("Spin channels:"))
        sidebar_layout.addWidget(self.spin_combo)

        # Broadening input
        broadening_layout = QHBoxLayout()
        broadening_layout.addWidget(QLabel("Broadening \u03C3 (eV):"))
        self.broadening_spin = QDoubleSpinBox()
        self.broadening_spin.setRange(0.0, 10.0)
        self.broadening_spin.setSingleStep(0.05)
        self.broadening_spin.setDecimals(3)
        self.broadening_spin.setValue(self.initial_broadening)
        self.broadening_spin.valueChanged.connect(self.on_broadening_changed)
        broadening_layout.addWidget(self.broadening_spin)
        sidebar_layout.addLayout(broadening_layout)

        # Scroll area for dynamic controls
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.controls_widget = QWidget()
        self.controls_layout = QVBoxLayout(self.controls_widget)
        self.controls_layout.setAlignment(Qt.AlignTop)
        self.scroll_area.setWidget(self.controls_widget)

        sidebar_layout.addWidget(self.scroll_area)
        splitter.addWidget(sidebar_widget)

        # --- Plot Area ---
        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)

        self.canvas = MplCanvas(self, width=8, height=6, dpi=100)
        self.toolbar = NavigationToolbar(self.canvas, self)

        plot_layout.addWidget(self.toolbar)
        plot_layout.addWidget(self.canvas)

        splitter.addWidget(plot_widget)

        # Set splitter sizes
        splitter.setSizes([350, 950])

        # The DOS view and the LDOS profile, which reads the same data.
        self.tabs = QTabWidget()
        self.tabs.addTab(splitter, "DOS")
        self.ldos_panel = LDOSPanel(self)
        self.tabs.addTab(self.ldos_panel, "LDOS profile")
        self.tabs.currentChanged.connect(self.on_tab_changed)
        main_layout.addWidget(self.tabs)

        # Store checkboxes to query them later
        self.checkboxes = {}

    def reload_directory(self):
        if self.current_directory:
            self._load_data(self.current_directory, preserve_state=True)

    def load_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select Directory with DOS files")
        if not directory:
            return
        self._load_data(directory, preserve_state=False)

    def load_directory_path(self, directory, preserve_state=False):
        """Load a known output directory without showing the file picker."""
        if directory:
            self._load_data(directory, preserve_state=preserve_state)

    @staticmethod
    def resolve_dos_directory(directory):
        """The directory whose DOS should be shown for ``directory``.

        A band-structure run samples lines through the Brillouin zone, so its
        eigenvalues do not give a DOS.  When it has a ``pdos/`` Monkhorst-Pack
        companion (as the examples' run scripts create) and no PostProcessCQ
        output of its own, the companion is shown instead.
        """
        return resolve_dos_directory(directory)

    def _load_data(self, directory, preserve_state=False):
        requested = directory
        if not preserve_state:
            directory = self.resolve_dos_directory(directory)
        self.status_label.setText(f"Loading data from {directory}...")
        self.repaint() # Force UI update

        try:
            self.data = load_all_pdos(directory)
            self.current_directory = directory
            self._double_broadening_warning_active = False

            if not self.data['total_dos'] and not self.data['pdos']:
                QMessageBox.warning(self, "Warning", "No DOS data found in this directory.")
                self.status_label.setText("No usable data found.")
                self.mode_combo.setEnabled(False)
                self.spin_combo.setEnabled(False)
                self.export_btn.setEnabled(False)
                self.reload_btn.setEnabled(False)
                self.ldos_panel.set_source(directory, self.data)
                return

            message = f"Loaded: {directory}"
            if directory != requested:
                message = (f"Loaded: {requested}  -  DOS from "
                           f"{os.path.relpath(directory, requested)}/")
            self.status_label.setText(message)
            self.mode_combo.setEnabled(True)
            self.export_btn.setEnabled(True)
            self.reload_btn.setEnabled(True)

            spin_polarised = self.has_spin_polarised_data()
            self.spin_combo.setEnabled(spin_polarised)
            if not spin_polarised:
                # A single-channel calculation has nothing to choose between.
                self.spin_combo.setCurrentText(SPIN_BOTH)

            # A histogram of individual states is unreadable unbroadened.
            if (not preserve_state and not self.broadening_given
                    and self.broadening_spin.value() == 0.0
                    and self.data.get('total_dos_source') in HISTOGRAM_SOURCES):
                self.broadening_spin.blockSignals(True)
                self.broadening_spin.setValue(DEFAULT_ENERGY_SIGMA)
                self.broadening_spin.blockSignals(False)

            self.update_system_info()
            self._update_controls(preserve_state=preserve_state)
            self._warn_if_double_broadened()
            self.ldos_panel.set_source(directory, self.data)
            self.on_tab_changed()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load data:\n{str(e)}")
            self.status_label.setText("Error loading data.")

    def on_tab_changed(self):
        # Export Plot saves the DOS figure; the LDOS tab has its own buttons.
        self.export_btn.setEnabled(bool(self.data) and self.tabs.currentIndex() == 0)

    def show_ldos_tab(self):
        self.tabs.setCurrentWidget(self.ldos_panel)

    def update_system_info(self):
        if not self.data:
            self.sys_info_label.setText("No system loaded.")
            return

        total_atoms = len(self.data['atom_species'])
        species_counts = {}
        for atom_idx, species_idx in self.data['atom_species'].items():
            label = self.data['species_labels'].get(species_idx, f"Species {species_idx}")
            species_counts[label] = species_counts.get(label, 0) + 1

        info_text = f"Total Atoms: {total_atoms}\n"
        for label, count in sorted(species_counts.items()):
            info_text += f"- {label}: {count}\n"

        # Process.RotatePDOS projects onto per-atom local axes; the l-resolved
        # curves plotted here are unaffected, but the orbital labels of any
        # m-resolved view would refer to those axes rather than the cell.
        total_source = self.data.get('total_dos_source')
        if total_source:
            info_text += f"\nTotal DOS from: {total_source}\n"
        if self.data.get('pdos_source') == WAVEFUNCTION_SOURCE:
            info_text += ("Projections: Mulliken, computed from Process*WF.dat "
                          "(bands with written coefficients only)\n")
        elif not self.data.get('pdos'):
            info_text += f"Projections: none. {self._why_no_projections()}\n"
        if self.data.get('kpoint_path'):
            info_text += ("\nWarning: these k-points lie on a band-structure "
                          "path, which does not sample the Brillouin zone, so "
                          "this is not a real DOS. Load a Monkhorst-Pack run.\n")

        if self.data.get('rotated_projection'):
            info_text += ("\nNote: projected onto rotated local axes "
                          "(Process.RotatePDOS T). totals of a shell are unaffected.\n")

        self.sys_info_label.setText(info_text.strip())

    def _why_no_projections(self):
        return self.data.get('projection_error') or (
            "It needs Atom*DOS*.dat from PostProcessCQ, or the Process*WF.dat "
            "and ProcessSij*WF.dat files written with IO.outputWF T, "
            "IO.write_proj_DOS T and IO.MatrixFile.BinaryFormat F.")

    def on_broadening_changed(self):
        self.plot_data()
        self._warn_if_double_broadened()

    def on_spin_mode_changed(self):
        self.plot_data()

    def has_spin_polarised_data(self):
        """Whether a second spin channel was written anywhere in the data."""
        if not self.data:
            return False
        if 2 in (self.data.get('total_dos') or {}):
            return True
        return any(2 in atom_data for atom_data in (self.data.get('pdos') or {}).values())

    def _warn_if_double_broadened(self):
        """Warn once while a second Gaussian broadening is active."""
        if not self.data:
            return

        source_sigma = self.data.get('source_broadening')
        viewer_sigma = self.broadening_spin.value()
        is_double_broadened = source_sigma is not None and source_sigma > 0.0 and viewer_sigma > 0.0

        if is_double_broadened and not self._double_broadening_warning_active:
            QMessageBox.warning(
                self,
                "Double Gaussian broadening",
                "The loaded DOS already reports non-zero Gaussian broadening "
                f"(sigma = {source_sigma:g} eV). Applying the viewer broadening "
                f"(sigma = {viewer_sigma:g} eV) will broaden it a second time."
            )
        self._double_broadening_warning_active = is_double_broadened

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
        if not self.data:
            return

        saved_state = {}
        if preserve_state:
            for key, cb in self.checkboxes.items():
                saved_state[key] = cb.isChecked()

        self.clear_layout(self.controls_layout)
        self.checkboxes = {}

        mode = self.mode_combo.currentText()

        if mode == "Total DOS":
            # No specific controls needed
            source = self.data.get('total_dos_source') or 'available data'
            lbl = QLabel(f"Plotting Total DOS from {source}")
            lbl.setWordWrap(True)
            self.controls_layout.addWidget(lbl)

        elif mode != "Total DOS" and not self.data.get('pdos'):
            lbl = QLabel(f"No projected DOS. {self._why_no_projections()}")
            lbl.setWordWrap(True)
            self.controls_layout.addWidget(lbl)

        elif mode == "Species-resolved DOS":
            # Get unique species
            species_set = set(self.data['species_labels'].values())
            # Add fallback for missing labels
            for atom_idx, species_idx in self.data['atom_species'].items():
                label = self.data['species_labels'].get(species_idx, f"Species {species_idx}")
                species_set.add(label)

            group_box = QGroupBox("Select Species")
            vbox = QVBoxLayout()
            for sp in sorted(species_set):
                cb = QCheckBox(sp)
                cb.setChecked(saved_state.get(sp, True))
                cb.stateChanged.connect(self.plot_data)
                vbox.addWidget(cb)
                self.checkboxes[sp] = cb
            group_box.setLayout(vbox)
            self.controls_layout.addWidget(group_box)

        elif mode == "Orbital-resolved DOS":
            # Need to get species and orbitals
            species_set = set()
            for atom_idx, species_idx in self.data['atom_species'].items():
                label = self.data['species_labels'].get(species_idx, f"Species {species_idx}")
                species_set.add(label)

            for sp in sorted(species_set):
                group_box = QGroupBox(f"{sp} Orbitals")
                vbox = QVBoxLayout()
                for orb in self._shells():
                    cb = QCheckBox(f"{sp} ({orb})")
                    cb_key = f"{sp}_{orb}"
                    cb.setChecked(saved_state.get(cb_key, True))
                    cb.stateChanged.connect(self.plot_data)
                    vbox.addWidget(cb)
                    self.checkboxes[cb_key] = cb
                group_box.setLayout(vbox)
                self.controls_layout.addWidget(group_box)

        elif mode == "Atom-resolved DOS":
            atoms = sorted(self.data['pdos'].keys())
            if not atoms:
                self.controls_layout.addWidget(QLabel("No Atom*DOS files found."))
            else:
                group_box = QGroupBox("Select Atoms")
                vbox = QVBoxLayout()

                # If too many atoms, maybe limit or add select all/none
                if len(atoms) > 20:
                    lbl = QLabel("Showing first 20 atoms.")
                    vbox.addWidget(lbl)
                    atoms = atoms[:20]

                for atom_idx in atoms:
                    species_idx = self.data['atom_species'].get(atom_idx, '?')
                    label = self.data['species_labels'].get(species_idx, f"Species {species_idx}")
                    cb = QCheckBox(f"Atom {atom_idx} ({label})")
                    cb_key = f"atom_{atom_idx}"
                    # Uncheck by default if many
                    default_checked = len(atoms) <= 5
                    cb.setChecked(saved_state.get(cb_key, default_checked))
                    cb.stateChanged.connect(self.plot_data)
                    vbox.addWidget(cb)
                    self.checkboxes[cb_key] = cb
                group_box.setLayout(vbox)
                self.controls_layout.addWidget(group_box)

        self.controls_layout.addStretch()
        self.plot_data()

    def plot_data(self):
        if not self.data:
            return

        self.canvas.axes.clear()
        mode = self.mode_combo.currentText()

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        color_idx = 0

        # Lowest and highest value drawn within ENERGY_WINDOW.
        lowest, highest = 0.0, 0.0
        spin_mode = self.spin_combo.currentText()

        def plot_curve(energy, dos, spin_idx, label, color):
            nonlocal lowest, highest

            sigma = self.broadening_spin.value()
            plotted_dos = gaussian_broaden(energy, dos, sigma)

            sign = 1 if spin_idx == 1 else -1
            y = sign * plotted_dos
            lbl = label if spin_idx == 1 else ""
            self.canvas.axes.plot(energy, y, label=lbl, color=color, lw=1.5)
            self.canvas.axes.fill_between(energy, 0, y, color=color, alpha=0.1)

            visible = y[(energy >= ENERGY_WINDOW[0]) & (energy <= ENERGY_WINDOW[1])]
            if visible.size:
                lowest = min(lowest, visible.min())
                highest = max(highest, visible.max())

        def plot_channels(curves_by_spin, key, label, color):
            """Draw one quantity, honouring the selected spin channels."""
            channels = {
                spin: curves for spin, curves in curves_by_spin.items()
                if isinstance(spin, int) and key in curves
            }
            if not channels:
                return

            if spin_mode == SPIN_DIFFERENCE and 1 in channels and 2 in channels:
                up, down = channels[1], channels[2]
                energy = common_grid([up['energy'], down['energy']])
                # Drawn as a single signed curve, so it keeps its own sign.
                plot_curve(energy, rebin(energy, up['energy'], up[key])
                           - rebin(energy, down['energy'], down[key]),
                           1, f"{label} (↑−↓)", color)
                return

            wanted = {SPIN_UP_ONLY: 1, SPIN_DOWN_ONLY: 2}.get(spin_mode)
            for spin_idx in sorted(channels):
                if wanted is not None and spin_idx != wanted:
                    continue
                # An isolated channel reads better drawn upwards; only the
                # combined view mirrors spin 2 below the axis.
                display_spin = 1 if wanted is not None else spin_idx
                plot_curve(channels[spin_idx]['energy'], channels[spin_idx][key],
                           display_spin, label, color)

        # Plot Total DOS as background in all modes if available
        if 'total_dos' in self.data and self.data['total_dos']:
            plot_channels(self.data['total_dos'], 'total', 'Total DOS', '#000000')

        # "Total DOS" has nothing to add to it.
        if mode == "Species-resolved DOS":
            species_data = self._sum_by_species(('total',))
            for sp, cb in self.checkboxes.items():
                if cb.isChecked() and sp in species_data:
                    c = colors[color_idx % len(colors)]
                    color_idx += 1
                    plot_channels(species_data[sp], 'total', sp, c)

        elif mode == "Orbital-resolved DOS":
            species_data = self._sum_by_species(self._shells())
            for key, cb in self.checkboxes.items():
                if cb.isChecked():
                    sp, orb = key.rsplit('_', 1)
                    if sp in species_data:
                        c = colors[color_idx % len(colors)]
                        color_idx += 1
                        plot_channels(species_data[sp], orb, f"{sp} ({orb})", c)

        elif mode == "Atom-resolved DOS":
            for key, cb in self.checkboxes.items():
                if cb.isChecked():
                    atom_idx = int(key.split('_')[1])
                    if atom_idx in self.data['pdos']:
                        c = colors[color_idx % len(colors)]
                        color_idx += 1
                        plot_channels(self.data['pdos'][atom_idx], 'total', f"Atom {atom_idx}", c)

        # Formatting
        self.canvas.axes.axvline(x=0, color='#666666', linestyle='--', linewidth=1.2, label='$E_F$')
        self.canvas.axes.axhline(y=0, color='#666666', linestyle='-', linewidth=0.6)

        self.canvas.axes.set_xlabel('Energy ($E - E_F$, eV)', fontsize=12)
        self.canvas.axes.set_ylabel('DOS (states/eV)', fontsize=12)
        self.canvas.axes.set_xlim(*ENERGY_WINDOW)

        # Limits follow what is drawn: a Mulliken curve can dip a little below
        # zero, which is no reason to leave half of the panel empty.
        if highest > lowest:
            margin = 0.05 * (highest - lowest)
            self.canvas.axes.set_ylim(lowest - margin, highest + margin)

        self.canvas.axes.grid(True, linestyle=':', alpha=0.6)

        # Legend
        handles, labels = self.canvas.axes.get_legend_handles_labels()
        if labels:
            # Remove duplicates
            by_label = dict(zip(labels, handles))
            self.canvas.axes.legend(by_label.values(), by_label.keys(), loc='upper right', frameon=True)

        self.canvas.draw()

    def _shells(self):
        """The shells any atom has a curve for: s, p, d and, if present, f."""
        present = {name for atom in self.data['pdos'].values()
                   for spin, curves in atom.items() if isinstance(spin, int)
                   for name in curves}
        return [shell for shell in SHELLS if shell in present]

    def _sum_by_species(self, shells):
        """Curves of every species, summed over its atoms.

        Returns ``{label: {spin: {'energy': ..., shell: ...}}}``; a shell that
        an atom has no orbitals of counts as zero.
        """
        species = {}
        for atom, channels in self.data['pdos'].items():
            index = self.data['atom_species'].get(atom)
            label = self.data['species_labels'].get(index, f"Species {index}")
            for spin, curves in channels.items():
                if not isinstance(spin, int):
                    continue
                energy = curves['energy']
                sums = species.setdefault(label, {}).setdefault(
                    spin, {'energy': energy, **{shell: np.zeros_like(energy) for shell in shells}})
                for shell in shells:
                    if shell in curves:
                        sums[shell] += rebin(sums['energy'], energy, curves[shell])
        return species

    def export_plot(self):
        if not self.data:
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Save Plot", "pdos_plot.png", "PNG Images (*.png);;PDF Files (*.pdf)"
        )

        if filepath:
            self.canvas.fig.savefig(filepath, bbox_inches='tight', dpi=300)
            QMessageBox.information(self, "Success", f"Plot saved to:\n{filepath}")
