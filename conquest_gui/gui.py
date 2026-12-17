"""The main window: prepare, run and follow a CONQUEST calculation."""

import contextlib
import os
import sys

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSlider, QSplitter, QTextEdit, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from conquest_tools.input_schema import load_default_inputs
from conquest_tools.io import (
    RUN_ABORTED, RUN_FINISHED, combine_data, conquest_run_state, find_structure_file,
    parse_conquest_input, parse_conquest_out_metrics,
)
from conquest_tools.io.input import read_flag
from conquest_tools.io.out import RELAXATION_RUNS, run_type_of
from conquest_tools.io.structure import read_trajectory_file

from . import __release_date__, __version__
from .config import launch_command, load_config
from .monitor_plots import monitor_plots
from .parameters import SOURCE_COLORS, parameter_groups, system_information
from .run_thread import STOP_GRACE_SECONDS, ResourceMonitor, RunThread
from .structure_view import StructureView, atoms_of

STYLE_SHEET = """
QMainWindow, QWidget {
    background-color: #f1f3f5;
    color: #000000;
}
QLabel, QCheckBox {
    background-color: transparent;
}
QGroupBox {
    border: 1px solid #ced4da;
    border-radius: 8px;
    margin-top: 15px;
    font-weight: bold;
    background-color: #ffffff;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 5px;
    color: #212529;
    top: 0px;
}
QPushButton {
    background-color: #4dabf7;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #3b8fd9;
}
QPushButton:pressed {
    background-color: #2a7cbd;
}
QPushButton:disabled {
    background-color: #e9ecef;
    color: #adb5bd;
}
QPushButton#clearButton {
    background-color: #ffc9c9;
    color: #c92a2a;
}
QPushButton#clearButton:hover {
    background-color: #ffa8a8;
}
QPushButton#clearButton:pressed {
    background-color: #ff8787;
}
QPushButton#exitButton {
    background-color: #e03131;
    color: white;
}
QPushButton#exitButton:hover {
    background-color: #c92a2a;
}
QPushButton#exitButton:pressed {
    background-color: #b02525;
}
QLineEdit, QTextEdit, QTreeWidget {
    background-color: #ffffff;
    border: 1px solid #ced4da;
    border-radius: 6px;
    padding: 6px;
}
QLineEdit:focus, QTextEdit:focus, QTreeWidget:focus {
    border: 1px solid #80bdff;
    outline: none;
}
QHeaderView::section {
    background-color: #f8f9fa;
    border: 1px solid #e9ecef;
    border-top: none;
    border-left: none;
    padding: 4px;
    font-weight: bold;
    color: #495057;
}
"""

# How often a calculation that is not finished is looked at again.
REFRESH_INTERVAL_MS = 30000

RUN_NAMES = {
    'static': 'Static calculation',
    'cg': 'Geometry optimization (CG)',
    'sqnm': 'Geometry optimization (SQNM)',
    'pulay': 'Geometry optimization (SQNM)',  # CONQUEST replaces pulay by sqnm
    'lbfgs': 'Geometry optimization (L-BFGS)',
    'md': 'Molecular dynamics',
}


class ConquestGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"CONQUEST-GUI v{__version__} ({__release_date__})")
        self.resize(1600, 1000)
        self.setStyleSheet(STYLE_SHEET)

        self.config = load_config()
        self.run_thread = None
        self.current_trajectory = None
        self.last_loaded_data = None
        # The viewers opened from here, by class name.
        self._viewers = {}
        # True from "Run Conquest" until the child process has exited.  The
        # output file of a previous run may still carry its end-of-run line
        # until CONQUEST replaces it, so it cannot be trusted then.
        self._run_active = False
        # True once a run launched from here has exited: the Results box then
        # keeps that run's own summary, exit code included.
        self._gui_run_ended = False
        # Size and modification time of the files the dashboard was last
        # drawn from, so an unchanged output is not re-parsed and re-plotted.
        self._monitor_signature = None
        # The output an earlier run left, while a new one has not replaced it.
        self._old_output = None
        # What the window filled in by itself, and for which input.
        self._filled_paths = {}
        self._filled_for = None
        # Same for the trajectory shown in the structure viewer.
        self._trajectory_signature = None

        self.init_ui()

        self.resource_monitor = ResourceMonitor()
        self.resource_monitor.update_stats.connect(self.update_resource_labels)
        self.resource_monitor.start()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # Left panel
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)

        self.create_file_selection_area(left_layout)
        self.create_static_dashboard(left_layout)
        self.create_control_panel(left_layout)
        self.create_resource_dashboard(left_layout)
        self.create_progress_dashboard(left_layout)
        self.create_results_area(left_layout)

        # Right panel
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)

        self.right_splitter = QSplitter(Qt.Vertical)

        self.viewer_widget = QWidget()
        self.viewer_layout = QVBoxLayout(self.viewer_widget)
        self.create_viewer_area(self.viewer_layout)

        self.params_widget = QWidget()
        self.params_layout = QVBoxLayout(self.params_widget)
        self.create_input_parameters_area(self.params_layout)

        self.right_splitter.addWidget(self.viewer_widget)
        self.right_splitter.addWidget(self.params_widget)

        self.right_splitter.setStretchFactor(0, 5)
        self.right_splitter.setStretchFactor(1, 5)
        self.right_splitter.setSizes([400, 400])

        right_layout.addWidget(self.right_splitter)

        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)

        # Monitor panel (initially hidden)
        self.monitor_widget = QWidget()
        self.monitor_layout = QVBoxLayout(self.monitor_widget)
        self.create_monitor_area(self.monitor_layout)
        self.monitor_widget.hide()
        splitter.addWidget(self.monitor_widget)

        # Set initial sizes to a 1:1 ratio for a 1600px wide window (monitor hidden)
        splitter.setSizes([800, 800, 0])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        self.main_splitter = splitter

    def create_file_selection_area(self, layout):
        group = QGroupBox("Input Files")
        vbox = QVBoxLayout(group)
        vbox.setSpacing(4)  # Make the rows more compact

        self.input_path_edit = self._path_row(vbox, "Conquest_input:", self.browse_file)
        self.coords_path_edit = self._path_row(
            vbox, "Structure file (coords.dat):", self.browse_file)
        self.ion_dir_edit = self._path_row(vbox, "Ion files directory:", self.browse_dir)
        self.output_file_path_edit = self._path_row(vbox, "Output file:", self.browse_file)
        self.output_file_path_edit.setPlaceholderText(
            "Auto-detect from IO.OutputFile (Conquest_out by default)")

        row = QHBoxLayout()
        load_btn = QPushButton("Load Data")
        load_btn.clicked.connect(self.load_data)
        row.addWidget(load_btn, stretch=85)
        clear_all_btn = QPushButton("Clear All")
        clear_all_btn.setObjectName("clearButton")
        clear_all_btn.clicked.connect(self.clear_all_inputs)
        row.addWidget(clear_all_btn, stretch=15)
        vbox.addLayout(row)
        layout.addWidget(group)

    @staticmethod
    def _path_row(layout, label, browse):
        """A labelled path with its Browse and Clear buttons; returns the edit."""
        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        edit = QLineEdit()
        row.addWidget(edit)
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(lambda: browse(edit))
        row.addWidget(browse_btn)
        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("clearButton")
        clear_btn.clicked.connect(edit.clear)
        row.addWidget(clear_btn)
        layout.addLayout(row)
        return edit

    def clear_all_inputs(self):
        for edit in (self.input_path_edit, self.coords_path_edit, self.ion_dir_edit,
                     self.output_file_path_edit):
            edit.clear()

    def browse_file(self, line_edit):
        path, _ = QFileDialog.getOpenFileName(self, "Select File")
        if path:
            line_edit.setText(path)

    def browse_dir(self, line_edit):
        path = QFileDialog.getExistingDirectory(self, "Select Directory")
        if path:
            line_edit.setText(path)

    def get_output_file_path(self, input_path=None):
        """Return the selected output path or resolve it from Conquest_input."""
        input_path = input_path or self.input_path_edit.text().strip()
        selected_path = self.output_file_path_edit.text().strip()

        if selected_path:
            if os.path.isabs(selected_path) or not input_path:
                return selected_path
            return os.path.normpath(
                os.path.join(os.path.dirname(input_path), selected_path))

        if not input_path or not os.path.exists(input_path):
            return ""

        input_data = parse_conquest_input(input_path)
        out_file_name = str(input_data.get('IO.OutputFile', 'Conquest_out')).strip()
        if os.path.isabs(out_file_name):
            return out_file_name
        return os.path.normpath(os.path.join(os.path.dirname(input_path), out_file_name))

    def create_static_dashboard(self, layout):
        group = QGroupBox("System Information")
        vbox = QVBoxLayout()
        self.sys_info_text = QTextEdit()
        self.sys_info_text.setReadOnly(True)
        self.sys_info_text.setMaximumHeight(150)
        vbox.addWidget(self.sys_info_text)
        group.setLayout(vbox)
        layout.addWidget(group)

    def create_control_panel(self, layout):
        group = QWidget()  # Using simple widget instead of groupbox for this
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(8)
        controls.setVerticalSpacing(6)

        controls.addWidget(QLabel("MPI:"), 0, 0)
        self.mpi_edit = QLineEdit(str(self.config.get("default_mpi_processes", 4)))
        self.mpi_edit.setMaximumWidth(50)
        controls.addWidget(self.mpi_edit, 0, 1)

        controls.addWidget(QLabel("OpenMP:"), 0, 2)
        self.omp_edit = QLineEdit(str(self.config.get("default_omp_threads", 1)))
        self.omp_edit.setMaximumWidth(50)
        controls.addWidget(self.omp_edit, 0, 3)

        self.ecores_checkbox = QCheckBox("E-cores only")
        if sys.platform != 'darwin':
            self.ecores_checkbox.setEnabled(False)
            self.ecores_checkbox.setToolTip("Only available on macOS")

        self.run_btn = QPushButton("Run Conquest")
        self.run_btn.clicked.connect(self.run_simulation)
        controls.addWidget(self.run_btn, 0, 4)

        if sys.platform.startswith('win'):
            self.run_btn.setEnabled(False)
            win_lbl = QLabel("(CONQUEST can only be executed on Linux or macOS)")
            win_lbl.setStyleSheet("color: gray;")
            controls.addWidget(win_lbl, 2, 0, 1, 8)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_simulation)
        controls.addWidget(self.stop_btn, 0, 5)

        # Keep this option directly below the execution settings.
        controls.addWidget(self.ecores_checkbox, 1, 0, 1, 4)

        self.pdos_btn = QPushButton("PDOS Viewer")
        self.pdos_btn.clicked.connect(self.open_pdos_gui)
        controls.addWidget(self.pdos_btn, 1, 4)

        self.bands_btn = QPushButton("Band Structure")
        self.bands_btn.clicked.connect(self.open_bands_gui)
        controls.addWidget(self.bands_btn, 1, 5)

        self.basis_btn = QPushButton("Basis Info")
        self.basis_btn.clicked.connect(self.open_basis_gui)
        controls.addWidget(self.basis_btn, 0, 6)

        self.potential_btn = QPushButton("Average Potential")
        self.potential_btn.clicked.connect(self.open_potential_gui)
        controls.addWidget(self.potential_btn, 1, 6)

        self.exit_btn = QPushButton("Exit")
        self.exit_btn.setObjectName("exitButton")
        self.exit_btn.clicked.connect(self.close)
        controls.addWidget(self.exit_btn, 1, 7)

        controls.setColumnStretch(8, 1)
        group.setLayout(controls)
        layout.addWidget(group)

    def create_resource_dashboard(self, layout):
        group = QGroupBox("Resource Monitor")
        hbox = QHBoxLayout()

        self.cpu_label = QLabel("CPU: 0%")
        self.mem_label = QLabel("Memory: 0%")
        self.disk_label = QLabel("Disk: 0%")

        hbox.addWidget(self.cpu_label)
        hbox.addWidget(self.mem_label)
        hbox.addWidget(self.disk_label)

        group.setLayout(hbox)
        layout.addWidget(group)

    def update_resource_labels(self, cpu, mem, disk):
        self.cpu_label.setText(cpu)
        self.mem_label.setText(mem)
        self.disk_label.setText(disk)

    def create_progress_dashboard(self, layout):
        group = QGroupBox("Simulation Progress")
        vbox = QVBoxLayout()

        self.progress_text = QTextEdit()
        self.progress_text.setReadOnly(True)
        vbox.addWidget(self.progress_text)

        group.setLayout(vbox)
        layout.addWidget(group, stretch=1)

    def create_results_area(self, layout):
        group = QGroupBox("Results")
        vbox = QVBoxLayout()
        self.results_label = QLabel("Simulation not started.")
        vbox.addWidget(self.results_label)
        group.setLayout(vbox)
        layout.addWidget(group)

    def create_viewer_area(self, layout):
        self.viewer_group = QGroupBox("Structure Viewer")
        self.structure_view = StructureView()
        QVBoxLayout(self.viewer_group).addWidget(self.structure_view)
        layout.addWidget(self.viewer_group)

        # Slider layout for trajectory preview
        self.slider_widget = QWidget()
        self.slider_layout = QHBoxLayout(self.slider_widget)
        self.slider_layout.setContentsMargins(0, 0, 0, 0)
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setMinimum(0)
        self.frame_slider.setMaximum(0)
        self.frame_slider.setValue(0)
        self.frame_slider.setEnabled(False)
        self.frame_label = QLabel("Frame: 0")

        self.slider_layout.addWidget(self.frame_label)
        self.slider_layout.addWidget(self.frame_slider)

        self.slider_widget.hide()
        layout.addWidget(self.slider_widget)

        self.frame_slider.valueChanged.connect(self.on_frame_slider_changed)

    def on_frame_slider_changed(self, value):
        self.frame_label.setText(f"Frame: {value}")
        self.render_structure(value, preserve_view=True)

    def create_monitor_area(self, layout):
        group = QGroupBox("Simulation Monitoring")
        vbox = QVBoxLayout()

        # Refresh row
        hbox = QHBoxLayout()
        self.refresh_monitor_btn = QPushButton("Refresh Now")
        self.refresh_monitor_btn.clicked.connect(
            lambda: self.update_monitor_dashboard(force=True))
        hbox.addWidget(self.refresh_monitor_btn)
        hbox.addStretch()
        self.monitor_status_label = QLabel("Waiting for data...")
        hbox.addWidget(self.monitor_status_label)
        vbox.addLayout(hbox)

        # Dashboard area
        self.monitor_scroll = QScrollArea()
        self.monitor_scroll.setWidgetResizable(True)
        self.monitor_content = QWidget()
        self.monitor_vbox = QVBoxLayout(self.monitor_content)
        self.monitor_vbox.setAlignment(Qt.AlignTop)

        # Will contain our plots dynamically
        self.monitor_plot_widgets = []

        self.monitor_scroll.setWidget(self.monitor_content)
        vbox.addWidget(self.monitor_scroll)

        group.setLayout(vbox)
        layout.addWidget(group)

        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self.update_monitor_dashboard)

    def create_input_parameters_area(self, layout):
        group = QGroupBox("Input Parameters")
        vbox = QVBoxLayout()

        self.params_tree = QTreeWidget()
        self.params_tree.setHeaderLabels(["Parameter", "Value", "Source"])
        self.params_tree.header().setSectionResizeMode(0, QHeaderView.Interactive)
        self.params_tree.header().setSectionResizeMode(1, QHeaderView.Stretch)
        self.params_tree.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)

        # In a 600px wide panel, allocate ~55% width to the first column (approx 330px)
        self.params_tree.setColumnWidth(0, 260)

        vbox.addWidget(self.params_tree)
        group.setLayout(vbox)
        layout.addWidget(group)

    def update_run_state(self, out_file_path):
        """Report in Results whether the run has ended, and stop polling once it has."""
        if self._run_active:
            return None

        state = conquest_run_state(out_file_path) if out_file_path else None
        if not self._gui_run_ended:
            if state == RUN_FINISHED:
                text = "Simulation finished."
            elif state == RUN_ABORTED:
                text = "Simulation stopped with an error."
            elif out_file_path and os.path.exists(out_file_path):
                text = "Simulation not finished: monitoring output."
            else:
                text = "Simulation not started."
            self.results_label.setText(text)

        if state is not None:
            # Nothing more will be written, so there is nothing to refresh.
            self.monitor_timer.stop()
        return state

    @staticmethod
    def _files_signature(paths):
        """(path, mtime, size) of each file, or None for a missing one."""
        signature = []
        for path in paths:
            try:
                info = os.stat(path)
                signature.append((path, info.st_mtime_ns, info.st_size))
            except OSError:
                signature.append((path, None))
        return tuple(signature)

    @staticmethod
    def _trajectory_paths(input_dir):
        # Prefer the XYZ trajectory, but CONQUEST can instead write its
        # animation as XSF.
        return [
            os.path.join(input_dir, "trajectory.xyz"),
            os.path.join(input_dir, "trajectory.xsf"),
        ]

    def _read_trajectory(self, input_dir):
        """Frames of the first trajectory file holding more than one frame.

        A single-frame file is not treated as a trajectory, so continue to
        the next available format.  A frame still being written by a running
        simulation can come back short, so frames whose atom count differs
        from the first are dropped.  The reason a file could not be read is
        left in ``trajectory_error``.
        """
        self.trajectory_error = None
        for trajectory_path in self._trajectory_paths(input_dir):
            if not os.path.exists(trajectory_path):
                continue
            try:
                trajectory = read_trajectory_file(trajectory_path)
            except Exception as e:
                self.trajectory_error = (f"{os.path.basename(trajectory_path)} cannot be read: "
                                         f"{e or type(e).__name__}")
                continue
            if trajectory:
                n_atoms = len(trajectory[0])
                trajectory = [frame for frame in trajectory if len(frame) == n_atoms]
            if trajectory and len(trajectory) > 1:
                return trajectory
        return None

    def refresh_trajectory(self, input_dir):
        """Pick up frames appended by a running MD or CG simulation.

        The viewer follows the newest frame when it was showing the last one,
        and otherwise stays on the frame the user chose.
        """
        signature = self._files_signature(self._trajectory_paths(input_dir))
        if signature == self._trajectory_signature:
            return
        self._trajectory_signature = signature

        trajectory = self._read_trajectory(input_dir)
        if not trajectory:
            return
        previous = self.current_trajectory
        # The file changed: as many frames as before can be another run's.
        # Fewer means a new run has started.
        was_following = (not previous or len(trajectory) < len(previous)
                         or not self.frame_slider.isEnabled()
                         or self.frame_slider.value() == self.frame_slider.maximum())
        self.current_trajectory = trajectory
        self.slider_widget.show()
        self.frame_slider.setEnabled(True)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(len(trajectory) - 1)
        if was_following:
            self.frame_slider.setValue(len(trajectory) - 1)
        self.frame_slider.blockSignals(False)

        frame = self.frame_slider.value()
        self.frame_label.setText(f"Frame: {frame}")
        if was_following:
            self.render_structure(frame, preserve_view=True)

    def update_monitor_dashboard(self, force=False, include_trajectory=True):
        input_path = self.input_path_edit.text()
        if not input_path or not os.path.exists(input_path):
            self.monitor_status_label.setText("No input file loaded.")
            return

        out_file_path = self.get_output_file_path(input_path)

        if not os.path.exists(out_file_path):
            self.monitor_status_label.setText(
                f"Output file not found: {os.path.basename(out_file_path)}")
            return

        if self._run_active and self._files_signature([out_file_path]) == self._old_output:
            self._clear_monitor_plots()
            self.monitor_status_label.setText("Waiting for the output of the new run.")
            return
        run_state = self.update_run_state(out_file_path)

        input_data = parse_conquest_input(input_path)
        run_type = run_type_of(input_data)

        # MD and relaxation runs append a frame to the trajectory at every step.
        if include_trajectory and run_type in ("md", *RELAXATION_RUNS):
            self.refresh_trajectory(os.path.dirname(input_path))

        # Rebuilding every plot is the expensive part of a refresh; skip it
        # while the input, output, md.stats and run status are unchanged.
        signature = self._files_signature([
            input_path,
            out_file_path,
            os.path.join(os.path.dirname(input_path), "md.stats"),
        ]) + (self.results_label.text(),)
        if not force and signature == self._monitor_signature:
            return
        self._monitor_signature = signature

        try:
            metrics = parse_conquest_out_metrics(out_file_path, run_type,
                                                 directory=os.path.dirname(input_path))
        except (OSError, ValueError) as error:
            # No dialog: this also runs by itself every half minute.
            self.monitor_status_label.setText(f"Cannot read the output: {error}")
            return
        self._clear_monitor_plots()
        self.monitor_plot_widgets = monitor_plots(run_type, metrics)
        for plot in self.monitor_plot_widgets:
            self.monitor_vbox.addWidget(plot)

        if self.monitor_plot_widgets:
            status = f"Updated (Run Type: {run_type})"
            if run_state is not None:
                status += " - final"
            self.monitor_status_label.setText(status)
        else:
            self._show_monitor_summary(run_type, input_data, out_file_path,
                                       metrics.get('summary', {}))

    def _clear_monitor_plots(self):
        for i in reversed(range(self.monitor_vbox.count())):
            widget = self.monitor_vbox.takeAt(i).widget()
            widget.setParent(None)
            widget.deleteLater()
        self.monitor_plot_widgets = []

    def _show_monitor_summary(self, run_type, parameters, output_path, summary):
        """Show available results when the output has no plottable history."""
        group = QGroupBox("Run summary")
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        def add_row(label, value):
            field = QLabel(str(value))
            field.setTextFormat(Qt.PlainText)
            field.setWordWrap(True)
            field.setTextInteractionFlags(Qt.TextSelectableByMouse)
            form.addRow(label, field)
            return field

        non_self_consistent = not read_flag(parameters, 'minE.SelfConsistent', True)
        run_name = RUN_NAMES.get(run_type, run_type)
        if run_type == 'static' and non_self_consistent:
            run_name = 'Non-self-consistent static calculation'
        add_row("Run type:", run_name)
        add_row("Status:", self.results_label.text())
        add_row("Output file:", os.path.basename(output_path)).setToolTip(output_path)

        # A sub-level that is not set inherits the general print level.
        print_level = parameters.get('IO.Iprint', '0')
        scf_level = parameters.get('IO.Iprint_SC', print_level)
        add_row("IO.Iprint:", print_level)
        add_row("IO.Iprint_SC:", scf_level)

        labels = {
            'scf_convergence': 'Last completed SCF:',
            'harris_foulkes_energy': 'Harris-Foulkes energy:',
            'dft_total_energy': 'DFT total energy:',
            'fermi_level': 'Fermi level:',
            'max_force': 'Maximum force:',
            'runtime': 'Total runtime:',
            'peak_memory': 'Peak memory:',
        }
        for key, label in labels.items():
            if key in summary:
                add_row(label, summary[key])

        if run_type == 'static':
            try:
                quiet_scf = int(scf_level) <= 0
            except ValueError:
                quiet_scf = False
            if non_self_consistent:
                explanation = ("SCF iteration history is not expected for a "
                               "non-self-consistent run.")
            elif quiet_scf:
                explanation = ("Detailed SCF output is disabled. Set IO.Iprint_SC 1 "
                               "in Conquest_input before the next run to record "
                               "SCF convergence curves.")
            else:
                explanation = "No SCF iteration history was found in this output."
        elif run_type == 'md':
            explanation = ("No MD history was found. Energy, temperature and pressure "
                           "plots are available when md.stats contains completed steps.")
        else:
            explanation = "No convergence history was found in this output."

        note = QLabel(explanation)
        note.setWordWrap(True)
        form.addRow(note)
        self.monitor_vbox.addWidget(group)
        self.monitor_status_label.setText("Latest output summary" if summary else "Run status")

    def load_data(self):
        """Read the calculation the paths point to and show all of it."""
        with self._errors_in_a_dialog("Cannot load the calculation"):
            self._load_data()

    @contextlib.contextmanager
    def _errors_in_a_dialog(self, title):
        """An error in a Qt slot would otherwise only reach the terminal."""
        try:
            yield
        except Exception as error:
            QMessageBox.critical(self, title, str(error) or type(error).__name__)

    def _load_data(self):
        # Freshly loaded data are described by their output file, not by a
        # run launched earlier in this session.
        self._gui_run_ended = False
        input_path = self.input_path_edit.text()
        if not os.path.isfile(input_path):
            input_path = ""
        directory = os.path.dirname(input_path)
        if input_path:
            self._fill_empty_paths(input_path, directory)

        data = combine_data(input_path, self.coords_path_edit.text(), self._ion_files())
        self.last_loaded_data = data
        self._show_output(self.get_output_file_path(input_path) if input_path else "")
        self._show_structure(directory if input_path else None)

        defaults = load_default_inputs()
        self.sys_info_text.setPlainText(system_information(data, defaults))
        self._show_parameters(parameter_groups(data['input'], defaults))

    def _fill_empty_paths(self, input_path, directory):
        """Show the files the input refers to, where the user gave no other."""
        if input_path != self._filled_for:
            # Those of the calculation shown before are not files of this one.
            for edit, text in self._filled_paths.items():
                if edit.text() == text:
                    edit.clear()
            self._filled_paths = {}
        edits = (self.output_file_path_edit, self.coords_path_edit, self.ion_dir_edit)
        empty = [edit for edit in edits if not edit.text().strip()]
        self._fill_output_path(input_path)
        if not self.coords_path_edit.text():
            # As the selected input names it, which need not be Conquest_input.
            path = find_structure_file(directory or '.', parse_conquest_input(input_path))
            self.coords_path_edit.setText(path or "")
        if not self.ion_dir_edit.text():
            self.ion_dir_edit.setText(directory or '.')
        self._filled_paths.update({edit: edit.text() for edit in empty})
        self._filled_for = input_path

    def _fill_output_path(self, input_path):
        """Show the output file of the input, unless the user selected one.

        A relative path is shown as :meth:`get_output_file_path` reads it:
        from the directory of the input file.
        """
        if self.output_file_path_edit.text().strip():
            return
        path = self.get_output_file_path(input_path)
        if not os.path.isabs(path):
            path = os.path.relpath(path, os.path.dirname(input_path) or '.')
        self.output_file_path_edit.setText(path)

    def _ion_files(self):
        """The ion files of the selected directory."""
        directory = self.ion_dir_edit.text()
        if not os.path.isdir(directory):
            return []
        return [os.path.join(directory, name) for name in sorted(os.listdir(directory))
                if name.endswith('.ion')]

    def _show_output(self, path):
        """Show the output file and follow it while its run is going."""
        self.progress_text.clear()
        if not os.path.isfile(path):
            self.monitor_widget.hide()
            self.monitor_timer.stop()
            self.update_run_state(None)
            return
        self._show_monitor()
        # The trajectory is read together with the structure.
        self.update_monitor_dashboard(force=True, include_trajectory=False)
        with open(path, encoding='utf-8', errors='replace') as handle:
            self.progress_text.setPlainText(handle.read())
        self._scroll_progress_to_end()

    def _show_monitor(self):
        self.monitor_widget.show()
        self.main_splitter.setSizes([533, 533, 534])
        self.monitor_timer.start(REFRESH_INTERVAL_MS)

    def _show_structure(self, directory):
        """Show the first frame of the trajectory, or the structure alone."""
        self.current_trajectory = None
        self.trajectory_error = None
        self._trajectory_signature = None
        if directory is not None:
            self._trajectory_signature = self._files_signature(
                self._trajectory_paths(directory))
            self.current_trajectory = self._read_trajectory(directory)

        has_trajectory = self.current_trajectory is not None
        problem = None if has_trajectory else self.trajectory_error
        self.slider_widget.setVisible(has_trajectory or problem is not None)
        self.frame_slider.setEnabled(has_trajectory)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setMaximum(len(self.current_trajectory) - 1 if has_trajectory else 0)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.frame_label.setText(problem or "Frame: 0")
        self.render_structure()

    def _show_parameters(self, groups):
        self.params_tree.clear()
        species_parent = None
        for group, rows in groups.items():
            if group.startswith('ChemicalSpecies.'):
                if species_parent is None:
                    species_parent = QTreeWidgetItem(["ChemicalSpecies", "", ""])
                    self.params_tree.insertTopLevelItem(0, species_parent)
                    species_parent.setExpanded(True)
                item = QTreeWidgetItem(species_parent, [group.split('.', 1)[1], "", ""])
            else:
                item = QTreeWidgetItem(self.params_tree, [group, "", ""])
            item.setExpanded(True)
            for row in rows:
                child = QTreeWidgetItem(item, list(row))
                for column in range(3):
                    child.setForeground(column, QBrush(QColor(SOURCE_COLORS[row[2]])))

    def render_structure(self, frame=0, preserve_view=False):
        """Show a frame of the trajectory, or the structure without one."""
        try:
            if self.current_trajectory:
                atoms = self.current_trajectory[frame]
            elif self.last_loaded_data and self.last_loaded_data['coords'].get('atoms'):
                atoms = atoms_of(self.last_loaded_data['coords'])
            else:
                self.structure_view.clear()
                return
            self.structure_view.show_atoms(atoms, preserve_view)
        except Exception as error:
            # The preview is a convenience: the rest of the window still works.
            self.structure_view.clear(f"Interactive preview unavailable: {error}")

    def log_progress(self, message):
        self.progress_text.append(message)
        self._scroll_progress_to_end()

    def _scroll_progress_to_end(self):
        scrollbar = self.progress_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def update_result_label(self, text):
        self.results_label.setText(text)

    def enable_run_controls(self, state):
        self.run_btn.setEnabled(state)
        self.stop_btn.setEnabled(not state)

    def open_basis_gui(self):
        """Open the basis viewer on the ion files of the selected directory."""
        ion_files = self._ion_files()
        if not ion_files:
            QMessageBox.warning(self, "No Ion Files",
                                "Please specify a directory with .ion files first.")
            return

        with self._errors_in_a_dialog("Cannot open the basis viewer"):
            from .basis_gui import ConquestBasisGUI
            window = self._show_viewer(ConquestBasisGUI)
            window.clear_tabs()
            for path in ion_files:
                window.add_ion_tab(path)

    def open_pdos_gui(self):
        with self._errors_in_a_dialog("Cannot open the PDOS viewer"):
            from .pdos_gui import PDOSGUI
            self._load_in_viewer(PDOSGUI)

    def open_bands_gui(self):
        with self._errors_in_a_dialog("Cannot open the band structure viewer"):
            from .bands_gui import BandStructureWindow
            self._load_in_viewer(BandStructureWindow)

    def open_potential_gui(self):
        with self._errors_in_a_dialog("Cannot open the potential viewer"):
            from .potential_gui import PotentialGUI
            self._load_in_viewer(PotentialGUI)

    def _show_viewer(self, viewer_class):
        """The window of a viewer, created on first use, brought to the front."""
        name = viewer_class.__name__
        if name not in self._viewers:
            self._viewers[name] = viewer_class()
        window = self._viewers[name]
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _load_in_viewer(self, viewer_class):
        """Open a viewer on the directory of the active calculation."""
        window = self._show_viewer(viewer_class)
        input_path = self.input_path_edit.text()
        if os.path.isfile(input_path):
            window.load_directory_path(os.path.dirname(input_path) or '.')

    def run_simulation(self):
        if self._run_active:
            return

        input_path = self.input_path_edit.text()
        if not os.path.isfile(input_path):
            self.results_label.setText("Error: Conquest_input not found!")
            return
        if os.path.basename(input_path) != 'Conquest_input':
            # CONQUEST reads no other name (input_module.f90), so it would run
            # whatever the file of that name in the directory says.
            self.results_label.setText(
                "Error: CONQUEST only reads a file named Conquest_input. Copy "
                f"{os.path.basename(input_path)} to a directory of its own under that name.")
            return

        try:
            command = launch_command(self.config, self.mpi_edit.text(),
                                     efficiency_cores=self.ecores_checkbox.isChecked())
        except ValueError as error:
            self.results_label.setText(f"Error: mpi_command of the settings file: {error}")
            return

        output_path = self.get_output_file_path(input_path)
        self._fill_output_path(input_path)

        self.run_thread = RunThread(command, os.path.dirname(os.path.abspath(input_path)),
                                    output_path, self.omp_edit.text())
        self.run_thread.log_signal.connect(self.log_progress)
        self.run_thread.result_signal.connect(self.update_result_label)
        self.run_thread.finished.connect(self.on_run_finished)
        self._run_active = True
        self._old_output = self._files_signature([output_path])
        self._gui_run_ended = False
        self.enable_run_controls(False)
        self.results_label.setText("Running...")
        self.progress_text.clear()
        self._show_monitor()
        self.update_monitor_dashboard(force=True)
        self.run_thread.start()

    def on_run_finished(self):
        """The child process has exited: take a last look at its output."""
        self._run_active = False
        self._gui_run_ended = True
        self.enable_run_controls(True)
        self.update_monitor_dashboard(force=True)
        # The process is gone, so the output can no longer change, even when
        # it ended without CONQUEST's end-of-run line (stopped or killed).
        self.monitor_timer.stop()

    def stop_simulation(self):
        if self.run_thread is not None:
            self.run_thread.stop()

    def closeEvent(self, event):
        self.stop_simulation()
        self.resource_monitor.stop()
        self.resource_monitor.wait()
        if self.run_thread is not None:
            # It kills what does not end by itself, so this is short.
            self.run_thread.wait(int(2000 * STOP_GRACE_SECONDS))
        self.monitor_timer.stop()
        self.structure_view.clear()
        event.accept()
