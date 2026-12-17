"""The basis viewer: PAOs, projectors and potentials of ion files."""

import os

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QGroupBox, QHBoxLayout, QMainWindow, QMessageBox,
    QPushButton, QSplitter, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from conquest_tools.io.ion import get_basis_set_type, parse_ion_file

from . import __release_date__, __version__
from .basis_plot import draw_kbs, draw_paos, draw_potentials


class IonPlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.layout = QVBoxLayout(self)

        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)

        # PAO-only control: plot the stored table f(r) as-is instead of the
        # physical radial function r**l * f(r). Hidden until plot_paos runs.
        self.raw_pao_check = QCheckBox("Show raw PAO table (no rℓ factor)")
        self.raw_pao_check.setToolTip(
            "Plot the PAO values f(r) exactly as tabulated in the .ion file.\n"
            "That is the form used for Gaussian fitting in the CONQUEST "
            "tutorials.\nUnchecked shows the physical radial function "
            "Rℓ(r) = r**l * f(r), which vanishes at r = 0 for l > 0."
        )
        self.raw_pao_check.setVisible(False)
        self.raw_pao_check.toggled.connect(self._on_raw_pao_toggled)

        self.layout.addWidget(self.toolbar)
        self.layout.addWidget(self.raw_pao_check)
        self.layout.addWidget(self.canvas)

        self._paos = None

    def _on_raw_pao_toggled(self, checked):
        if self._paos is not None:
            self._draw_paos(self._paos, raw=checked)

    def plot_paos(self, paos, raw=False):
        self._paos = paos
        self.raw_pao_check.setVisible(True)
        self.raw_pao_check.blockSignals(True)
        self.raw_pao_check.setChecked(raw)
        self.raw_pao_check.blockSignals(False)
        self._draw_paos(paos, raw=raw)

    def _draw_paos(self, paos, raw=False):
        draw_paos(self.figure, paos, raw=raw)
        self.canvas.draw()

    def plot_kbs(self, kbs):
        draw_kbs(self.figure, kbs)
        self.canvas.draw()

    def plot_potentials(self, vna, vlocal, core):
        draw_potentials(self.figure, vna, vlocal, core)
        self.canvas.draw()


class BasisDashboard(QWidget):
    def __init__(self, ion_data, parent=None):
        super().__init__(parent)
        self.ion_data = ion_data

        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        # Left side: Textual info
        info_group = QGroupBox("Basis Information")
        info_layout = QVBoxLayout(info_group)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        info_layout.addWidget(self.info_text)

        self.update_info_text()

        # Right side: Plots in tabs
        self.tabs = QTabWidget()

        self.pao_plot = IonPlotWidget()
        self.pao_plot.plot_paos(self.ion_data.paos)
        self.tabs.addTab(self.pao_plot, "PAOs")

        self.kb_plot = IonPlotWidget()
        self.kb_plot.plot_kbs(self.ion_data.kbs)
        self.tabs.addTab(self.kb_plot, "Projectors (KBs)")

        self.pot_plot = IonPlotWidget()
        self.pot_plot.plot_potentials(self.ion_data.vna, self.ion_data.vlocal, self.ion_data.core)
        self.tabs.addTab(self.pot_plot, "Potentials && Core")

        splitter.addWidget(info_group)
        splitter.addWidget(self.tabs)
        splitter.setSizes([331, 1109])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        layout.addWidget(splitter)

    def update_info_text(self):
        d = self.ion_data

        # Determine Basis Set type
        basis_set_type = get_basis_set_type(d)

        text = f"Element Symbol: {d.symbol}\n"
        text += f"Basis Set: {basis_set_type}\n"
        text += f"Mass: {d.mass}\n"
        text += f"Valence Charge: {d.valence_charge}\n"
        text += f"XC Functional: {d.xc_functional}\n"
        text += f"\n--- Basis Info ---\n{d.basis_info}\n"
        text += f"\n--- Pseudopotential Info ---\n{d.pseudo_info}\n"

        self.info_text.setPlainText(text)


class ConquestBasisGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"CONQUEST Basis Analyzer v{__version__} ({__release_date__})")
        self.resize(1440, 800)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        # Toolbar
        self.toolbar_layout = QHBoxLayout()
        self.load_btn = QPushButton("Open .ion file")
        self.load_btn.clicked.connect(self.load_file)
        self.toolbar_layout.addWidget(self.load_btn)

        self.toolbar_layout.addStretch()

        self.exit_btn = QPushButton("Exit")
        self.exit_btn.clicked.connect(self.close)
        self.toolbar_layout.addWidget(self.exit_btn)

        self.main_layout.addLayout(self.toolbar_layout)

        # Tab widget for multiple files/species
        self.ion_tabs = QTabWidget()
        self.main_layout.addWidget(self.ion_tabs)

        self.apply_stylesheet()

    def apply_stylesheet(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #f8f9fa; color: #343a40; }
            QPushButton {
                background-color: #4dabf7; color: white; border: none;
                border-radius: 4px; padding: 6px 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #3b8fd9; }
            QGroupBox {
                border: 1px solid #ced4da; border-radius: 6px;
                margin-top: 10px; font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px 0 3px; }
            QTextEdit { border: 1px solid #ced4da; border-radius: 4px; background-color: white; }
            QTabWidget::pane { border: 1px solid #ced4da; border-radius: 4px; }
            QTabBar::tab { background: #e9ecef; border: 1px solid #ced4da; padding: 6px 12px; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background: #ffffff; border-bottom-color: #ffffff; font-weight: bold; }
        """)

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open .ion file", "", "Ion files (*.ion);;All files (*.*)")
        if path:
            self.add_ion_tab(path)

    def clear_tabs(self):
        while self.ion_tabs.count() > 0:
            widget = self.ion_tabs.widget(0)
            self.ion_tabs.removeTab(0)
            widget.deleteLater()

    def add_ion_tab(self, filepath):
        try:
            ion_data = parse_ion_file(filepath)
            if not ion_data.symbol:
                ion_data.symbol = os.path.basename(filepath)

            dashboard = BasisDashboard(ion_data)
            self.ion_tabs.addTab(dashboard, ion_data.symbol or os.path.basename(filepath))
            self.ion_tabs.setCurrentWidget(dashboard)
        except Exception as e:
            QMessageBox.critical(self, "Error Loading File", str(e))
