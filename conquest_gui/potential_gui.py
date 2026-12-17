"""Interactive viewer for CONQUEST planar-averaged potentials."""

import os
import sys

from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QComboBox, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from conquest_tools.io.potential import read_averaged_potential

from ._app import application
from . import __version__, __release_date__


class PotentialGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            f"CONQUEST Average Potential Viewer v{__version__} ({__release_date__})")
        self.resize(900, 650)
        self.data = None
        self.current_directory = None

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        controls = QHBoxLayout()
        self.load_btn = QPushButton("Load Directory")
        self.load_btn.clicked.connect(self.choose_directory)
        controls.addWidget(self.load_btn)
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.setEnabled(False)
        self.reload_btn.clicked.connect(self.reload)
        controls.addWidget(self.reload_btn)
        controls.addWidget(QLabel("Plot:"))
        self.plot_combo = QComboBox()
        self.plot_combo.addItems([
            "Potential (as written)", "Potential without dipole correction", "Density",
            "Dipole correction",
        ])
        self.plot_combo.setEnabled(False)
        self.plot_combo.currentIndexChanged.connect(self.plot_data)
        controls.addWidget(self.plot_combo)
        controls.addStretch(1)
        self.exit_btn = QPushButton("Exit")
        self.exit_btn.clicked.connect(self.close)
        self.exit_btn.setStyleSheet(
            "background-color: #d9534f; color: white; font-weight: bold;")
        controls.addWidget(self.exit_btn)
        layout.addLayout(controls)

        self.status_label = QLabel("Load a calculation directory containing AveragedPotential.dat.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.figure = Figure(figsize=(8, 5))
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

    def choose_directory(self):
        directory = QFileDialog.getExistingDirectory(self, "Select calculation directory")
        if directory:
            self.load_directory_path(directory)

    def load_directory_path(self, directory):
        self.current_directory = os.path.abspath(directory)
        self.reload()

    def reload(self):
        if not self.current_directory:
            return
        # A missing file may be written by a running calculation later.
        self.reload_btn.setEnabled(True)
        try:
            self.data = read_averaged_potential(
                os.path.join(self.current_directory, "AveragedPotential.dat"))
        except (OSError, ValueError) as error:
            self.data = None
            self.plot_combo.setEnabled(False)
            self.status_label.setText(
                f"{error}\nEnable SC.OutputAveragePotential T and set SC.SurfaceNormal x, y or z.")
            self.figure.clear()
            self.canvas.draw_idle()
            return

        self.reload_btn.setEnabled(True)
        self.plot_combo.setEnabled(True)
        for index in (1, 3):
            self.plot_combo.model().item(index).setEnabled(self.data.has_dipole_correction)
        if self.plot_combo.currentIndex() in (1, 3) and not self.data.has_dipole_correction:
            self.plot_combo.setCurrentIndex(0)
        corrected = "; dipole column detected" if self.data.has_dipole_correction else ""
        self.status_label.setText(
            f"{self.data.npoints} grid points loaded from AveragedPotential.dat{corrected}")
        self.plot_data()

    def plot_data(self):
        if self.data is None:
            return
        self.figure.clear()
        axes = self.figure.add_subplot(111)
        if self.plot_combo.currentIndex() == 2:
            axes.plot(self.data.point, self.data.density, color="#2b8a3e", label="Density")
            axes.set_ylabel("Planar-averaged electron density (e / Bohr³)")
        else:
            if self.plot_combo.currentIndex() == 3 and self.data.has_dipole_correction:
                values = self.data.dipole
                label = "Dipole correction"
            elif self.plot_combo.currentIndex() == 1 and self.data.has_dipole_correction:
                values = self.data.uncorrected_potential
                label = "Potential without dipole correction"
            else:
                values = self.data.potential
                label = "Potential (as written)"
            axes.plot(self.data.point, values, color="#1971c2", label=label)
            axes.set_ylabel("Planar-averaged potential (Ha)")
        axes.set_xlabel("Grid point")
        axes.grid(True, alpha=0.25)
        axes.legend()
        self.figure.tight_layout()
        self.canvas.draw_idle()


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(prog="conquest-potential",
                                     description="Planar-averaged potential and density of a CONQUEST calculation.")
    parser.add_argument("directory", nargs="?", help="Calculation directory")
    args, unknown = parser.parse_known_args(argv)
    if args.directory and not os.path.isdir(args.directory):
        parser.error(f"not a directory: {args.directory}")
    app = application(parser, unknown)
    window = PotentialGUI()
    window.show()
    if args.directory:
        window.load_directory_path(args.directory)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
