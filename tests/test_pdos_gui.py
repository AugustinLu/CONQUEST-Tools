"""GUI behaviour of the pDOS viewer: loading, plot modes and spin channels."""
import textwrap

import numpy as np
import pytest

from conquest_gui.pdos_gui import (
    PDOSGUI, SPIN_BOTH, SPIN_DIFFERENCE, SPIN_DOWN_ONLY, SPIN_UP_ONLY,
)
from conquest_tools.ldos import gaussian_broaden

# numpy.trapz is numpy.trapezoid from NumPy 2.0 on.
trapezoid = getattr(np, 'trapezoid', None) or np.trapz

ENERGIES = (-2.0, -1.0, 0.0, 1.0)


def _atom_file(spin_totals):
    """An Atom*DOS_l.dat with one block per spin: Energy, Total, s, p, d."""
    blocks = []
    for spin, totals in enumerate(spin_totals, start=1):
        rows = [
            f"# Spin {spin}",
            "# Original Fermi-level:     -5.95647 eV",
            "# Energy(eV)   pDOS(/eV)",
            "#                  Total         l=0         l=1         l=2",
        ]
        for energy, total in zip(ENERGIES, totals):
            rows.append(f"{energy:12.6f} {total:12.6f} {total:12.6f} 0.0 0.0")
        blocks.append("\n".join(rows))
    return "\n&\n".join(blocks) + "\n"


def _write_calculation(tmp_path, spin_totals):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / 'Conquest_input').write_text(textwrap.dedent("""\
        IO.Coordinates coords.dat
        %block ChemicalSpeciesLabel
        1  28.0855  Si
        %endblock ChemicalSpeciesLabel
        """))
    (tmp_path / 'coords.dat').write_text(
        "10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1\n"
    )
    (tmp_path / 'Atom0000001DOS_l.dat').write_text(_atom_file(spin_totals))
    return tmp_path


@pytest.fixture
def gui(qtbot):
    window = PDOSGUI()
    qtbot.addWidget(window)
    return window


@pytest.fixture
def spin_polarised(tmp_path):
    return _write_calculation(tmp_path / 'polarised', [(1.0, 2.0, 3.0, 4.0), (0.5, 1.0, 1.5, 2.0)])


@pytest.fixture
def unpolarised(tmp_path):
    return _write_calculation(tmp_path / 'unpolarised', [(1.0, 2.0, 3.0, 4.0)])


def test_initial_state_has_everything_disabled(gui):
    assert gui.windowTitle().startswith("CONQUEST PDOS Viewer")
    assert gui.load_btn.text() == "Load Directory"
    assert gui.reload_btn.text() == "Reload"
    assert not gui.reload_btn.isEnabled()
    assert not gui.export_btn.isEnabled()
    assert not gui.mode_combo.isEnabled()
    assert not gui.spin_combo.isEnabled()


def test_clear_layout(gui):
    import PySide6.QtWidgets as QtWidgets
    layout = QtWidgets.QVBoxLayout()
    layout.addWidget(QtWidgets.QLabel("Test"))
    assert layout.count() == 1
    gui.clear_layout(layout)
    assert layout.count() == 0


def test_loading_a_directory_enables_the_controls(gui, unpolarised):
    gui.load_directory_path(str(unpolarised))

    assert gui.data is not None
    assert gui.mode_combo.isEnabled()
    assert gui.export_btn.isEnabled()
    assert gui.reload_btn.isEnabled()
    assert "Si" in gui.sys_info_label.text()


def test_every_plot_mode_renders(gui, unpolarised):
    gui.load_directory_path(str(unpolarised))

    for index in range(gui.mode_combo.count()):
        gui.mode_combo.setCurrentIndex(index)
        for checkbox in gui.checkboxes.values():
            checkbox.setChecked(True)
        gui.plot_data()
        assert gui.canvas.axes.lines, f"no curves drawn in {gui.mode_combo.currentText()}"


def test_spin_selector_is_only_offered_for_spin_polarised_data(gui, unpolarised, spin_polarised):
    gui.load_directory_path(str(unpolarised))
    assert not gui.has_spin_polarised_data()
    assert not gui.spin_combo.isEnabled()

    gui.load_directory_path(str(spin_polarised))
    assert gui.has_spin_polarised_data()
    assert gui.spin_combo.isEnabled()


def _total_dos_curve(gui):
    """The y values of the black total-DOS curve."""
    for line in gui.canvas.axes.lines:
        if line.get_color() == '#000000':
            return np.asarray(line.get_ydata(), dtype=float)
    raise AssertionError("total DOS curve was not drawn")


def test_both_channels_mirror_spin_two_below_the_axis(gui, spin_polarised):
    gui.load_directory_path(str(spin_polarised))
    gui.spin_combo.setCurrentText(SPIN_BOTH)

    curves = [np.asarray(line.get_ydata(), dtype=float)
              for line in gui.canvas.axes.lines if line.get_color() == '#000000']
    assert len(curves) == 2
    assert np.allclose(curves[0], [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(curves[1], [-0.5, -1.0, -1.5, -2.0])


def test_a_single_channel_is_isolated_and_drawn_upwards(gui, spin_polarised):
    gui.load_directory_path(str(spin_polarised))

    gui.spin_combo.setCurrentText(SPIN_UP_ONLY)
    assert np.allclose(_total_dos_curve(gui), [1.0, 2.0, 3.0, 4.0])
    assert gui.canvas.axes.get_ylim()[0] > -1.0

    gui.spin_combo.setCurrentText(SPIN_DOWN_ONLY)
    assert np.allclose(_total_dos_curve(gui), [0.5, 1.0, 1.5, 2.0])


def test_difference_mode_shows_the_spin_polarisation(gui, spin_polarised):
    gui.load_directory_path(str(spin_polarised))
    gui.spin_combo.setCurrentText(SPIN_DIFFERENCE)

    assert np.allclose(_total_dos_curve(gui), [0.5, 1.0, 1.5, 2.0])


def test_broadening_preserves_the_integrated_weight():
    energy = np.linspace(-10.0, 10.0, 2001)
    dos = np.zeros_like(energy)
    dos[len(energy) // 2] = 1.0 / (energy[1] - energy[0])

    broadened = gaussian_broaden(energy, dos, 0.2)

    assert trapezoid(broadened, energy) == pytest.approx(1.0, rel=1e-3)


def test_band_path_directory_shows_its_pdos_companion(gui, tmp_path):
    band_run = tmp_path / 'bands'
    band_run.mkdir()
    (band_run / 'Conquest_input').write_text('Diag.KspaceLines T\n')
    _write_calculation(band_run / 'pdos', [(1.0, 2.0, 3.0, 4.0)])

    gui.load_directory_path(str(band_run))

    assert gui.current_directory == str(band_run / 'pdos')
    assert gui.status_label.text().endswith('DOS from pdos/')


def test_band_path_without_companion_warns(gui, tmp_path):
    run = _write_calculation(tmp_path / 'path', [(1.0, 2.0, 3.0, 4.0)])
    with open(run / 'Conquest_input', 'a') as f:
        f.write('Diag.KspaceLines T\n')

    gui.load_directory_path(str(run))

    assert gui.current_directory == str(run)
    assert 'does not sample the Brillouin zone' in gui.sys_info_label.text()


def test_eigenvalue_histograms_get_a_default_broadening(gui):
    import os
    from conquest_tools.ldos import DEFAULT_ENERGY_SIGMA

    si_cubic = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic')
    gui.load_directory_path(si_cubic)

    assert gui.broadening_spin.value() == DEFAULT_ENERGY_SIGMA
    gui.mode_combo.setCurrentText("Orbital-resolved DOS")
    assert 'Si_p' in gui.checkboxes


def test_a_broadening_of_zero_asked_for_is_kept(qtbot):
    """--broadening 0 was replaced by the default for a histogram."""
    import os
    from conquest_gui.pdos_gui import PDOSGUI

    window = PDOSGUI(initial_broadening=0.0)
    qtbot.addWidget(window)
    window.load_directory_path(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic'))
    assert window.broadening_spin.value() == 0.0


def test_projected_modes_explain_missing_projections(gui, tmp_path):
    run = tmp_path / 'total_only'
    run.mkdir()
    (run / 'DOS.dat').write_text("-1.0 0.0\n0.0 1.0\n1.0 0.0\n")

    gui.load_directory_path(str(run))
    gui.mode_combo.setCurrentText("Orbital-resolved DOS")

    texts = [gui.controls_layout.itemAt(i).widget().text()
             for i in range(gui.controls_layout.count())
             if gui.controls_layout.itemAt(i).widget() is not None]
    assert any('No projected DOS' in text for text in texts)


def test_axis_limits_follow_the_curves_in_the_window(gui):
    """A slightly negative Mulliken weight mirrored the whole axis, and a
    semicore peak outside the window set its scale."""
    energy = np.linspace(-40.0, 10.0, 5001)
    total = np.where(energy < -20.0, 100.0, 4.0)
    total[np.abs(energy - 5.0) < 0.5] = -0.1
    gui.data = {'total_dos': {1: {'energy': energy, 'total': total}}, 'pdos': {}}
    gui.plot_data()
    low, high = gui.canvas.axes.get_ylim()
    assert -0.5 < low < -0.1
    assert 4.0 < high < 5.0
