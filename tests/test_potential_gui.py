"""Potential loading, correction semantics and compact main-GUI layout."""
import numpy as np

from conquest_gui.potential_gui import PotentialGUI


def test_corrected_and_uncorrected_curves(qtbot, tmp_path):
    (tmp_path / 'AveragedPotential.dat').write_text(
        '# Pt Potential Density V_dipole\n1 -0.5 0.001 0.2\n2 -0.4 0.002 0.1\n')
    window = PotentialGUI()
    qtbot.addWidget(window)
    window.load_directory_path(tmp_path)
    for index, expected in enumerate([
        [-0.5, -0.4], [-0.7, -0.5], [0.001, 0.002], [0.2, 0.1],
    ]):
        window.plot_combo.setCurrentIndex(index)
        window.canvas.draw()
        np.testing.assert_allclose(window.figure.axes[0].lines[0].get_ydata(), expected)


def test_missing_file_can_be_reloaded_and_dipole_modes_are_disabled(qtbot, tmp_path):
    window = PotentialGUI()
    qtbot.addWidget(window)
    window.load_directory_path(tmp_path)
    assert window.reload_btn.isEnabled()
    assert not window.plot_combo.isEnabled()
    assert 'SC.OutputAveragePotential T' in window.status_label.text()
    (tmp_path / 'AveragedPotential.dat').write_text('1 -0.5 0.001\n2 -0.4 0.002\n')
    window.reload()
    assert window.plot_combo.isEnabled()
    assert not window.plot_combo.model().item(1).isEnabled()
    assert not window.plot_combo.model().item(3).isEnabled()


def test_basis_is_grouped_with_setup_and_lower_row_keeps_original_width(qtbot, tmp_path, monkeypatch):
    from conquest_gui.gui import ConquestGUI
    monkeypatch.setenv('HOME', str(tmp_path))
    window = ConquestGUI()
    qtbot.addWidget(window)
    layout = window.basis_btn.parentWidget().layout()
    assert layout.getItemPosition(layout.indexOf(window.basis_btn)) == (0, 6, 1, 1)
    assert layout.getItemPosition(layout.indexOf(window.potential_btn)) == (1, 6, 1, 1)
    assert layout.getItemPosition(layout.indexOf(window.exit_btn)) == (1, 7, 1, 1)
    window.close()
