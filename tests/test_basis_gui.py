import numpy as np
import pytest
from conquest_gui.basis_gui import ConquestBasisGUI, IonPlotWidget
from unittest.mock import patch, MagicMock

@pytest.fixture
def app(qapp):
    return qapp

def test_clear_tabs(app):
    gui = ConquestBasisGUI()

    # Mock parse_ion_file so we don't need actual files
    with patch('conquest_gui.basis_gui.parse_ion_file') as mock_parse:
        mock_ion_data = MagicMock()
        mock_ion_data.symbol = "O"
        mock_parse.return_value = mock_ion_data

        gui.add_ion_tab("dummy1.ion")
        gui.add_ion_tab("dummy2.ion")

        assert gui.ion_tabs.count() == 2

        gui.clear_tabs()
        assert gui.ion_tabs.count() == 0


def _synthetic_paos():
    """An s and a d shell whose stored tables are finite and non-zero at r = 0.

    .ion files store f(r) = R_l(r) / r**l, so for the d shell f(0) is finite
    even though the physical radial function R_2(r) must vanish at the origin.
    """
    r = np.linspace(0.0, 6.0, 200)
    s_f = np.exp(-r)                     # R_0(r) == f(r), peaks at r = 0
    d_f = 0.75 * np.exp(-((r - 1.5) ** 2))  # f(0) ~ 0.075, never zero near 0
    return [
        {"n": 3, "l": 0, "z": 1, "is_pol": 0, "r": list(r), "f": list(s_f)},
        {"n": 3, "l": 2, "z": 1, "is_pol": 1, "r": list(r), "f": list(d_f)},
    ]


def test_plot_paos_multiplies_radial_by_r_pow_l(app):
    paos = _synthetic_paos()
    widget = IonPlotWidget()
    widget.plot_paos(paos)

    lines = {line.get_label(): line for line in widget.figure.axes[0].lines
             if line.get_label() in ("3s (zeta=1)", "3d (zeta=1) [pol]")}
    assert set(lines) == {"3s (zeta=1)", "3d (zeta=1) [pol]"}

    r = np.asarray(paos[0]["r"])
    d_f = np.asarray(paos[1]["f"])

    # s shell (l = 0): plotted curve is the stored table, unchanged.
    np.testing.assert_allclose(lines["3s (zeta=1)"].get_ydata(),
                               np.asarray(paos[0]["f"]))

    # d shell (l = 2): stored table is finite at the origin, but the plotted
    # radial function R_2(r) = r**2 * f(r) goes to zero as r -> 0.
    d_plotted = np.asarray(lines["3d (zeta=1) [pol]"].get_ydata())
    assert abs(d_f[0]) > 0.05           # stored f(r) does NOT vanish at r = 0
    assert d_plotted[0] == 0.0          # plotted R_2(0) == 0 exactly
    peak = np.abs(d_plotted).max()
    near_origin = np.abs(d_plotted[r < 0.3]).max()
    assert near_origin < 0.02 * peak    # R_2(r) -> 0 in a neighbourhood of 0
    np.testing.assert_allclose(d_plotted, r ** 2 * d_f)


def _d_line(widget):
    for line in widget.figure.axes[0].lines:
        if line.get_label() == "3d (zeta=1) [pol]":
            return np.asarray(line.get_ydata())
    raise AssertionError("d-shell line not found")


def test_plot_paos_raw_toggle_keeps_stored_table(app):
    paos = _synthetic_paos()
    d_f = np.asarray(paos[1]["f"])

    widget = IonPlotWidget()

    # raw=True: plot f(r) exactly as stored, r**l factor NOT applied.
    widget.plot_paos(paos, raw=True)
    assert widget.raw_pao_check.isChecked()
    np.testing.assert_allclose(_d_line(widget), d_f)
    assert widget.figure.axes[0].get_ylabel() == "Stored PAO table $f(r)$"

    # Flipping the checkbox off re-draws the physical radial function.
    widget.raw_pao_check.setChecked(False)
    np.testing.assert_allclose(_d_line(widget),
                               np.asarray(paos[1]["r"]) ** 2 * d_f)
    assert widget.figure.axes[0].get_ylabel() == "Radial Function $R(r)$"


def test_plot_paos_raw_checkbox_hidden_for_other_plots(app):
    widget = IonPlotWidget()
    assert not widget.raw_pao_check.isVisibleTo(widget)
    widget.plot_kbs([])
    assert not widget.raw_pao_check.isVisibleTo(widget)
    widget.plot_paos(_synthetic_paos())
    assert widget.raw_pao_check.isVisibleTo(widget)
