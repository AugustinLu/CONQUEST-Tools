import os

import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection

from conquest_gui.bands_gui import (
    BandStructureWindow, MODE_ANGULAR, MODE_ATOM_ORBITAL, MODE_NONE,
    MODE_RGB, MODE_SPECIES, STYLE_COLORMAP, STYLE_FAT,
)

# numpy.trapz is numpy.trapezoid from NumPy 2.0 on.
trapezoid = getattr(np, 'trapezoid', None) or np.trapz

SI_CUBIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_si_cubic')


@pytest.fixture
def window(qtbot):
    view = BandStructureWindow()
    qtbot.addWidget(view)
    return view


@pytest.fixture
def loaded(window):
    window.load_directory_path(SI_CUBIC)
    return window


def test_initialisation(window):
    assert window.windowTitle().startswith("CONQUEST Band Structure Viewer")
    assert window.load_btn.text() == "Load Directory"
    assert not window.reload_btn.isEnabled()
    assert not window.export_btn.isEnabled()
    assert not window.mode_combo.isEnabled()


def test_loading_the_reference_calculation(loaded):
    assert loaded.bands is not None
    assert loaded.status_label.text().endswith(SI_CUBIC)
    assert loaded.mode_combo.isEnabled()
    assert loaded.export_btn.isEnabled()
    assert loaded.reload_btn.isEnabled()
    # Single-spin calculation, so the spin selector stays locked.
    assert not loaded.spin_combo.isEnabled()
    assert "Si: 8" in loaded.sys_info_label.text()


def test_projection_modes_build_their_controls(loaded):
    loaded.mode_combo.setCurrentText(MODE_SPECIES)
    assert list(loaded.checkboxes) == ['Si']

    loaded.mode_combo.setCurrentText(MODE_ANGULAR)
    assert list(loaded.checkboxes) == ['s', 'p', 'd']

    loaded.mode_combo.setCurrentText(MODE_ATOM_ORBITAL)
    assert loaded.selectors['atom'].maximum() == 8
    assert loaded.checkboxes['pz'].isChecked()

    loaded.mode_combo.setCurrentText(MODE_RGB)
    assert sorted(loaded.selectors) == ['B', 'G', 'R']
    # The l-resolved projections partition the basis, so they are the default.
    assert loaded.selectors['R'].currentData()[0] == 'orbital'


def test_every_mode_and_style_renders(loaded):
    for mode in (MODE_NONE, MODE_SPECIES, MODE_ANGULAR, MODE_ATOM_ORBITAL, MODE_RGB):
        loaded.mode_combo.setCurrentText(mode)
        loaded.canvas.draw()

    loaded.mode_combo.setCurrentText(MODE_ANGULAR)
    loaded.style_combo.setCurrentText(STYLE_COLORMAP)
    loaded.canvas.draw()
    assert loaded.canvas.band_axes.collections


def test_fermi_alignment_shifts_the_energy_window(loaded):
    loaded.emin_spin.setValue(-5.0)
    loaded.emax_spin.setValue(5.0)

    assert loaded.canvas.band_axes.get_ylim() == pytest.approx((-5.0, 5.0))

    loaded.fermi_checkbox.setChecked(False)
    fermi = float(loaded.bands.fermi_level[0])
    assert loaded.canvas.band_axes.get_ylim() == pytest.approx((-5.0 + fermi, 5.0 + fermi))


def test_rgb_rendering_switches_between_markers_and_line_segments(loaded):
    loaded.mode_combo.setCurrentText(MODE_RGB)
    axes = loaded.canvas.band_axes
    assert any(isinstance(item, PathCollection) for item in axes.collections)

    loaded.style_combo.setCurrentText(STYLE_COLORMAP)
    loaded.canvas.draw()
    assert any(isinstance(item, LineCollection) for item in axes.collections)
    assert not any(isinstance(item, PathCollection) for item in axes.collections)
    assert [line.get_marker() for line in axes.get_legend().get_lines()] == ['None'] * 3

    loaded.style_combo.setCurrentText(STYLE_FAT)
    assert any(isinstance(item, PathCollection) for item in axes.collections)
    assert not any(isinstance(item, LineCollection) for item in axes.collections)


def test_rgb_colormap_keeps_mesh_eigenvalues_as_points(loaded):
    loaded.bands.kpath_kind = 'mesh'
    loaded.mode_combo.setCurrentText(MODE_RGB)
    loaded.style_combo.setCurrentText(STYLE_COLORMAP)

    assert any(isinstance(item, PathCollection)
               for item in loaded.canvas.band_axes.collections)
    assert not any(isinstance(item, LineCollection)
                   for item in loaded.canvas.band_axes.collections)


@pytest.mark.parametrize('missing', [False, True])
def test_rgb_segments_mix_weights_and_respect_gaps(window, monkeypatch, missing):
    from types import SimpleNamespace

    window.style_combo.setCurrentText(STYLE_COLORMAP)
    window.bands = SimpleNamespace(
        kpath=np.arange(6, dtype=float), segments=[(0, 2), (3, 5)],
        is_kpoint_path=True)
    energies = np.arange(6, dtype=float).reshape(-1, 1)
    red = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0]).reshape(-1, 1)
    green = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0]).reshape(-1, 1)
    if missing:
        red[1] = green[1] = np.nan
    monkeypatch.setattr(window, '_projected_energies', lambda spin, offset: energies)
    monkeypatch.setattr(window, '_selected_projections',
                        lambda: [('Red', red), ('Green', green), (None, None)])

    window._plot_rgb(window.canvas.band_axes, 0, 0.0)
    collections = window.canvas.band_axes.collections
    assert collections
    assert all(isinstance(item, LineCollection) for item in collections)
    segments = np.concatenate([item.get_segments() for item in collections])
    expected_starts = [3, 4] if missing else [0, 1, 3, 4]
    np.testing.assert_allclose(segments[:, 0, 0], expected_starts)
    np.testing.assert_allclose(segments[:, 1, 0], np.array(expected_starts) + 1)
    colours = np.concatenate([item.get_colors() for item in collections])
    if missing:
        np.testing.assert_allclose(colours, [[1.0, 0.0, 0.0, 1.0]] * 2)
    else:
        np.testing.assert_allclose(colours[:2], [[2/3, 1/3, 0.0, 0.75]] * 2)
        np.testing.assert_allclose(colours[2:], [[1.0, 0.0, 0.0, 1.0]] * 2)


def test_rgb_colormap_with_no_channels_draws_no_projections(loaded):
    loaded.mode_combo.setCurrentText(MODE_RGB)
    loaded.style_combo.setCurrentText(STYLE_COLORMAP)
    for channel in ('R', 'G', 'B'):
        loaded.selectors[channel].setCurrentIndex(0)

    assert not loaded.canvas.band_axes.collections


def test_hover_reports_the_state_under_the_cursor(loaded):
    loaded.mode_combo.setCurrentText(MODE_ANGULAR)

    # Aim at a state that has projection data: the first finite total weight.
    totals = loaded.bands.get_weights('total')
    kpoint, position = [int(index) for index in np.argwhere(np.isfinite(totals))[0]]
    band_number = loaded.bands.projected_bands[position]
    band = loaded.bands.band_indices.index(band_number)

    class Event:
        pass

    event = Event()
    event.inaxes = loaded.canvas.band_axes
    event.xdata = float(loaded.bands.kpath[kpoint])
    event.ydata = float(loaded.bands.energies[0][kpoint, band] - loaded.bands.fermi_level[0])

    loaded.on_hover(event)

    assert loaded._hover_annotation is not None
    text = loaded._hover_annotation.get_text()
    assert f"Band {band_number}" in text
    assert "$E - E_F$" in text
    assert "k = (" in text
    # Angular-momentum mode names shells, not individual orbitals or atoms.
    assert text.count('%') >= 1
    for line in text.split('\n')[4:]:
        assert line.split(':')[0] in ('s', 'p', 'd')


def test_hover_breakdown_follows_the_projection_mode(loaded):
    """The tooltip must answer the question the plot is asking.

    A species plot should not be explained by individual orbitals, and an
    angular-momentum plot should not be explained by named atoms.
    """
    totals = loaded.bands.get_weights('total')
    kpoint, position = [int(index) for index in np.argwhere(np.isfinite(totals))[0]]
    band_number = loaded.bands.projected_bands[position]

    loaded.mode_combo.setCurrentText(MODE_SPECIES)
    assert loaded._hover_breakdown() == ('species', None)
    species_lines = loaded._contribution_lines(kpoint, band_number)
    # The reference cell holds only silicon, so one line covers the state.
    assert species_lines == ['Si: 100.0%']

    loaded.mode_combo.setCurrentText(MODE_ANGULAR)
    assert loaded._hover_breakdown() == ('angular_momentum', None)
    angular_lines = loaded._contribution_lines(kpoint, band_number)
    assert angular_lines
    assert set(line.split(':')[0] for line in angular_lines) <= {'s', 'p', 'd'}

    loaded.mode_combo.setCurrentText(MODE_ATOM_ORBITAL)
    assert loaded._hover_breakdown() == ('atom_orbital', 3)
    orbital_lines = loaded._contribution_lines(kpoint, band_number)
    assert len(orbital_lines) == 3
    assert orbital_lines[0].startswith('Si')
    # Zetas are never named separately.
    assert all('\u03b6' not in line for line in orbital_lines)


def test_hover_in_rgb_mode_reports_the_three_channels(loaded):
    loaded.mode_combo.setCurrentText(MODE_RGB)

    totals = loaded.bands.get_weights('total')
    kpoint, position = [int(index) for index in np.argwhere(np.isfinite(totals))[0]]
    band_number = loaded.bands.projected_bands[position]

    lines = loaded._contribution_lines(kpoint, band_number)

    assert len(lines) == 3
    assert [line.split(':')[0] for line in lines] == [
        loaded.selectors[channel].currentText() for channel in ('R', 'G', 'B')]


def test_hover_outside_the_axes_clears_the_annotation(loaded):
    class Event:
        pass

    event = Event()
    event.inaxes = None
    event.xdata = None
    event.ydata = None

    loaded.on_hover(event)
    assert loaded._hover_annotation is None


def test_export_writes_a_vector_file(loaded, tmp_path, monkeypatch):
    from conquest_gui import bands_gui

    target = tmp_path / "bands.pdf"
    monkeypatch.setattr(bands_gui.QFileDialog, 'getSaveFileName',
                        staticmethod(lambda *args, **kwargs: (str(target), '')))
    monkeypatch.setattr(bands_gui.QMessageBox, 'information',
                        staticmethod(lambda *args, **kwargs: None))

    loaded.export_plot()

    assert target.exists()
    assert target.stat().st_size > 0


def test_directory_without_bands_reports_an_error(window, tmp_path, monkeypatch):
    from conquest_gui import bands_gui

    messages = []
    monkeypatch.setattr(bands_gui.QMessageBox, 'critical',
                        staticmethod(lambda parent, title, text: messages.append(text)))

    window.load_directory_path(str(tmp_path))

    assert messages and 'eigenvalues.dat' in messages[0]
    assert window.bands is None


def test_dos_panel_defaults_to_the_computed_projection(loaded):
    from conquest_gui.bands_gui import DOS_PROJECTED

    assert loaded.dos_source_combo.currentData() == DOS_PROJECTED
    assert loaded.dos_bands is loaded.bands
    # The reference calculation is a band path, so the panel says so.
    assert 'k-path only' in loaded._dos_axis_label()
    assert 'does not sample' in loaded.sys_info_label.text()


def test_dos_grouping_follows_the_projection_mode(loaded):
    loaded.mode_combo.setCurrentText(MODE_SPECIES)
    assert loaded._dos_grouping() == 'species'

    loaded.mode_combo.setCurrentText(MODE_ANGULAR)
    assert loaded._dos_grouping() == 'angular_momentum'

    loaded.mode_combo.setCurrentText(MODE_ATOM_ORBITAL)
    assert loaded._dos_grouping() == 'atom'

    loaded.mode_combo.setCurrentText(MODE_NONE)
    assert loaded._dos_grouping() is None


def test_dos_panel_reuses_the_band_colours(loaded):
    """The two halves of the figure must agree on what colour a species is."""
    loaded.mode_combo.setCurrentText(MODE_ANGULAR)
    loaded.canvas.draw()

    assert set(loaded._band_colours) >= {'s', 'p', 'd'}

    dos_colours = {}
    for line in loaded.canvas.dos_axes.get_lines():
        label = line.get_label()
        if label in loaded._band_colours:
            dos_colours[label] = line.get_color()

    assert dos_colours
    for label, colour in dos_colours.items():
        assert colour == loaded._band_colours[label]


def test_dos_source_can_be_switched_to_the_files(loaded):
    from conquest_gui.bands_gui import DOS_FILES

    loaded.dos_source_combo.setCurrentIndex(
        loaded.dos_source_combo.findData(DOS_FILES))
    loaded.canvas.draw()

    assert 'k-path only' not in loaded._dos_axis_label()


def test_dos_directory_rejects_a_different_system(loaded, tmp_path, monkeypatch):
    from conquest_gui import bands_gui

    warnings = []
    monkeypatch.setattr(bands_gui.QFileDialog, 'getExistingDirectory',
                        staticmethod(lambda *args, **kwargs: str(tmp_path)))
    monkeypatch.setattr(bands_gui.QMessageBox, 'critical',
                        staticmethod(lambda parent, title, text: warnings.append(text)))

    before = loaded.dos_bands
    loaded.choose_dos_directory()

    # An empty directory has no eigenvalues.dat, so the DOS is left alone.
    assert warnings
    assert loaded.dos_bands is before


def _dense_copy(tmp_path, name):
    """A copy of the reference run that carries its own DOS.dat."""
    import shutil

    target = tmp_path / name
    shutil.copytree(SI_CUBIC, target)
    (target / 'DOS.dat').write_text(
        "# Original Fermi-level:     -5.0 eV\n"
        "-1.0 0.0\n0.0 1.0\n1.0 0.0\n")
    return target


def test_file_dos_follows_the_companion_pdos_run(window, tmp_path):
    import shutil
    from conquest_gui.bands_gui import DOS_FILES

    band_dir = tmp_path / 'bands'
    shutil.copytree(SI_CUBIC, band_dir)
    dense = _dense_copy(band_dir, 'pdos')

    window.load_directory_path(str(band_dir))

    assert window.dos_directory == str(dense)
    # Both DOS sources describe the dense run, not the band path.
    assert window.pdos['total_dos_source'] == 'DOS.dat'
    window.dos_source_combo.setCurrentIndex(
        window.dos_source_combo.findData(DOS_FILES))
    assert 'pdos/DOS.dat' in window._dos_axis_label()


def test_chosen_dos_directory_feeds_the_file_dos_and_survives_reload(
        loaded, tmp_path, monkeypatch):
    from conquest_gui import bands_gui
    from conquest_gui.bands_gui import DOS_FILES

    dense = _dense_copy(tmp_path, 'dense')
    monkeypatch.setattr(bands_gui.QFileDialog, 'getExistingDirectory',
                        staticmethod(lambda *args, **kwargs: str(dense)))

    assert loaded.pdos['total_dos_source'] != 'DOS.dat'
    loaded.choose_dos_directory()

    assert loaded.dos_directory == str(dense)
    assert loaded.pdos['total_dos_source'] == 'DOS.dat'
    loaded.dos_source_combo.setCurrentIndex(
        loaded.dos_source_combo.findData(DOS_FILES))
    assert 'dense/DOS.dat' in loaded._dos_axis_label()

    loaded.reload_directory()
    assert loaded.dos_directory == str(dense)
    assert loaded.pdos['total_dos_source'] == 'DOS.dat'

    # Loading a calculation afresh forgets the previous choice.
    loaded.load_directory_path(SI_CUBIC)
    assert loaded.dos_directory == SI_CUBIC


# ----------------------------------------------------------------------
# The DOS panel resolves its broadening inside the window on display
# ----------------------------------------------------------------------
def _write_flat_band_mesh(directory, n_kpoints=8, n_bands=40):
    """A Monkhorst-Pack run of flat bands 5.4 eV apart, from 2.7 eV below the
    Fermi level to 210 eV above it: an eigenvalue range far wider than any
    window, with delta-function peaks that a coarse grid steps over."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'Conquest_input').write_text(
        'IO.Coordinates coords.dat\n'
        'Diag.MPMesh T\nDiag.MPMeshX 2\nDiag.MPMeshY 2\nDiag.MPMeshZ 2\n'
        '%block ChemicalSpeciesLabel\n 1 28.086 Si\n%endblock\n')
    (directory / 'coords.dat').write_text(
        '10.0 0.0 0.0\n0.0 10.0 0.0\n0.0 0.0 10.0\n1\n0.0 0.0 0.0 1 T T T\n')

    rng = np.random.RandomState(3)
    lines = ['#  %7d eigenvalues %6d kpoints' % (n_bands, n_kpoints),
             '# Ef:      -0.2000000000',
             '# Format: nk kx ky kz weight, followed by eigenvalues']
    for kpoint in range(n_kpoints):
        kx, ky, kz = rng.rand(3) * 0.6
        lines.append('%6d%12.5f%12.5f%12.5f%17.10f'
                     % (kpoint + 1, kx, ky, kz, 1.0 / n_kpoints))
        for band in range(n_bands):
            lines.append('%6d%18.10f' % (band + 1, -0.3 + 0.2 * band))
    (directory / 'eigenvalues.dat').write_text('\n'.join(lines) + '\n')
    return str(directory)


def _total_dos(view):
    """The total DOS curve of the panel, as ``(energy, dos)`` arrays."""
    dos, energy = view.canvas.dos_axes.get_lines()[0].get_data()
    return np.asarray(energy), np.asarray(dos)


def _states_between(view, low, high):
    energy, dos = _total_dos(view)
    inside = (energy >= low) & (energy <= high)
    return trapezoid(dos[inside], energy[inside])


def test_loading_gives_the_computed_dos_a_broadening(loaded):
    from conquest_tools.ldos import DEFAULT_ENERGY_SIGMA

    assert loaded.broadening_spin.value() == DEFAULT_ENERGY_SIGMA

    # A value the user set, zero included, survives a reload.
    loaded.broadening_spin.setValue(0.0)
    loaded.reload_directory()
    assert loaded.broadening_spin.value() == 0.0


def test_loading_leaves_a_broadened_dos_file_alone(window, tmp_path):
    from conquest_gui.bands_gui import DOS_FILES

    window.dos_source_combo.setCurrentIndex(
        window.dos_source_combo.findData(DOS_FILES))
    window.load_directory_path(str(_dense_copy(tmp_path, 'dense')))

    assert window.pdos['total_dos_source'] == 'DOS.dat'
    assert window.broadening_spin.value() == 0.0


def test_default_dos_panel_counts_the_bands_of_an_isolated_group(window, tmp_path):
    window.load_directory_path(_write_flat_band_mesh(tmp_path / 'mesh'))
    sigma = window.broadening_spin.value()

    energy, _ = _total_dos(window)
    # The window on display with a margin, not the 212 eV of eigenvalues.
    assert energy[0] == pytest.approx(window.emin_spin.value() - 6 * sigma)
    assert energy[-1] == pytest.approx(window.emax_spin.value() + 6 * sigma)
    assert np.max(np.diff(energy)) <= sigma / 4 + 1e-12

    # One band at -2.72 eV, one at +2.72 eV and one at +8.16 eV, each two
    # states: the run is not spin-polarised.
    assert _states_between(window, -5.0, 0.0) == pytest.approx(2.0, rel=1e-6)
    assert _states_between(window, 0.0, 5.0) == pytest.approx(2.0, rel=1e-6)
    assert _states_between(window, -10.0, 10.0) == pytest.approx(6.0, rel=1e-6)


@pytest.mark.parametrize('sigma', [0.0, 0.01, 0.05])
def test_narrow_broadening_still_counts_the_bands(window, tmp_path, sigma):
    window.load_directory_path(_write_flat_band_mesh(tmp_path / 'mesh'))
    window.broadening_spin.setValue(sigma)

    energy, _ = _total_dos(window)
    assert np.max(np.diff(energy)) <= max(sigma, 0.01) / 4 + 1e-12
    assert _states_between(window, -5.0, 0.0) == pytest.approx(2.0, rel=1e-6)


def test_dos_grid_follows_the_window_and_the_energy_reference(window, tmp_path):
    window.load_directory_path(_write_flat_band_mesh(tmp_path / 'mesh'))
    window.emin_spin.setValue(-4.0)
    window.emax_spin.setValue(27.0)
    sigma = window.broadening_spin.value()

    energy, _ = _total_dos(window)
    assert (energy[0], energy[-1]) == pytest.approx((-4.0 - 6 * sigma, 27.0 + 6 * sigma))
    # Six bands, 5.44 eV apart, from -2.72 eV to +24.49 eV, both spins.
    assert _states_between(window, -4.0, 27.0) == pytest.approx(12.0, rel=1e-6)

    # Unaligned, the same window sits around the Fermi level itself.
    window.fermi_checkbox.setChecked(False)
    fermi = window._fermi_level(0)
    energy, _ = _total_dos(window)
    assert energy[0] == pytest.approx(fermi - 4.0 - 6 * sigma)
    assert _states_between(window, fermi - 4.0, fermi) == pytest.approx(2.0, rel=1e-6)


def test_file_dos_is_binned_finely_enough_to_broaden(window, tmp_path):
    from conquest_gui.bands_gui import DOS_FILES

    window.load_directory_path(_write_flat_band_mesh(tmp_path / 'mesh'))
    window.dos_source_combo.setCurrentIndex(
        window.dos_source_combo.findData(DOS_FILES))

    assert window.pdos['total_dos_source'] == 'eigenvalues.dat'
    energy, dos = _total_dos(window)
    assert np.max(np.diff(energy)) <= window.broadening_spin.value() / 4
    assert _states_between(window, -5.0, 0.0) == pytest.approx(2.0, rel=1e-6)
    # A Gaussian of the width asked for, not a bin of the histogram.
    assert np.max(dos) == pytest.approx(2.0 / (0.1 * np.sqrt(2 * np.pi)), rel=0.02)


def test_dos_panel_is_scaled_to_the_window_on_display(loaded):
    energy = np.array([-20.0, -5.0, 0.0, 5.0, 20.0])
    values = np.array([9.0, 1.0, 2.0, 1.5, 9.0])

    loaded.emin_spin.setValue(-6.0)
    loaded.emax_spin.setValue(6.0)

    # The peaks at -20 and +20 eV are not on display.
    assert loaded._visible_maximum(energy, values, 0) == 2.0
    assert loaded._visible_maximum(energy + 100.0, values, 0) == 0.0


def test_an_unusable_companion_run_is_reported(window, tmp_path):
    import shutil

    band_dir = tmp_path / 'bands'
    shutil.copytree(SI_CUBIC, band_dir)
    (band_dir / 'pdos').mkdir()
    (band_dir / 'pdos' / 'eigenvalues.dat').write_text('not an eigenvalue file\n')

    window.load_directory_path(str(band_dir))

    assert window.dos_directory == str(band_dir)
    assert 'DOS of pdos not used' in window.status_label.text()
