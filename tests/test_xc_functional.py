"""XC labels preserve LibXC IDs and respect the calculation input."""
import pytest

from conquest_tools.io import format_functional_type


@pytest.mark.parametrize('code, label', [
    ('-116133', 'PBEsol (LibXC 116/133)'),
    ('-101130', 'PBE (LibXC 101/130)'),
    ('-117130', 'LibXC RPBE + PBE (117/130)'),
    ('-118130', 'LibXC Wu–Cohen + PBE (118/130)'),
    ('-116130', 'LibXC PBEsol + PBE (116/130)'),
    ('-999998', 'LibXC exchange 999 + correlation 998 (999/998)'),
    ('1', '1'),
    ('Perdew1996', 'Perdew1996'),
])
def test_functional_labels(code, label):
    assert format_functional_type(code) == label


def test_gui_uses_explicit_calculation_functional(qtbot, tmp_path, monkeypatch):
    from conquest_gui.gui import ConquestGUI
    from conquest_tools.io.ion import IonData
    from conquest_tools.io.structure import empty_structure

    monkeypatch.setenv('HOME', str(tmp_path))
    ion = IonData()
    ion.xc_functional = 'GGA PBE96'
    monkeypatch.setattr('conquest_gui.gui.combine_data', lambda *args: {
        'input': {'General.FunctionalType': '-116133',
                  'General.DifferentFunctional': 'T'},
        'coords': empty_structure(), 'species_summary': {}, 'ion_files': {'Si.ion': ion},
        'errors': [],
    })
    window = ConquestGUI()
    qtbot.addWidget(window)
    window.load_data()
    assert 'XC Functional: PBEsol (LibXC 116/133)' in window.sys_info_text.toPlainText()
    window.close()
