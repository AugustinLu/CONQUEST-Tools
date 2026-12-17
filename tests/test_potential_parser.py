import numpy as np
import pytest

from conquest_tools.io import read_averaged_potential


def test_reads_average_potential_with_dipole_column(tmp_path):
    path = tmp_path / "AveragedPotential.dat"
    path.write_text("# Pt Potential Density V_dipole\n"
                    "1 -0.5D+00 1.0E-03 0.2\n"
                    "2 -0.4 2.0E-03 0.1\n")

    data = read_averaged_potential(str(path))

    assert data.has_dipole_correction
    np.testing.assert_allclose(data.corrected_potential, [-0.5, -0.4])
    np.testing.assert_allclose(data.uncorrected_potential, [-0.7, -0.5])
    assert data.npoints == 2


def test_reads_three_column_average_potential(tmp_path):
    path = tmp_path / "AveragedPotential.dat"
    path.write_text("1 2.0 3.0\n2 4.0 5.0\n")

    data = read_averaged_potential(str(path))

    assert not data.has_dipole_correction
    np.testing.assert_allclose(data.potential, [2.0, 4.0])
    with pytest.raises(FileNotFoundError):
        read_averaged_potential(str(tmp_path / "missing.dat"))


@pytest.mark.parametrize('content', [
    '# header only\n',
    '1 0.1\n',
    '1 0.1 0.2 0.3 0.4\n',
    '1 0.1 0.2\n2 0.1 0.2 0.3\n',
    '1 nan 0.2\n',
    '1 0.1 0.2\n3 0.1 0.2\n',
    '1 invalid 0.2\n',
])
def test_rejects_malformed_potential_data(tmp_path, content):
    path = tmp_path / 'AveragedPotential.dat'
    path.write_text(content)
    with pytest.raises(ValueError):
        read_averaged_potential(path)
