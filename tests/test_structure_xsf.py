import numpy as np

from conquest_tools.io.structure import parse_structure_file, read_trajectory_file


def test_parse_xsf_structure_with_primvec_and_primcoord(tmp_path):
    xsf_file = tmp_path / "trajectory.xsf"
    xsf_file.write_text("""CRYSTAL
PRIMVEC          0
   3.91299030    0.00000000    0.00000000
   0.00000000    7.97997805    0.00000000
   0.00000000    0.00000000    8.03952107
PRIMCOORD        0
     2       1
  H      1.37529953      7.23088865      3.23008771
  O      3.46416120      7.97980999      6.02782558
""")

    data = parse_structure_file(str(xsf_file))

    assert data['coordinate_units'] == 'angstrom'
    assert not data['coordinates_are_fractional']
    assert data['total_atoms'] == 2
    assert data['species_counts'] == {'H': 1, 'O': 1}
    assert np.allclose(data['lattice_vectors'][0], [3.91299030, 0.0, 0.0])
    assert data['atoms'][1] == {
        'x': 3.46416120,
        'y': 7.97980999,
        'z': 6.02782558,
        'species_index': 'O',
    }


def test_parse_xyz_structure_with_ase(tmp_path):
    xyz_file = tmp_path / "trajectory.xyz"
    xyz_file.write_text("""2
first trajectory frame
H 0.0 0.0 0.0
O 0.0 0.0 1.0
""")

    data = parse_structure_file(str(xyz_file))

    assert data['coordinate_units'] == 'angstrom'
    assert not data['coordinates_are_fractional']
    assert not data['periodic']
    assert data['species_counts'] == {'H': 1, 'O': 1}


def test_read_conquest_append_only_xsf_trajectory(tmp_path):
    xsf_file = tmp_path / "trajectory.xsf"
    xsf_file.write_text("""CRYSTAL
PRIMVEC 0
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
PRIMCOORD 0
1 1
H 0.0 0.0 0.0

CRYSTAL
PRIMVEC 1
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
PRIMCOORD 1
1 1
H 0.5 0.0 0.0
""")

    frames = read_trajectory_file(str(xsf_file))

    assert len(frames) == 2
    assert np.allclose(frames[1].positions[0], [0.5, 0.0, 0.0])


def test_animated_xsf_that_repeats_the_cell_in_every_frame_is_read(tmp_path):
    """ASE expects CRYSTAL once after ANIMSTEPS and refuses this file."""
    frame = ("CRYSTAL\nPRIMVEC {0}\n5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n"
             "PRIMCOORD {0}\n1 1\nH 0.{0} 0.0 0.0\n\n")
    path = tmp_path / 'trajectory.xsf'
    path.write_text('ANIMSTEPS 3\n\n' + ''.join(frame.format(step) for step in (1, 2, 3)))

    frames = read_trajectory_file(str(path))

    assert [atoms.positions[0, 0] for atoms in frames] == [0.1, 0.2, 0.3]


def test_standard_animated_xsf_with_one_cell_is_read(tmp_path):
    path = tmp_path / 'trajectory.xsf'
    path.write_text('ANIMSTEPS 2\nCRYSTAL\nPRIMVEC\n5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n'
                    'PRIMCOORD 1\n1 1\nH 0.1 0.0 0.0\nPRIMCOORD 2\n1 1\nH 0.2 0.0 0.0\n')
    assert len(read_trajectory_file(str(path))) == 2


def test_only_the_last_run_of_an_appended_xsf_is_read(tmp_path):
    """CONQUEST appends each run; its steps start again. Both runs were one."""
    frame = ("CRYSTAL\nPRIMVEC {0}\n5.0 0.0 0.0\n0.0 5.0 0.0\n0.0 0.0 5.0\n"
             "PRIMCOORD {0}\n1 1\nH {1} 0.0 0.0\n\n")
    path = tmp_path / 'trajectory.xsf'
    path.write_text(''.join(frame.format(step, 0.1 * step) for step in (0, 1, 2))
                    + ''.join(frame.format(step, 1.0 + step) for step in (0, 1)))
    frames = read_trajectory_file(str(path))
    assert [atoms.positions[0, 0] for atoms in frames] == [1.0, 2.0]
