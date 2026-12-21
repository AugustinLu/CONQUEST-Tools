# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Derived from ase/test/calculator/conquest/test_conquest_io.py of a CONQUEST-enabled copy of
# ASE 3.29, and modified since. ASE is distributed under the LGPL; see
# LICENSES/LGPL-2.1-or-later.txt. The rest of CONQUEST-tools is MIT.
"""Regressions against CONQUEST's actual output and FDF conventions."""

import re
from io import StringIO
from pathlib import Path
from shutil import copy2

import numpy as np
import pytest

from ase import Atoms
from ase.build import bulk
from ase.constraints import FixAtoms, FixCartesian, FixScaled
from ase.io import read, write
from ase.units import Bohr, GPa, Hartree

from conquest_tools.io import (
    conquest_err,
    normalize_parameters,
    parse_ion,
    read_bands,
    read_conquest,
    read_conquest_input,
    read_conquest_out,
    read_conquest_results,
    write_conquest,
    write_conquest_input,
    write_kpoints,
)

DATA = Path(__file__).parent / 'ase_calculator_data'


def record(energy=-1, stress=1):
    return f"""Free Energy as E-TS = {energy - 0.01} Ha
DFT total energy = {energy} Ha
Atom X Y Z
1 Si 0.01 0 0
2 Si -0.01 0 0
end of force report
Total stress: {stress} 2 3 GPa
4 5 6
7 8 9
"""


def test_real_output():
    result = read_conquest_results(DATA / 'si-main.out', natoms=8)
    ase_result = read_conquest_results(DATA / 'si-ase.out', natoms=8)
    assert result['energy'] == pytest.approx(-33.791719251978499 * Hartree)
    assert result['free_energy'] == pytest.approx(-33.801298024478093 * Hartree)
    assert result['free_energy'] != result['energy']
    assert np.allclose(result['forces'], ase_result['forces'])
    assert result['stress'].shape == (6,)
    assert -np.mean(result['stress'][:3]) / GPa == pytest.approx(1.43958271)
    with (DATA / 'si-ase.out').open() as fd:
        eig, occ = read_bands(1, fd)
    assert eig.shape == occ.shape == (1, 4, 104)
    assert eig[0, 0, 0] == -0.6017995


def test_last_consistent_record():
    result = read_conquest_results(
        StringIO(record(-1, 1) + record(-2, 10)), natoms=2
    )
    assert result['energy'] == -2 * Hartree
    assert result['free_energy'] == -2.01 * Hartree
    assert np.allclose(result['stress'] / GPa, [10, 5, 9, 7, 5, 3])
    # Without a title over the table, the units are CONQUEST's defaults.
    assert result['forces'][0, 0] == pytest.approx(0.01 * Hartree / Bohr)


def test_forces_of_an_earlier_geometry_are_not_the_last_ones():
    last = 'Free Energy as E-TS = -2.01 Ha\nDFT total energy = -2 Ha\n'
    text = record(-1, 1) + last
    result = read_conquest_results(StringIO(text), require_forces=False)
    assert result['energy'] == -2 * Hartree
    assert 'forces' not in result
    assert 'stress' not in result
    with pytest.raises(conquest_err, match='forces'):
        read_conquest_results(StringIO(text))


@pytest.mark.parametrize(
    'bad',
    [
        record().replace('2 Si -0.01 0 0\n', ''),
        record().replace('2 Si -0.01', '3 Si -0.01'),
        record().replace('2 Si -0.01', '2 Si nan'),
        record().replace('end of force report', ''),
        record().replace(
            'DFT total energy = -1', 'DFT total energy = -\ufffd1'
        ),
        record().replace('4 5 6', '4 \ufffd 6'),
        record().replace('7 8 9', '7 8'),
    ],
)
def test_malformed_latest_record_rejected(bad):
    with pytest.raises((conquest_err, ValueError)):
        read_conquest_results(StringIO(record(-3) + bad), natoms=2)


def test_force_count_is_never_padded():
    with pytest.raises(conquest_err, match='Incomplete'):
        read_conquest_results(StringIO(record()), natoms=8)


def test_numeric_formats_and_magnetization():
    output = record().replace(
        'DFT total energy = -1', 'DFT total energy = -1.0D+00'
    )
    output += '\n| Spin pol. as (up - down) = 2.1\nFermi level= -2.5e-1 Ha\n'
    result = read_conquest_results(StringIO(output), natoms=2)
    assert result['magmom'] == 2.1
    assert result['fermi_level'] == -0.25 * Hartree


def test_missing_free_energy_is_not_fabricated():
    result = read_conquest_results(
        StringIO(record().split('\n', 1)[1]), natoms=2
    )
    assert 'free_energy' not in result


def test_explicit_zero_entropy_final_record():
    previous = (
        record(-3)
        .replace('Free Energy as E-TS = -3.01 Ha\n', '')
        .replace(
            'DFT total energy = -3 Ha\n',
            'DFT total energy = -3 Ha\nFree Energy as E-TS = -3.01 Ha\n',
        )
    )
    final = record(-2).split('\n', 1)[1]
    result = read_conquest_results(StringIO(previous + final), natoms=2)
    assert 'free_energy' not in result
    explicit = '(TS=0 as O(N) or entropic contribution is negligible)\n'
    result = read_conquest_results(
        StringIO(previous + explicit + final), natoms=2
    )
    assert result['free_energy'] == result['energy'] == -2 * Hartree


def test_real_verbose_zero_entropy_output():
    result = read_conquest_results(
        DATA / 'si-o-zero-entropy-main.out', natoms=11
    )
    assert result['energy'] == pytest.approx(-132.686180778457356 * Hartree)
    assert result['free_energy'] == result['energy']


def test_non_ascii_diagnostics(tmp_path):
    path = tmp_path / 'output'
    path.write_bytes(b'warning: \xff\n' + record().encode())
    assert read_conquest_results(path, natoms=2)['energy'] == -Hartree


@pytest.mark.parametrize('fractional', [True, False])
@pytest.mark.parametrize('units', ['Bohr', 'Angstrom'])
def test_structure_roundtrip(fractional, units):
    atoms = bulk('Si', cubic=True)
    cls = FixScaled if fractional else FixCartesian
    atoms.set_constraint(
        [FixAtoms(indices=[0]), cls(1, mask=[True, False, True])]
    )
    buf = StringIO()
    write_conquest(buf, atoms, fractional=fractional, units=units)
    restored = read_conquest(
        StringIO(buf.getvalue()), fractional, ['Si'], units
    )
    assert np.allclose(restored.cell, atoms.cell)
    assert np.allclose(restored.positions, atoms.positions)
    assert np.array_equal(restored.constraints[0].index, [1])
    assert np.array_equal(restored.constraints[0].mask, [True, False, True])
    assert np.array_equal(restored.constraints[1].index, [0])


def test_general_cell_rows():
    atoms = Atoms(
        'Si2',
        cell=[[4, 0.3, 0.2], [0.1, 5, 0.4], [0.2, 0.1, 6]],
        scaled_positions=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        pbc=True,
    )
    buf = StringIO()
    write_conquest(buf, atoms)
    raw = np.array(
        [
            [float(x) for x in line.split()]
            for line in buf.getvalue().splitlines()[:3]
        ]
    )
    assert np.allclose(raw * Bohr, atoms.cell)
    restored = read_conquest(StringIO(buf.getvalue()), atomic_order=['Si'])
    assert np.allclose(restored.positions, atoms.positions)


def test_truncated_coordinates():
    with pytest.raises(conquest_err):
        read_conquest(StringIO('4 0 0\n0 4 0\n0 0 4\n2\n0 0 0 1 T T T\n'))


@pytest.mark.parametrize(
    'xc,expected',
    [
        ('PBESOL', -116133),
        ('BLYP', -106131),
        ('RPBE', 103),
        ('revPBE', 102),
        ('PBE', 101),
        (-116133, -116133),
    ],
)
def test_xc_and_unique_flags(xc, expected):
    params = normalize_parameters(
        {
            'xc': xc,
            'grid_cutoff': 100,
            'Grid.GridCutoff': 150,
            'General.DifferentFunctional': False,
        }
    )
    assert params['generalfunctionaltype'] == expected
    assert params['gridgridcutoff'] == 150
    assert params['generaldifferentfunctional'] is False
    buf = StringIO()
    write_conquest_input(buf, bulk('Si', cubic=True), parameters=params)
    lines = [
        line
        for line in buf.getvalue().splitlines()
        if line.startswith('Grid.GridCutoff')
    ]
    assert len(lines) == 1 and lines[0].split()[-1] == '150'


def test_no_automatic_functional_mismatch():
    params = normalize_parameters({'xc': 'PBESOL'})
    assert 'generaldifferentfunctional' not in params
    with pytest.raises(ValueError, match='Unknown'):
        normalize_parameters({'xc': 'PBESOL_HAMANN'})
    with pytest.raises(ValueError, match='Conflicting'):
        normalize_parameters({'IO.Iprint': 1, 'io_iprint': 2})


@pytest.mark.parametrize('kpts', [(2, 3, 4), [2, 3, 4], np.array([2, 3, 4])])
def test_mesh_types(kpts):
    text = write_kpoints(bulk('Si', cubic=True), kpts)
    assert 'Diag.MPMeshZ' in text
    assert text.splitlines()[-1].split()[-1] == '4'


@pytest.mark.parametrize(
    'kpts', [[0, 2, 2], [1.5, 2, 2], [], [[0, 0]], [[0, 0, float('nan')]]]
)
def test_invalid_kpoints(kpts):
    with pytest.raises(ValueError):
        write_kpoints(bulk('Si', cubic=True), kpts)


@pytest.mark.parametrize(
    'flag', [{'Diag.MPMeshX': 4}, {'Diag.dk': 0.1}, {'Diag.KspaceLines': True}]
)
def test_kpoint_shortcut_cannot_duplicate_native_flags(flag):
    # CONQUEST lets Diag.dk replace the mesh that kpts writes.
    with pytest.raises(ValueError, match='kpts or explicit'):
        write_conquest_input(
            StringIO(),
            bulk('Si', cubic=True),
            parameters={'kpts': (2, 2, 2), **flag},
        )


@pytest.mark.parametrize('from_files', [False, True])
def test_species_rows_name_the_ion_file_when_conquest_reads_it(from_files):
    # With General.PAOFromFiles CONQUEST reads a fourth field, the ion file.
    buf = StringIO()
    write_conquest_input(
        buf, bulk('Si', cubic=True),
        parameters={'grid_cutoff': 50, 'General.PAOFromFiles': from_files},
    )
    text = buf.getvalue()
    row = text.split('%block ChemicalSpeciesLabel\n')[1].splitlines()[0]
    assert row.split()[3:] == (['Si.ion'] if from_files else [])


def test_bandpath_uses_actual_cell():
    atoms = bulk('Si')
    path = atoms.cell.bandpath('GX', npoints=5)
    assert 'Diag.NumKpts' in write_kpoints(atoms, path)
    assert 'Diag.NumKpts' in write_kpoints(atoms, {'path': 'GX', 'npoints': 5})


def test_invalid_ion(tmp_path):
    path = tmp_path / 'Si.ion'
    path.write_text('Hamann\n')
    with pytest.raises(conquest_err, match='Invalid Si ion'):
        parse_ion('Si', path)


def test_format_dispatch_and_geometry(tmp_path):
    atoms = bulk('Si', cubic=True)
    coordinate = tmp_path / 'coords.in'
    write(coordinate, atoms, format='conquest')
    restored = read(coordinate, format='conquest', atomic_order=['Si'])
    assert np.allclose(restored.positions, atoms.positions)
    with (tmp_path / 'Conquest_input').open('w') as fd:
        write_conquest_input(
            fd, atoms, parameters={'IO.Coordinates': 'coords.in'}
        )
    restored = read(tmp_path / 'Conquest_input', format='conquest-input')
    assert np.array_equal(restored.numbers, atoms.numbers)


def test_spin_populations_and_complete_spin_bands():
    output = record() + '\n| Number of electrons (u/d)= 5.25 3.00\n'
    assert read_conquest_results(StringIO(output))['magmom'] == 2.25
    bands = """1 symmetry inequivalent Kpoints in fractional coordinates:
1 0 0 0 1

Eigenvalues and occupancies for k-point 1 : 0 0 0
For spin = 1
-0.5 1.0 -0.1 0.0
Sum of eigenvalues for spin = 1: -0.5 Ha
For spin = 2
-0.4 1.0 -0.05 0.0
Sum of eigenvalues for spin = 2: -0.4 Ha
"""
    values, occupations = read_bands(2, StringIO(bands))
    assert values.shape == occupations.shape == (2, 1, 2)
    assert values[1, 0, 1] == -0.05
    with pytest.raises(conquest_err, match='Incomplete spin'):
        read_bands(
            2,
            StringIO(
                bands.replace('Sum of eigenvalues for spin = 2:', 'truncated:')
            ),
        )


def test_requested_stress_cannot_become_diagonal():
    diagonal = record().split('4 5 6')[0]
    with pytest.raises(conquest_err, match='full stress'):
        read_conquest_results(StringIO(diagonal), require_full_stress=True)


def test_fractional_coordinates_never_sit_below_a_cell_face():
    # Regression: phonopy supercells produced 0.9999999999999999 and 1e-38,
    # which aborted the engine's partitioner in a real 54-atom calculation.
    atoms = Atoms(
        'Si3',
        cell=[4, 5, 6],
        pbc=True,
        scaled_positions=[
            [-1e-17, 1.7e-38, 0.5],
            [1 - 1e-16, 0.25, 1e-13],
            [0.3, 0.9999, 1e-9],
        ],
    )
    buf = StringIO()
    write_conquest(buf, atoms)
    rows = [line.split()[:3] for line in buf.getvalue().splitlines()[4:]]
    assert rows[0] == ['0', '0', '0.5']
    assert rows[1][0] == '0' and rows[1][2] == '0'
    assert float(rows[2][1]) == pytest.approx(0.9999, abs=1e-14)
    assert float(rows[2][2]) == pytest.approx(1e-9, rel=1e-6)
    restored = read_conquest(StringIO(buf.getvalue()), atomic_order=['Si'])
    # The same periodic sites, to well below any physical resolution.
    delta = restored.get_scaled_positions() - atoms.get_scaled_positions()
    assert np.abs(delta - np.round(delta)).max() < 1e-11


def test_relaxation_coordinate_table_is_not_a_force_table():
    # Real SQNM relaxation: an "Atom X Y Z Species" coordinate table follows
    # the forces of every step and must not be parsed as forces.
    main = read_conquest_results(
        DATA / 'h2o-relax-main.out', natoms=3, require_forces=False
    )
    ase_out = read_conquest_results(DATA / 'h2o-relax-ase.out', natoms=3)
    assert main['energy'] == pytest.approx(ase_out['energy'], abs=1e-9)
    assert np.allclose(main['forces'], ase_out['forces'], atol=1e-8)
    assert main['energy'] == pytest.approx(-17.642364104065145 * Hartree)


def test_forces_follow_input_atom_order_for_interleaved_species():
    # CONQUEST prints one row per global atom index, in the order of the
    # coordinate file, which the writer keeps equal to the ASE order.
    results = read_conquest_results(DATA / 'ch3oh-ase.out', natoms=6)
    forces = results['forces'] / (Hartree / Bohr)
    assert forces[1] == pytest.approx(  # the carbon atom, second in H C H O H H
        [-0.0981070507, -0.0353212699, -0.0258276941]
    )
    assert forces[3] == pytest.approx(  # oxygen
        [0.0757460623, -0.0035107587, 0.0133220714]
    )
    assert forces[5] == pytest.approx(
        [0.0207226003, 0.0047566975, 0.0255921699]
    )


@pytest.mark.parametrize('damage', ['shuffled', 'duplicated', 'missing'])
def test_force_rows_must_be_one_per_atom_in_index_order(damage):
    # Never pair a force with an atom by position when the indices disagree.
    lines = (DATA / 'ch3oh-ase.out').read_text().splitlines(keepends=True)
    rows = [i for i, line in enumerate(lines) if re.match(
        r'\s*force:\s+\d+\s', line)]
    assert len(rows) == 6
    if damage == 'shuffled':
        lines[rows[0]], lines[rows[2]] = lines[rows[2]], lines[rows[0]]
    elif damage == 'duplicated':
        lines[rows[4]] = lines[rows[3]]
    else:
        del lines[rows[5]]
    with pytest.raises(conquest_err, match='force'):
        read_conquest_results(StringIO(''.join(lines)), natoms=6)


def test_coordinates_keep_atom_order_and_are_wrapped_into_the_cell():
    # CONQUEST wraps coordinates itself, so wrapping here changes nothing it
    # computes; the Atoms object given by the user is never modified.
    atoms = Atoms(
        'HOH',
        cell=[5.0, 6.0, 7.0],
        pbc=True,
        scaled_positions=[[-0.1, 0.2, 0.3], [0.5, 1.1, 0.3], [0.4, 0.2, 2.25]],
    )
    before = atoms.positions.copy()
    stream = StringIO()
    write_conquest(stream, atoms)
    rows = [line.split() for line in stream.getvalue().splitlines()[4:]]
    assert [row[3] for row in rows] == ['1', '2', '1']  # H O H, not sorted
    written = np.array([[float(x) for x in row[:3]] for row in rows])
    assert written == pytest.approx(
        np.array([[0.9, 0.2, 0.3], [0.5, 0.1, 0.3], [0.4, 0.2, 0.25]])
    )
    assert (atoms.positions == before).all()


@pytest.mark.parametrize('flag, fractional', [('yes', True), ('n', False), ('.false.', False)])
def test_input_is_read_as_conquest_reads_it(tmp_path, flag, fractional):
    """Comments with '!', every logical spelling, species by their index."""
    position = 0.5 if fractional else 5.0
    (tmp_path / 'Conquest_input').write_text(
        'IO.Coordinates atoms.dat ! the structure\n'
        f'io.fractionalatomiccoords {flag} ; a comment\n'
        '%block ChemicalSpeciesLabel ! index, mass, label\n'
        '2 15.999 O_1\n# 3 1.0 H\n1 28.086 SiCQ\n%endblock\n')
    (tmp_path / 'atoms.dat').write_text(
        f'10 0 0\n0 10 0\n0 0 10\n2\n0 0 0 1 T T T\n{position} 0 0 2 T T T\n')

    atoms = read_conquest_input(tmp_path / 'Conquest_input')

    assert atoms.get_chemical_symbols() == ['Si', 'O']
    assert atoms.positions[1, 0] == pytest.approx(5.0 * Bohr)


def test_output_without_forces_or_input_can_be_read(tmp_path):
    path = tmp_path / 'Conquest_out'
    path.write_text('DFT total energy = -1.0 Ha\n')
    atoms = read_conquest_out(path, require_forces=False)
    assert atoms.get_potential_energy() == pytest.approx(-Hartree)
    assert atoms.info['conquest_geometry_unknown']


def in_units(text, energy, length):
    """The output CONQUEST would print with other units of energy and length.

    The labels are those of units.module.f90 ("Ha", "Ry", "eV"; "a0", "A ").
    """
    factor = {'Ha': 1.0, 'Ry': 2.0, 'eV': Hartree}[energy]
    per_length = {'a0': 1.0, 'A ': 1 / Bohr}[length]
    lines = []
    for line in text.splitlines():
        if match := re.match(r'(.*(?:=|is)\s+)(-?\d+\.\d+) Ha(.*)', line):
            line = f'{match[1]}{float(match[2]) * factor:.15f} {energy}{match[3]}'
        elif 'Forces on atoms' in line:
            line = line.replace('(Ha/a0)', f'({energy}/{length})')
        elif match := re.match(r'(\s*force:\s+\d+)((?:\s+-?\d+\.\d+){3})\s*$', line):
            values = [float(x) * factor * per_length for x in match[2].split()]
            line = match[1] + ''.join(f'{x:18.12f}' for x in values)
        lines.append(line)
    return '\n'.join(lines) + '\n'


@pytest.mark.parametrize('name', ['si-main.out', 'si-ase.out'])
@pytest.mark.parametrize(
    'energy,length', [('Ha', 'A '), ('Ry', 'a0'), ('eV', 'A '), ('eV', 'a0')]
)
def test_results_do_not_depend_on_the_units_of_the_output(name, energy, length):
    text = (DATA / name).read_text()
    converted = in_units(text, energy, length)
    assert f'({energy}/{length})' in converted
    expected = read_conquest_results(StringIO(text), natoms=8)
    result = read_conquest_results(StringIO(converted), natoms=8)
    assert result['energy'] == pytest.approx(expected['energy'], abs=1e-8)
    assert np.allclose(result['forces'], expected['forces'], atol=1e-8)
    if 'fermi_level' in expected:
        assert result['fermi_level'] == pytest.approx(expected['fermi_level'])


def test_a_diagonal_stress_is_not_a_tensor_without_shear():
    diagonal = record().split('4 5 6')[0]
    result = read_conquest_results(StringIO(diagonal))
    assert 'stress' not in result
    assert np.allclose(result['stress_diagonal'] / GPa, [1, 2, 3])


def test_verbose_force_contributions_are_read():
    """IO.Iprint_MD 3 and above (formats 101 to 109 of force_module.f90)."""
    atom = """    force: Force on atom         {0}
    force: Force H-F    :    1.0000000000   1.0000000000   1.0000000000
    force: Force KE     :    1.0000000000   1.0000000000   1.0000000000
    force: Force Total  :    0.{0}000000000   0.0000000000  -0.{0}000000000

"""
    text = (
        'DFT total energy = -1.0 Ha\n'
        '    force: Forces on atoms (Ha/a0)\n'
        '    force:  Atom   X              Y              Z\n'
        + atom.format(1) + atom.format(2)
        + '    force: Maximum force :        0.20000000(Ha/a0) on atom 2\n'
    )
    forces = read_conquest_results(StringIO(text), natoms=2)['forces']
    expected = np.array([[0.1, 0, -0.1], [0.2, 0, -0.2]]) * Hartree / Bohr
    assert np.allclose(forces, expected)


def relaxation(tmp_path, final=True):
    (tmp_path / 'Conquest_input').write_text(
        'IO.Coordinates start.in\nAtomMove.TypeOfRun sqnm\n'
        'General.DistanceUnits Ang\n'
        '%block ChemicalSpeciesLabel\n1 1.008 H\n2 15.999 O\n%endblock\n'
    )
    (tmp_path / 'start.in').write_text(
        '9 0 0\n0 9 0\n0 0 9\n3\n'
        '0.1 0.1 0.1 2 T T T\n0.2 0.1 0.1 1 T T T\n0.1 0.2 0.1 1 T T T\n'
    )
    copy2(DATA / 'h2o-relax-ase.out', tmp_path / 'Conquest_out_ase')
    if final:
        copy2(DATA / 'h2o-relax-coord_next.dat', tmp_path / 'coord_next.dat')
    return read(tmp_path / 'Conquest_out_ase', format='conquest-out')


def test_results_of_a_relaxation_come_with_its_final_structure(tmp_path):
    atoms = relaxation(tmp_path)
    cell = float((tmp_path / 'coord_next.dat').read_text().split()[0])
    # CONQUEST writes coord_next.dat in Bohr, also with DistanceUnits Ang.
    assert atoms.cell[0, 0] == pytest.approx(cell * Bohr)
    assert atoms.get_potential_energy() == pytest.approx(
        -17.642364104065145 * Hartree
    )


def test_a_relaxation_without_final_structure_has_unknown_geometry(tmp_path):
    atoms = relaxation(tmp_path, final=False)
    assert atoms.info['conquest_geometry_unknown']
    assert sorted(atoms.symbols) == ['H', 'H', 'O']


def test_output_of_a_run_that_prints_no_forces():
    """Static, IO.Iprint 1: the structure comes from the input beside it."""
    atoms = read(
        Path(__file__).parents[1] / 'examples/data/si001_slab/Conquest_out',
        format='conquest-out',
    )
    assert len(atoms) == 12
    assert atoms.get_potential_energy() < 0
    assert 'forces' not in atoms.calc.results


def test_the_final_structure_is_enough(tmp_path):
    relaxation(tmp_path)
    (tmp_path / 'start.in').unlink()
    atoms = read(tmp_path / 'Conquest_out_ase', format='conquest-out')
    assert 'conquest_geometry_unknown' not in atoms.info
    assert len(atoms) == 3


def test_two_species_of_one_element_are_refused():
    # NiU and NiD both become Ni: every atom was written as species 1.
    with pytest.raises(ValueError, match='Ni more than once'):
        write_conquest(StringIO(), Atoms('Ni2', cell=[3, 3, 3], pbc=True),
                       atomic_order=['Ni', 'Ni'])


def test_fortran_numbers_and_logicals_in_coordinates():
    # 1D1 and .false. are what Fortran writes too; both were refused.
    text = ('1D1 0 0\n0 1.0D+01 0\n0 0 10\n1\n'
            '0.5 0.5 0.5D0 1 .true. .false. T\n')
    atoms = read_conquest(StringIO(text), atomic_order=['Si'])
    assert atoms.cell.lengths() == pytest.approx([10 * Bohr] * 3)
    assert atoms.constraints[0].mask.tolist() == [False, True, False]
