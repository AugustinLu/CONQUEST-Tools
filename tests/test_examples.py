"""The scripts and the notebook of examples/ run against the current code."""

import json
import os
import re
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(ROOT, 'examples')
SI_PATH = os.path.join(ROOT, 'tests', 'test_si_cubic')
SCRIPTS = sorted(name for name in os.listdir(EXAMPLES)
                 if name[:2].isdigit() and name.endswith('.py'))

# Lines each script must print for the example data: the main numbers, so a
# change in the library that moves them shows up here.
EXPECTED = {
    '01_input_and_structure.py': ["with species ['Si']",
                                  'Cell lengths (Angstrom): [ 3.8403  3.8403 28.9352]'],
    '02_run_output.py': ['Run state: finished',
                         'DFT total energy: -1371.998570 eV',
                         '16 iterations; residual 0.76690E-06'],
    '03_ion_file.py': ['Element Si, mass 28.09, valence charge 4.0',
                       'Basis set type: SZP (small)'],
    '04_band_structure.py': ['k-points: 17, bands: 72, spins: 1',
                             'Fermi level: -4.9292 eV'],
    '05_pdos.py': ['30.89 states between -6 and 0 eV'],
    '06_ldos_profile.py': [
        'outer layer (7.0 A): valence edge 0.00 eV, conduction edge 0.00 eV',
        'slab centre (14.4 A): valence edge -0.43 eV, conduction edge 1.28 eV'],
    '07_averaged_potential.py': ['55 points, level -0.127 eV'],
}


def checkout_env():
    """Environment that puts the checkout first on the import path."""
    return dict(os.environ, MPLBACKEND='Agg',
                PYTHONPATH=os.pathsep.join(
                    [ROOT] + [p for p in [os.environ.get('PYTHONPATH')] if p]))


def run(arguments, cwd):
    return subprocess.run([sys.executable] + arguments, cwd=str(cwd),
                          env=checkout_env(), capture_output=True, text=True,
                          timeout=300)


def test_every_example_is_listed_in_the_readme():
    with open(os.path.join(EXAMPLES, 'README.md')) as handle:
        readme = handle.read()
    assert sorted(EXPECTED) == SCRIPTS
    for name in SCRIPTS:
        assert '`%s`' % name in readme


def test_scripts_import_the_checkout(tmp_path):
    # The scripts run from an empty directory with checkout_env(); the same
    # environment must import this checkout, not an installed copy.
    result = run(['-c', 'import conquest_tools; print(conquest_tools.__file__)'],
                 tmp_path)
    assert result.returncode == 0, result.stderr
    assert os.path.realpath(result.stdout.strip()).startswith(
        os.path.realpath(ROOT))


@pytest.mark.parametrize('script', SCRIPTS)
def test_example_script_runs(script, tmp_path):
    output = str(tmp_path / 'output') + ('.dat' if script.startswith('01') else '.png')
    result = run([os.path.join(EXAMPLES, script), '-o', output], tmp_path)
    assert result.returncode == 0, result.stderr
    assert os.path.getsize(output) > 0
    assert 'Wrote' in result.stdout
    for line in EXPECTED[script]:
        assert line in result.stdout, result.stdout


@pytest.mark.parametrize('script, argument, message', [
    ('05_pdos.py', SI_PATH, 'not a k-point mesh'),
    ('06_ldos_profile.py', SI_PATH, 'lie on a band-structure path'),
    ('03_ion_file.py', 'missing.ion', 'missing.ion'),
    ('07_averaged_potential.py', SI_PATH, 'SC.OutputAveragePotential T'),
])
def test_example_script_explains_what_is_missing(script, argument, message,
                                                 tmp_path):
    result = run([os.path.join(EXAMPLES, script), argument, '-o',
                  str(tmp_path / 'out.png')], tmp_path)
    assert result.returncode != 0
    assert message in result.stderr
    assert 'Traceback' not in result.stderr


def vacuum_ends(output):
    match = re.search(r'from (-?[0-9.]+) to (-?[0-9.]+) A', output)
    return float(match.group(1)), float(match.group(2))


def test_averaged_potential_example_uses_the_final_cell(tmp_path):
    """It used to put the potential of a relaxation on the starting cell."""
    source = os.path.join(EXAMPLES, 'data', 'si001_slab')
    for name in ('AveragedPotential.dat', 'coords.dat'):
        shutil.copy(os.path.join(source, name), tmp_path / name)
    with open(os.path.join(source, 'Conquest_input')) as handle:
        text = handle.read()
    (tmp_path / 'Conquest_input').write_text(
        text.replace('AtomMove.TypeOfRun          static', 'AtomMove.TypeOfRun          sqnm'))
    # The relaxation stretched the cell by 10 % along the normal.
    lines = (tmp_path / 'coords.dat').read_text().splitlines()
    lines[2] = '    0.0000000000     0.0000000000    %.10f' % (54.6796978717 * 1.1)
    (tmp_path / 'coord_next.dat').write_text('\n'.join(lines) + '\n')

    script = os.path.join(EXAMPLES, '07_averaged_potential.py')
    start = run([script, source, '-o', str(tmp_path / 'a.png')], tmp_path)
    final = run([script, str(tmp_path), '-o', str(tmp_path / 'b.png')], tmp_path)
    assert final.returncode == 0, final.stderr
    for before, after in zip(vacuum_ends(start.stdout), vacuum_ends(final.stdout)):
        assert after == pytest.approx(1.1 * before, abs=0.15)   # printed to 0.1 A


def _slab_copy(tmp_path, *names):
    source = os.path.join(EXAMPLES, 'data', 'si001_slab')
    for name in names:
        shutil.copy(os.path.join(source, name), tmp_path / name)
    return source


def test_averaged_potential_example_needs_the_input(tmp_path):
    """Without it, it drew a plausible plot along z in Bohr."""
    _slab_copy(tmp_path, 'AveragedPotential.dat', 'coords.dat')
    result = run([os.path.join(EXAMPLES, '07_averaged_potential.py'), str(tmp_path),
                  '-o', str(tmp_path / 'out.png')], tmp_path)
    assert result.returncode != 0
    assert 'No Conquest_input' in result.stderr


def test_run_output_example_reads_the_file_the_input_names(tmp_path):
    """It always opened Conquest_out."""
    source = _slab_copy(tmp_path, 'coords.dat')
    shutil.copy(os.path.join(source, 'Conquest_out'), tmp_path / 'slab.out')
    text = open(os.path.join(source, 'Conquest_input')).read()
    (tmp_path / 'Conquest_input').write_text(text + 'IO.OutputFile slab.out\n')
    result = run([os.path.join(EXAMPLES, '02_run_output.py'), str(tmp_path),
                  '-o', str(tmp_path / 'out.png')], tmp_path)
    assert result.returncode == 0, result.stderr
    assert 'DFT total energy' in result.stdout


def test_input_example_refuses_two_species_of_one_element(tmp_path):
    """Its copy gave both the same species number."""
    source = _slab_copy(tmp_path, 'coords.dat')
    text = open(os.path.join(source, 'Conquest_input')).read()
    text = text.replace('1 28.086 Si\n', '1 28.086 SiU\n2 28.086 SiD\n')
    text = text.replace('General.NumberOfSpecies     1', 'General.NumberOfSpecies     2')
    (tmp_path / 'Conquest_input').write_text(text)
    for name in ('SiU', 'SiD'):
        shutil.copy(os.path.join(source, 'Si.ion'), tmp_path / f'{name}.ion')
    result = run([os.path.join(EXAMPLES, '01_input_and_structure.py'),
                  str(tmp_path), '-o', str(tmp_path / 'copy.dat')], tmp_path)
    assert result.returncode != 0
    assert 'more than once' in result.stderr


def test_notebook_cells_run(tmp_path, monkeypatch):
    # The notebook reads data/ and ../tests/test_si_cubic relative to its own
    # folder; mirror that layout so it writes nothing into the checkout.
    work = tmp_path / 'examples'
    work.mkdir()
    (work / 'data').symlink_to(os.path.join(EXAMPLES, 'data'))
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_si_cubic').symlink_to(SI_PATH)
    monkeypatch.syspath_prepend(ROOT)
    monkeypatch.chdir(work)
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: plt.close('all'))

    import conquest_tools
    assert os.path.realpath(conquest_tools.__file__).startswith(
        os.path.realpath(ROOT))

    with open(os.path.join(EXAMPLES, 'conquest_tools_tour.ipynb')) as handle:
        notebook = json.load(handle)
    cells = [''.join(cell['source']) for cell in notebook['cells']
             if cell['cell_type'] == 'code']
    assert len(cells) >= 8
    namespace = {'__name__': '__notebook__'}
    for number, source in enumerate(cells, 1):
        try:
            exec(compile(source, 'cell %d' % number, 'exec'), namespace)
        except Exception as error:  # pragma: no cover - the message is the point
            pytest.fail('Notebook cell %d failed: %r' % (number, error))
    plt.close('all')
    assert (work / 'coords_copy.dat').exists()
    # The notebook is stored without outputs, to keep the repository small.
    assert all(not cell.get('outputs') for cell in notebook['cells']
               if cell['cell_type'] == 'code')


def test_the_pages_count_the_scripts():
    """They still said eight after one was removed."""
    word = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
            'nine', 'ten'][len(SCRIPTS)]
    with open(os.path.join(ROOT, 'README.rst'), encoding='utf-8') as handle:
        assert f'{word} short scripts' in handle.read()
    with open(os.path.join(ROOT, 'docs', 'README.rst'), encoding='utf-8') as handle:
        assert f'{word} scripts' in handle.read()
