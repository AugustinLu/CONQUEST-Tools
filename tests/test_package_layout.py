"""The parsers live in conquest_tools, which does not depend on the GUI package.

The calculator and the command-line tools therefore run where no GUI library is
installed, on a cluster for instance.
"""
import ast
import importlib
import inspect
import os
import pkgutil
import re
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

import conquest_gui
import conquest_tools
import conquest_tools.io
from conquest_tools.io import ase_io

REPO_ROOT = Path(__file__).resolve().parents[1]
SILICON = REPO_ROOT / 'tests' / 'test_si_cubic'

GUI_LIBRARIES = ('PySide6', 'shiboken6', 'pyqtgraph', 'py3Dmol', 'psutil')


def run_python(code, *arguments, cwd=None):
    """Run ``code`` in a new interpreter that imports this checkout."""
    environment = dict(os.environ)
    environment['MPLBACKEND'] = 'Agg'
    environment['PYTHONPATH'] = os.pathsep.join(
        filter(None, [str(REPO_ROOT), environment.get('PYTHONPATH')]))
    return subprocess.run(
        [sys.executable, '-c', code, *arguments],
        cwd=cwd, capture_output=True, text=True, env=environment,
    )


def source_files(package):
    return sorted((REPO_ROOT / package).rglob('*.py'))


def imported_modules(path):
    """Absolute names of everything a source file imports, at any depth."""
    package = '.'.join(path.relative_to(REPO_ROOT).with_suffix('').parts[:-1])
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ''
            if node.level:
                parent = package.split('.')[:len(package.split('.')) - node.level + 1]
                base = '.'.join(filter(None, ['.'.join(parent), base]))
            names.add(base)
            names.update(f'{base}.{alias.name}' for alias in node.names)
    return names


# The dependency points one way.

@pytest.mark.parametrize(
    'path', source_files('conquest_tools'),
    ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_no_module_of_conquest_tools_imports_the_gui_package(path):
    # Read from the source, so that an import inside a function counts too.
    forbidden = ('conquest_gui', *GUI_LIBRARIES)
    found = {name for name in imported_modules(path)
             if name.split('.')[0] in forbidden}
    assert not found


def test_conquest_tools_loads_without_the_gui_package():
    """Every module imports with conquest_gui and the GUI libraries absent."""
    code = (
        'import importlib, pkgutil, sys\n'
        f'blocked = ("conquest_gui", *{GUI_LIBRARIES!r})\n'
        'for name in blocked:\n'
        '    sys.modules[name] = None\n'
        'import conquest_tools\n'
        'names = [module.name for module in pkgutil.walk_packages(\n'
        '    conquest_tools.__path__, "conquest_tools.")]\n'
        'for name in names:\n'
        '    importlib.import_module(name)\n'
        'assert all(sys.modules[name] is None for name in blocked)\n'
        'assert "matplotlib.pyplot" not in sys.modules, "pyplot"\n'
        'print(len(names))\n'
    )
    result = run_python(code)
    assert result.returncode == 0, result.stderr
    walked = [module.name for module in pkgutil.walk_packages(
        conquest_tools.__path__, 'conquest_tools.')]
    assert int(result.stdout) == len(walked) >= 14


# What conquest_tools.io offers.

def test_parsers_are_importable_from_conquest_tools_io():
    from conquest_tools.io import (
        parse_conquest_input, parse_ion_file, parse_structure_file,
    )
    from conquest_tools.io.bands import load_band_structure
    from conquest_tools.io.pdos import load_all_pdos

    assert parse_conquest_input(str(SILICON / 'Conquest_input'))
    assert parse_ion_file(str(SILICON / 'Si.ion')).symbol == 'Si'
    assert len(parse_structure_file(str(SILICON / 'coords.dat'))['atoms']) == 8
    assert load_band_structure(str(SILICON)).has_projections
    assert load_all_pdos(str(SILICON))['species_labels']


def test_every_name_listed_by_conquest_tools_io_exists():
    listed = conquest_tools.io.__all__
    assert len(listed) == len(set(listed))
    for name in listed:
        assert hasattr(conquest_tools.io, name), name


def test_ase_readers_and_writers_are_importable_from_conquest_tools_io():
    public = [
        name for name, value in vars(ase_io).items()
        if not name.startswith('_')
        and (inspect.isfunction(value) or inspect.isclass(value))
        and value.__module__ == ase_io.__name__
    ]
    assert {'read_conquest', 'write_conquest', 'read_conquest_input',
            'write_conquest_input', 'read_conquest_out', 'get_fermi_level',
            'make_ion_files', 'canonical_key'} <= set(public)
    for name in public:
        assert getattr(conquest_tools.io, name) is getattr(ase_io, name), name
        assert name in conquest_tools.io.__all__, name


def test_parser_and_ase_names_do_not_collide():
    """Both families are exported side by side; neither may hide the other."""
    parsers = set()
    for module in ('input', 'structure', 'ion', 'out', 'md', 'combine',
                   'potential'):
        loaded = importlib.import_module(f'conquest_tools.io.{module}')
        parsers.update(
            name for name, value in vars(loaded).items()
            if not name.startswith('_')
            and getattr(value, '__module__', None) == loaded.__name__)
    ase_names = {name for name, value in vars(ase_io).items()
                 if not name.startswith('_')
                 and getattr(value, '__module__', None) == ase_io.__name__}
    assert not parsers & ase_names


def test_ase_registers_the_formats_while_it_is_still_loading():
    """ASE imports conquest_tools in the middle of importing ``ase.io``.

    A module of conquest_tools.io that imported ``ase.io`` at its top would
    close a circle there, and ASE would drop the three formats with a warning.
    """
    if not any(entry.value.startswith('conquest_tools.')
               for entry in entry_points(group='ase.ioformats')):
        pytest.skip('CONQUEST-tools is not installed: no ase.ioformats entry points')
    code = (
        'import warnings\n'
        'warnings.simplefilter("error")\n'
        'import ase.io\n'
        'from ase.io.formats import ioformats\n'
        'for name in ("conquest", "conquest-input", "conquest-out"):\n'
        '    assert ioformats[name].module_name == "conquest_tools.io", name\n'
        'import sys\n'
        'atoms = ase.io.read(sys.argv[1], format="conquest")\n'
        'print(len(atoms))\n'
    )
    result = run_python(code, str(SILICON / 'coords.dat'))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '8'


# Command-line tools that are not viewers.

def test_input_checker_runs_without_the_gui_libraries(tmp_path):
    code = (
        'import sys\n'
        f'for name in {GUI_LIBRARIES!r} + ("matplotlib",):\n'
        '    sys.modules[name] = None\n'
        'sys.argv = ["conquest-input-check", sys.argv[1]]\n'
        'from conquest_gui.check_input import main\n'
        'main()\n'
    )
    result = run_python(code, str(SILICON / 'Conquest_input'), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert 'for CONQUEST 1.6' in result.stdout


def test_structure_converter_runs_without_the_gui_libraries(tmp_path):
    code = (
        'import sys\n'
        f'for name in {GUI_LIBRARIES!r}:\n'
        '    sys.modules[name] = None\n'
        'import ase.io\n'
        'from ase.build import bulk\n'
        'ase.io.write("si.xyz", bulk("Si", cubic=True))\n'
        'sys.argv = ["conquest-structure-convert", "si.xyz",\n'
        '            "--conquest-input", sys.argv[1]]\n'
        'from conquest_gui.convert_structure import main\n'
        'main()\n'
    )
    result = run_python(code, str(SILICON / 'Conquest_input'), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    lines = (tmp_path / 'coords.dat').read_text().splitlines()
    assert lines[3].split() == ['8']
    assert all(line.split()[3] == '1' for line in lines[4:12])


# One version, held by conquest_tools.

def test_version_is_held_by_conquest_tools():
    from conquest_tools import _version

    assert conquest_tools.__version__ == _version.__version__
    assert conquest_gui.__version__ == _version.__version__
    assert conquest_gui.__release_date__ == _version.__release_date__
    assert conquest_tools.__release_date__ == _version.__release_date__


def test_packaging_reads_the_version_and_the_keywords_from_conquest_tools():
    pyproject = (REPO_ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    attribute = re.search(r'^version = \{attr = "([\w.]+)"\}$', pyproject, re.M)
    module_name, _, name = attribute.group(1).rpartition('.')
    assert module_name.split('.')[0] == 'conquest_tools'
    assert getattr(importlib.import_module(module_name), name) \
        == conquest_tools.__version__

    # default_inputs.json is read from beside input_schema.py, so it has to be
    # declared as data of the same package to reach an installation.
    from conquest_tools import input_schema

    assert (Path(input_schema.__file__).parent / 'default_inputs.json').is_file()
    assert re.search(r'^conquest_tools = \[.*"\*\.json".*\]$', pyproject, re.M)
    assert len(input_schema.load_default_inputs()) > 300
