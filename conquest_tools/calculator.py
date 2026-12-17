# SPDX-License-Identifier: LGPL-2.1-or-later
#
# Derived from ase/calculators/conquest.py of a CONQUEST-enabled copy of
# ASE 3.29, and modified since. ASE is distributed under the LGPL; see
# LICENSES/LGPL-2.1-or-later.txt. The rest of CONQUEST-tools is MIT.
"""ASE calculator for CONQUEST, based on ASE's command/profile API.

Original interface: J. Kane Shenton, Jack Baker, J. Poulton, Zamaan Raza
and Lionel A. Truflandier, developed and maintained by L. A. Truflandier as
the ASE-CONQUEST fork (https://gitlab.com/lionelalexandre/ase-Conquest).
This module is a 2026 rewrite of their calculator. It works with an
unmodified ASE (3.23 or later) and no longer has to be part of the ASE source.

CONQUEST uses periodic boundary conditions.
"""

import os
import re
import shlex
import warnings
from copy import deepcopy
from pathlib import Path
from shutil import copy2, which

import numpy as np

from ase.calculators.calculator import (
    CalculationFailed,
    ReadError,
    external_calculators,
    register_calculator_class,
)
from ase.calculators.genericfileio import (
    BaseProfile,
    CalculatorTemplate,
    GenericFileIOCalculator,
)
from conquest_tools.input_schema import packed_keyword
from conquest_tools.io.ase_io import (
    FUNCTIONAL_NAMES,
    _run_command,
    get_fermi_level,
    get_k_points,
    make_ion_files,
    normalize_parameters,
    parse_ion,
    read_bands,
    read_conquest_results,
    read_final_structure,
    sort_by_atomic_number,
    write_conquest,
    write_conquest_input,
)
from conquest_tools.io.input import (
    clean_species_label,
    parse_conquest_input,
    species_labels,
)
from conquest_tools.io.out import RELAXATION_RUNS
from ase.units import Hartree


def _bool(value):
    if isinstance(value, str):
        if value.lower() in ('true', 't', '.true.', 'yes', '1'):
            return True
        if value.lower() in ('false', 'f', '.false.', 'no', '0'):
            return False
        raise ValueError(f'Invalid CONQUEST boolean {value!r}')
    return bool(value)


class ConquestProfile(BaseProfile):
    """Launcher command, ion library, engine capabilities, and time limit.

    Set ``supports_general_cells=True`` only for an executable known to read
    full cell matrices. Standard CONQUEST reads diagonal cell components.
    ``timeout`` is an optional limit in seconds for each engine or basis
    generator invocation; the default None imposes no limit.
    """

    configvars = {
        'pseudo_path',
        'gen_basis_cmd',
        'supports_general_cells',
        'timeout',
    }

    def __init__(
        self,
        command=None,
        pseudo_path=None,
        gen_basis_cmd=None,
        supports_general_cells=False,
        timeout=None,
        *,
        binary=None,
    ):
        if command is not None and binary is not None:
            raise TypeError('Specify command or binary, not both')
        command = command or binary or 'Conquest'
        super().__init__(command)
        self.binary = self.command  # compatibility with the original fork
        self.pseudo_path = pseudo_path
        self.gen_basis_cmd = gen_basis_cmd
        self.supports_general_cells = _bool(supports_general_cells)
        if isinstance(timeout, str) and timeout.strip().lower() in (
            '',
            'none',
        ):
            timeout = None
        self.timeout = None if timeout is None else float(timeout)
        if self.timeout is not None and (
            not np.isfinite(self.timeout) or self.timeout <= 0
        ):
            raise ValueError('timeout must be positive or None')

    def get_calculator_command(self, inputfile):
        return []  # CONQUEST always reads Conquest_input from its cwd

    @staticmethod
    def parse_version(stdout):
        """Extract the version from CONQUEST output text.

        Current executables print ``Version comment: ... tag, hash: v1.6-...``
        in their main output; older banners print a release number.
        """
        match = re.search(
            r'tag,\s*hash:\s*v?([0-9]+\.[0-9]+[-\w.]*)', stdout, re.I
        ) or re.search(
            r'CONQUEST[ \t]+(?:release[ \t]+|version[ \t]+)?'
            r'([0-9]+\.[0-9]+(?:\.[0-9]+)?(?:[-\w.]*))',
            stdout,
            re.I,
        )
        if not match:
            raise ReadError('CONQUEST did not report a recognizable version')
        return match.group(1)

    def version(self):
        # CONQUEST has no version option: any invocation reads Conquest_input
        # from its working directory and starts that calculation.  The version
        # is reported in the main output; see Conquest.get_engine_version().
        return None

    @classmethod
    def from_config(cls, cfg, name='conquest'):
        section = cfg.parser[name]
        command = section.get('command', section.get('binary', 'Conquest'))
        # Import the original fork's [parallel] launcher when binary contains
        # only the engine, retaining its key translations and quoting.
        if 'command' not in section and cfg.parser.has_section('parallel'):
            parallel = dict(cfg.parser['parallel'])
            argv = shlex.split(parallel.pop('binary', ''))
            for key, value in parallel.items():
                if key.endswith('_kwarg_trans'):
                    continue
                option = parallel.get(key + '_kwarg_trans', key)
                if value.lower() not in ('false', 'no'):
                    argv.append(option)
                    if value.lower() not in ('true', 'yes'):
                        argv.append(value)
            command = shlex.join(argv + shlex.split(command))
        kwargs = {key: section[key] for key in cls.configvars if key in section}
        return cls(command=command, **kwargs)

    def run(
        self, directory, inputfile, outputfile, errorfile=None, append=False
    ):
        _run_command(
            self.get_command(inputfile), directory, outputfile,
            errorfile or 'Conquest.stderr', 'CONQUEST',
            timeout=self.timeout, append=append,
        )


def _run_type(params):
    return str(params.get('atommovetypeofrun', 'static')).lower()


def _relative_file(directory, name):
    path = Path(name)
    if path.is_absolute() or '..' in path.parts or len(str(name)) > 80:
        raise ValueError(
            'CONQUEST input/output filenames must be relative '
            'to the calculation directory and at most 80 characters'
        )
    target = Path(directory) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _check_cell(atoms, supports_general_cells):
    """Reject a cell that CONQUEST, or this executable, cannot use."""
    if not atoms.pbc.all():
        raise ValueError(
            'CONQUEST requires periodic boundary conditions '
            'in all directions'
        )
    cell = np.asarray(atoms.cell)
    standard_cell = np.allclose(
        cell, np.diag(cell.diagonal()), atol=1e-12, rtol=0
    )
    if not standard_cell and not supports_general_cells:
        raise ValueError(
            'This CONQUEST profile supports only axis-aligned '
            'orthorhombic cells; set supports_general_cells=True '
            'for a verified general-cell executable'
        )
    if atoms.cell.rank != 3 or np.linalg.det(cell) <= 0:
        raise ValueError(
            'CONQUEST requires a nonsingular, right-handed cell'
        )


def _check_run(params):
    """Reject a run whose results could not be read back."""
    if _run_type(params) not in ('static', 'md', *RELAXATION_RUNS):
        raise ValueError(
            f'AtomMove.TypeOfRun={params["atommovetypeofrun"]!r} is not '
            'supported through ASE. Use static (ASE drives the atoms), '
            'md (CONQUEST\'s molecular dynamics) or one of CONQUEST\'s '
            'relaxation methods: ' + ', '.join(RELAXATION_RUNS) + '.'
        )
    if not _bool(params.get('iowriteouttofile', True)):
        raise ValueError(
            'IO.WriteOutToFile must be True for CONQUEST result validation'
        )
    # The main output has the 'DFT total energy' line read_results needs
    # only when IO.Iprint_gen plus the minimisation layer is above 0
    # (energy_module.f90). cg, sqnm and md compute the energy one layer
    # down (control.f90); static and lbfgs do not. pulay runs sqnm.
    iprint_key = 'ioiprintgen' if 'ioiprintgen' in params else 'ioiprint'
    iprint = int(params.get(iprint_key, 0))
    needed = 2 if _run_type(params) in ('cg', 'sqnm', 'pulay', 'md') else 1
    if iprint < needed:
        name = {'ioiprintgen': 'IO.Iprint_gen', 'ioiprint': 'IO.Iprint'}[
            iprint_key
        ]
        raise ValueError(
            f'{name} {iprint} is too low for AtomMove.TypeOfRun '
            f'{_run_type(params)}: CONQUEST then does not print the DFT '
            'total energy the calculator reads. Use '
            f'{name} {needed} or higher (the default is 2).'
        )


def _set_initial_moments(atoms, params, basis, order, directory):
    """Turn ASE's initial moments into spin populations of the species.

    Homogeneous spins of a species can be given to CONQUEST directly.
    """
    moments = atoms.get_initial_magnetic_moments()
    if not np.any(moments):
        return
    if moments.ndim != 1:
        raise ValueError(
            'CONQUEST supports only collinear initial magnetic moments'
        )
    params['spinspinpolarised'] = True
    for species in order:
        selected = moments[
            np.array(atoms.get_chemical_symbols()) == species
        ]
        if not np.allclose(selected, selected[0]):
            raise ValueError(
                'Distinct initial moments for one element require '
                'separate CONQUEST species; '
                'this interface does not yet support them'
            )
        spec = basis.setdefault(species, {})
        charge = parse_ion(species, directory / f'{species}.ion')[
            'atomvalencecharge'
        ]
        if abs(selected[0]) > charge:
            raise ValueError(
                'Initial magnetic moment exceeds the species valence'
            )
        packed = {packed_keyword(key) for key in spec}
        if 'atomspinneup' in packed or 'atomspinnedn' in packed:
            raise ValueError(
                'Specify initial ASE moments or '
                'species spin populations, not both'
            )
        spec['atomspinneup'] = (charge + selected[0]) / 2
        spec['atomspinnedn'] = (charge - selected[0]) / 2


def _uses_order_n(params):
    return str(params.get('dmsolutionmethod', 'diagon')).lower() == 'ordern'


def _check_electronic_convergence(text, params):
    """Raise unless the main output says that the charge has converged."""
    if _uses_order_n(params) and _bool(
        params.get('minemixedlselfconsistent', False)
    ):
        # CONQUEST 1.6 switches its SCF loop off in this mode and
        # converges the charge inside the density-matrix minimisation
        # (initial_read_module.f90), so no SCF message is printed. Each
        # lateDM ends with one of these lines; a relaxation has one per
        # step, and the last one belongs to the reported energy.
        outcomes = re.findall(
            r'lateDM:\s+(reached residual|reset since failed|'
            r'residual rise)',
            text,
        )
        if not outcomes or outcomes[-1] != 'reached residual':
            raise CalculationFailed(
                'CONQUEST did not report convergence of the final '
                'density-matrix minimisation (minE.MixedLSelfConsistent)'
            )
    elif _bool(params.get('mineselfconsistent', True)):
        # Each geometry prints the outcome of its SCF cycle, then its energy.
        # With SC.ContinueOnSCFail T a run goes on after a cycle that failed,
        # so the message must come after the energy of the previous geometry.
        # A density converged from the start "reached SCF residual" instead.
        energies = [m.end() for m in re.finditer(r'DFT total energy\s*=', text)]
        last_cycle = text[energies[-2] if len(energies) > 1 else 0:]
        if not re.search(
            r'(?i)reached SCF (?:tolerance|residual)|Done ! Self-consistent',
            last_cycle,
        ):
            raise CalculationFailed(
                'CONQUEST did not report SCF convergence'
                + (' of the final structure' if len(energies) > 1 else '')
            )
    resets = len(re.findall(r'lateDM: reset since failed to reduce', text))
    if resets:
        # Observed with DM.L_range 20 a0 on 64 Si atoms: the run finished
        # "converged" 0.3 eV/atom above the L_range 16 a0 energy.
        warnings.warn(
            f'CONQUEST reset its order-N density-matrix minimisation '
            f'{resets} time(s) (lateDM failed to reduce the residual). '
            'The final energy may not be the ground state for this '
            'DM.L_range; check convergence with respect to the order-N '
            'settings.',
            UserWarning,
            stacklevel=3,
        )


def _check_relaxation(text):
    """Raise unless the main output says that the relaxation has converged."""
    # A structure already below the tolerances stops at
    # iteration 0 with only the 'below threshold' line.
    if re.search(
        r'(?i)exceeded number of (MD|CG|SD) steps', text
    ):
        raise CalculationFailed(
            'CONQUEST structural relaxation reached its step '
            'limit (AtomMove.NumSteps)'
        )
    if not re.search(
        # With a semicolon it is only the forces, at the start of a cell
        # relaxation (control.f90, full_cg_run).
        r'(?i)converged in\s+\d+\s+iterations|below threshold(?!;)',
        text,
    ):
        raise CalculationFailed(
            'CONQUEST structural relaxation did not report '
            'convergence'
        )


def _skips_forces(params):
    """Whether CONQUEST computes no forces in this run.

    CONQUEST 1.6 skips them in a static diagonalisation run that writes
    wavefunctions or a projected DOS (control.f90), as in the manual's recipe
    for a DOS from a stored density. Such results carry no forces rather than
    invented ones.
    """
    return (
        _run_type(params) == 'static'
        and not _uses_order_n(params)
        and (
            _bool(params.get('iowriteprojdos', False))
            or _bool(params.get('iooutputwf', False))
        )
    )


class ConquestTemplate(CalculatorTemplate):
    def __init__(self):
        super().__init__(
            'conquest', ['energy', 'forces', 'stress', 'free_energy', 'magmom']
        )
        self.inputname = 'Conquest_input'
        self.outputname = 'Conquest.stdout'
        self.errorname = 'Conquest.stderr'
        self.parameters = {}
        self.atoms = None
        self.relaxed_atoms = None
        self.needs_stress = False

    def load_profile(self, cfg):
        return ConquestProfile.from_config(cfg, self.name)

    def write_input(
        self, profile, directory, atoms, parameters, properties=None
    ):
        params = normalize_parameters(parameters)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        _check_cell(
            atoms, bool(profile and profile.supports_general_cells)
        )
        _check_run(params)
        params['iowriteouttoasefile'] = True
        params.setdefault('iotitle', atoms.get_chemical_formula())
        params.setdefault('iocoordinates', params['iotitle'] + '.in')
        params.setdefault('iooutputfile', 'Conquest_out')
        # CONQUEST computes the stress by default but prints its diagonal only.
        # Ask for the whole tensor, so that get_stress() after
        # get_potential_energy() needs no second run.
        self.needs_stress = bool(properties and 'stress' in properties)
        if self.needs_stress:
            params['atommovecalcstress'] = True
            params['atommovefullstress'] = True
        elif 'atommovefullstress' in params:
            self.needs_stress = _bool(params['atommovefullstress'])
        elif _bool(params.get('atommovecalcstress', True)):
            params['atommovefullstress'] = True
        # Outputs and coordinates must not alias one another or input.
        names = [
            params['iocoordinates'],
            params['iooutputfile'],
            self.inputname,
            'Conquest_out_ase',
            self.outputname,
            self.errorname,
            'coord_next.dat',  # written by CONQUEST
        ]
        # The outputs of the last run are put aside under these names.
        names += [name + '.previous' for name in (names[1], names[3], names[6])]
        paths = [_relative_file(directory, name) for name in names]
        if len(set(paths)) != len(paths):
            raise ValueError(
                'CONQUEST coordinate/input/output filenames must differ'
            )
        order = sort_by_atomic_number(atoms)
        basis = deepcopy(params.get('basis', {}))
        self._stage_ion_files(profile, directory, params, basis, order)
        _set_initial_moments(atoms, params, basis, order, directory)
        params['basis'] = basis
        with paths[2].open('w', encoding='utf-8') as fd:
            write_conquest_input(fd, atoms, order, params, directory, basis)
        with paths[0].open('w', encoding='utf-8') as fd:
            write_conquest(
                fd,
                atoms,
                order,
                fractional=_bool(params.get('iofractionalatomiccoords', True)),
                units=params.get('generaldistanceunits', 'Bohr'),
            )
        self.parameters = params
        self.atoms = atoms.copy()

    def _stage_ion_files(self, profile, directory, params, basis, order):
        """Copy or generate the ion file of every species into ``directory``."""
        pseudo = params.get('pseudo_path') or (
            profile.pseudo_path if profile else None
        )
        pseudo = pseudo or os.environ.get('CQ_PP_PATH', '.')
        generator = params.get('gen_basis_command') or params.get(
            'gen_basis_cmd'
        )
        generator = generator or (profile.gen_basis_cmd if profile else None)
        ion_xc = FUNCTIONAL_NAMES.get(params.get('generalfunctionaltype'))
        for species in order:
            spec = basis.get(species, {})
            if spec.get('gen_basis', False):
                make_ion_files(
                    basis,
                    [species],
                    command=generator,
                    directory=directory,
                    xc=spec.get('xc', ion_xc),
                    pseudo_path=pseudo,
                    timeout=profile.timeout if profile else None,
                )
            else:
                self._find_ion_file(species, spec, directory, pseudo, ion_xc)

    def _find_ion_file(self, species, spec, directory, ion_dir, xc):
        target = Path(directory) / f'{species}.ion'
        root = Path(ion_dir).expanduser()
        name = spec.get('file', f'{species}.ion')
        candidates = []
        if spec.get('directory'):
            candidates.append(root / spec['directory'] / name)
        candidates += [root / name, root / 'lib' / name]
        if isinstance(xc, str):
            candidates += [
                root / xc / species / name,
                root / xc.upper() / species / name,
            ]
        candidates += [
            root / species / name,
            Path(name),
            Path(directory) / name,
        ]
        for source in candidates:
            if source.is_file():
                parse_ion(species, source)
                if source.resolve() != target.resolve():
                    copy2(source, target)
                return
        raise FileNotFoundError(
            f'Missing ion file for {species}: {name}; '
            f'provide a basis file or pseudo_path (searched {root})'
        )

    def execute(self, directory, profile):
        # The outputs of the last run are put aside first: they belong to the
        # input that write_inputfiles() has just replaced, and Fortran may
        # leave trailing bytes when it reopens an existing file.
        previous = []
        for name in (
            self.parameters.get('iooutputfile', 'Conquest_out'),
            'Conquest_out_ase',
            'coord_next.dat',  # final structure of a CONQUEST relaxation
        ):
            path = _relative_file(directory, name)
            if path.exists():
                kept = path.with_name(path.name + '.previous')
                path.replace(kept)
                previous.append(kept)
        main = _relative_file(
            directory, self.parameters.get('iooutputfile', 'Conquest_out')
        )
        launcher = profile.get_command(self.inputname)[0]
        if which(launcher) is None and not (Path(directory) / launcher).is_file():
            raise FileNotFoundError(f'Cannot find the command {launcher!r}')
        try:
            profile.run(
                directory,
                self.inputname,
                self.outputname,
                errorfile=self.errorname,
            )
        finally:
            # Once CONQUEST has written its output, the old one has no use.
            # Otherwise, a wrong path behind mpirun say, it stays aside.
            if main.exists():
                for kept in previous:
                    kept.unlink()

    def read_results(self, directory):
        directory = Path(directory)
        params = self.parameters
        main = _relative_file(
            directory, params.get('iooutputfile', 'Conquest_out')
        )
        if not main.is_file():
            raise ReadError(f'Missing CONQUEST main output: {main}')
        text = main.read_text(encoding='utf-8', errors='replace')
        if 'Total run time was:' not in text:
            raise ReadError('CONQUEST did not finish normally')
        _check_electronic_convergence(text, params)
        self.relaxed_atoms = None
        if _run_type(params) != 'static':
            # Molecular dynamics ends after AtomMove.NumSteps with no
            # convergence message; its trajectory is left to the caller.
            if _run_type(params) != 'md':
                _check_relaxation(text)
            self.relaxed_atoms = self._read_relaxed_atoms(directory)
        natoms = len(self.atoms) if self.atoms is not None else None
        results = read_conquest_results(
            main,
            natoms=natoms,
            require_forces=False,
            require_full_stress=self.needs_stress,
        )
        ase_file = directory / 'Conquest_out_ase'
        if not ase_file.is_file():
            raise ReadError('CONQUEST did not produce Conquest_out_ase')
        ase_results = read_conquest_results(
            ase_file, natoms=natoms, require_forces=not _skips_forces(params)
        )
        if not np.isclose(
            results['energy'], ase_results['energy'], atol=1e-8, rtol=0
        ):
            raise ReadError('CONQUEST main and ASE output energies disagree')
        if 'forces' in results and not (
            'forces' in ase_results
            and np.allclose(
                results['forces'], ase_results['forces'], atol=1e-8, rtol=0
            )
        ):
            raise ReadError('CONQUEST main and ASE output forces disagree')
        results.pop('forces', None)
        if 'forces' in ase_results:
            results['forces'] = ase_results['forces']
        if 'free_energy' not in results and _uses_order_n(params):
            # CONQUEST's order-N solver has no electronic entropy term.
            results['free_energy'] = results['energy']
        # Full stress and force-consistent free energy come from the main file.
        if 'fermi_level' in ase_results:
            results['fermi_level'] = ase_results['fermi_level']
        if not _bool(params.get('spinspinpolarised', False)):
            results['magmom'] = 0.0
        return results

    def _read_relaxed_atoms(self, directory):
        """The structure CONQUEST itself arrived at."""
        params = self.parameters
        # CONQUEST moved the atoms (and possibly the cell) itself. Each
        # step writes coord_next.dat before computing its energy and
        # forces, so the file is the structure of the final results.
        if not (directory / 'coord_next.dat').is_file():
            raise ReadError('CONQUEST did not write coord_next.dat')
        if self.atoms is None:
            # read_results() on a run this calculator did not write, with no
            # structure given: the species come from the input of the run.
            labels = species_labels(
                parse_conquest_input(str(directory / 'Conquest_input'))
            )
            if not labels:
                raise ReadError(
                    f'No species in {directory / "Conquest_input"} to read '
                    'coord_next.dat with'
                )
            return read_final_structure(
                directory,
                _bool(params.get('iofractionalatomiccoords', True)),
                [clean_species_label(labels[key]) for key in sorted(labels, key=int)],
            )
        relaxed = read_final_structure(
            directory,
            _bool(params.get('iofractionalatomiccoords', True)),
            sort_by_atomic_number(self.atoms),
        )
        if len(relaxed) != len(self.atoms) or list(
            relaxed.symbols
        ) != list(self.atoms.symbols):
            raise ReadError(
                'coord_next.dat does not match the calculated structure'
            )
        # CONQUEST wraps every atom into the cell. Return each atom as
        # the periodic image nearest to where it started, so that the
        # displacement from the input structure is the relaxation itself.
        scaled = relaxed.get_scaled_positions(wrap=False)
        relaxed.set_scaled_positions(
            scaled
            - np.round(
                scaled - self.atoms.get_scaled_positions(wrap=False)
            )
        )
        return relaxed


def _exact_weights(directory, printed):
    """The k-point weights of a run, to more than the printed three decimals.

    ``Conquest_out_ase`` prints them as ``f12.3`` (1/32 as 0.031), and the
    occupations divided by them would be wrong by as much. ``eigenvalues.dat``
    of the same run has ten decimals; without it the printed weights are
    normalised, which is exact for a mesh of equal weights.
    """
    path = Path(directory) / 'eigenvalues.dat'
    if path.is_file():
        weights = []
        with path.open(encoding='utf-8', errors='replace') as fd:
            for line in fd:
                fields = line.split()
                if not line.startswith('#') and len(fields) == 5:
                    weights.append(float(fields[4]))
                    if len(weights) == len(printed):
                        return np.array(weights)
    total = printed.sum()
    return printed / total if total > 0 else printed


class Conquest(GenericFileIOCalculator):
    """CONQUEST calculator with lazy electronic-state accessors.

    By default CONQUEST computes one structure and ASE moves the atoms. With
    ``AtomMove.TypeOfRun`` set to cg, sqnm or lbfgs CONQUEST relaxes the
    structure itself, and with md it runs molecular dynamics; see
    :meth:`get_relaxed_atoms`.
    """

    default_parameters = {
        'grid_cutoff': 100,
        'kpts': None,
        'xc': 'PBE',
        'self_consistent': True,
        'scf_tolerance': 1e-6,
        'nspin': 1,
        'general.pseudopotentialtype': 'Hamann',
        # Level 2 exposes the explicit negligible-entropy diagnostic.
        'io.iprint': 2,
        'io.fractionalatomiccoords': True,
        'sc.maxiters': 50,
        # Methfessel-Paxton; without Diag.MPOrder CONQUEST uses order 0,
        # which is Gaussian smearing.
        'diag.smearingtype': 1,
        'diag.kt': 0.001,
        'atommove.typeofrun': 'static',
        'dm.solutionmethod': 'diagon',
        'io.writeouttoasefile': True,
    }

    def __init__(
        self, profile=None, directory='.', atoms=None, basis=None, **kwargs
    ):
        for name in ('label', 'restart', 'ignore_bad_restart_file'):
            if name in kwargs:
                raise TypeError(
                    f'{name} is unsupported; use directory and a new calculator'
                )
        command = kwargs.pop('command', None) or os.environ.get(
            'ASE_CONQUEST_COMMAND'
        )
        if profile is None:
            pseudo = kwargs.get('pseudo_path') or os.environ.get('CQ_PP_PATH')
            generator = kwargs.get('gen_basis_cmd') or os.environ.get(
                'CQ_GEN_BASIS_CMD'
            )
            if command:
                warnings.warn(
                    'Passing command or using ASE_CONQUEST_COMMAND '
                    'is deprecated. '
                    'Use ConquestProfile(command=...).',
                    FutureWarning,
                    stacklevel=2,
                )
                profile = ConquestProfile(
                    command=command, pseudo_path=pseudo, gen_basis_cmd=generator
                )
            elif 'conquest' not in self.cfg.parser:
                profile = ConquestProfile(
                    pseudo_path=pseudo, gen_basis_cmd=generator
                )
        elif command:
            raise TypeError('Specify a profile or command, not both')
        params = normalize_parameters(self.default_parameters)
        params.update(normalize_parameters(kwargs))
        if basis is not None:
            params['basis'] = deepcopy(basis)
        super().__init__(
            template=ConquestTemplate(),
            profile=profile,
            directory=directory,
            parameters=params,
        )
        self._clear_bands()
        if atoms is not None:
            atoms.calc = self

    def _clear_bands(self):
        self.eigenvalues = self.occupancies = self.kpoints = self.weights = (
            self.eFermi
        ) = None
        self._bands_loaded = False

    def calculate(self, atoms, properties, system_changes):
        self._clear_bands()
        self.results = {}
        super().calculate(atoms, properties, system_changes)

    def read_results(self):
        self._clear_bands()
        if not self.template.parameters:
            # A run this calculator did not write: what it was constructed
            # with says how to read it.
            self.template.parameters = normalize_parameters(self.parameters)
            self.template.atoms = self.atoms
        self.results = self.template.read_results(self.directory)
        # After write_inputfiles() and a run launched by the user, the results
        # belong to the structure the input was written for.
        if self.template.atoms is not None:
            self.atoms = self.template.atoms.copy()

    def _get_bands(self):
        if self._bands_loaded:
            return
        if not self.results:
            raise ReadError(
                'Calculate energy before requesting electronic states'
            )
        if (
            str(self.parameters.get('dmsolutionmethod', 'diagon')).lower()
            != 'diagon'
        ):
            raise ReadError(
                'Electronic states are unavailable for order-N calculations'
            )
        path = self.directory / 'Conquest_out_ase'
        with path.open(encoding='utf-8', errors='replace') as fd:
            self.eFermi = get_fermi_level(fd)
        with path.open(encoding='utf-8', errors='replace') as fd:
            self.kpoints, self.weights = get_k_points(fd)
        self.weights = _exact_weights(self.directory, self.weights)
        nspin = self.get_number_of_spins()
        with path.open(encoding='utf-8', errors='replace') as fd:
            self.eigenvalues, self.occupancies = read_bands(nspin, fd)
        self._bands_loaded = True

    def get_ibz_k_points(self):
        self._get_bands()
        return self.kpoints.copy()

    def get_k_point_weights(self):
        self._get_bands()
        return self.weights.copy()

    def get_eigenvalues(self, kpt=0, spin=0):
        self._get_bands()
        if self.eigenvalues is None:
            raise ReadError(
                'CONQUEST did not print eigenvalues; increase IO.Iprint'
            )
        return self.eigenvalues[spin, kpt].copy() * Hartree

    def get_occupation_numbers(self, kpt=0, spin=0):
        self._get_bands()
        if self.occupancies is None:
            raise ReadError(
                'CONQUEST did not print occupancies; increase IO.Iprint'
            )
        weight = self.weights[kpt]
        if weight <= 0:
            raise ReadError(
                'Cannot recover occupations at a zero-weight k-point'
            )
        # CONQUEST stores occ = f * w_k without spin degeneracy; ASE returns
        # occupations per state (maximum 2 for nspin=1, 1 for nspin=2).
        return (
            self.occupancies[spin, kpt].copy()
            * (2 / self.get_number_of_spins())
            / weight
        )

    def get_fermi_level(self):
        self._get_bands()
        return self.eFermi

    def get_relaxed_atoms(self):
        """Final structure of a relaxation or MD run by CONQUEST itself.

        With ``AtomMove.TypeOfRun`` set to a relaxation method (cg, sqnm,
        lbfgs), CONQUEST moves the atoms, and the cell with
        ``AtomMove.OptCell``; with ``md`` it runs molecular dynamics, and this
        is the structure of the last step. The energy, forces and stress
        returned by the calculator then belong to this final structure, not to
        the Atoms object the calculation was started from, which ASE leaves
        unchanged.
        """
        relaxed = self.template.relaxed_atoms
        if relaxed is None:
            raise ReadError(
                'No relaxed structure: run a calculation with '
                'AtomMove.TypeOfRun set to cg, sqnm, lbfgs or md first'
            )
        atoms = relaxed.copy()
        if self.template.atoms is not None:
            reference = self.template.atoms
            atoms.set_constraint(reference.constraints)
            if reference.has('initial_magmoms'):
                atoms.set_initial_magnetic_moments(
                    reference.get_initial_magnetic_moments()
                )
        return atoms

    def band_structure(self):
        """Band structure of the last calculation along its k-points."""
        from ase.spectrum.band_structure import get_band_structure

        self._get_bands()
        return get_band_structure(calc=self)

    def get_engine_version(self):
        """Version reported by the executable in the last main output."""
        params = self.template.parameters or self.parameters
        path = self.directory / params.get('iooutputfile', 'Conquest_out')
        if not path.is_file():
            raise ReadError('Run a calculation before requesting the version')
        return ConquestProfile.parse_version(
            path.read_text(encoding='utf-8', errors='replace')
        )

    def get_number_of_spins(self):
        params = self.template.parameters or self.parameters
        return 2 if _bool(params.get('spinspinpolarised', False)) else 1


# The name SevenNet and other external calculators use for theirs.
ConquestCalculator = Conquest

# Lets ASE find the calculator by name once this module is imported, as it did
# when the calculator was part of the ASE source.
if 'conquest' not in external_calculators:
    register_calculator_class('conquest', Conquest)
