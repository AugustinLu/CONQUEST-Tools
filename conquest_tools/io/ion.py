"""Reader for CONQUEST's ion files (``.ion``), and summaries of them."""

import os
import re
from dataclasses import dataclass, field

from ._text import fortran_float, read_text


@dataclass
class IonData:
    """Basis functions and pseudopotential of a species, as the file holds them.

    ``paos`` and ``kbs`` are lists of radial functions, and ``vna``,
    ``vlocal`` and ``core`` are single ones or ``None``.  Each is a dict with
    the grid (``npts``, ``delta``, ``cutoff``) and the values ``f`` at the radii
    ``r``, in Bohr; a PAO also has ``l``, ``n``, ``z`` (its zeta), ``is_pol`` and
    ``pop``, and a KB projector ``l``, ``n`` and ``energy`` (Rydberg).

    The file stores a PAO divided by ``r**l``: multiply its ``f`` by ``r**l``
    for the radial function itself.
    """

    symbol: str = ''
    mass: float = 0.0
    valence_charge: float = 0.0
    xc_functional: str = ''
    basis_info: str = ''
    pseudo_info: str = ''
    paos: list = field(default_factory=list, repr=False)
    kbs: list = field(default_factory=list, repr=False)
    vna: dict | None = field(default=None, repr=False)
    vlocal: dict | None = field(default=None, repr=False)
    core: dict | None = field(default=None, repr=False)


def _tagged_text(text, tag):
    match = re.search(rf'<{tag}>\s*(.*?)\s*</{tag}>', text, re.DOTALL)
    return match.group(1) if match else ''


def _radial_function(lines):
    """Read ``npts delta cutoff`` and the table of ``r f`` rows after it."""
    npts, delta, cutoff = next(lines).split()[:3]
    table = [next(lines).split() for _ in range(int(npts))]
    return {
        'npts': int(npts), 'delta': fortran_float(delta), 'cutoff': fortran_float(cutoff),
        'r': [fortran_float(row[0]) for row in table],
        'f': [fortran_float(row[1]) for row in table],
    }


def parse_ion_file(filepath):
    """Read a ``.ion`` file into an :class:`IonData`.

    Raises ``FileNotFoundError`` when there is no such file and ``ValueError``
    when it is not an ion file or is cut short.
    """
    data = IonData()
    text = read_text(filepath)

    data.basis_info = _tagged_text(text, 'Conquest_basis_info')
    data.pseudo_info = _tagged_text(text, 'Conquest_pseudopotential_info')
    functional = re.search(r'XC description[^:\n]*:([^:\n]*)', data.pseudo_info)
    if functional:
        data.xc_functional = functional.group(1).strip()

    body = re.sub(r'<preamble>.*?</preamble>', '', text, flags=re.DOTALL)
    lines = iter([line.strip() for line in body.splitlines() if line.strip()])
    name = os.path.basename(filepath)
    try:
        n_paos, n_kbs, has_local = _read_body(lines, data)
    except (StopIteration, ValueError, IndexError, AttributeError) as error:
        raise ValueError(f'{name} is not a complete ion file: '
                         f'{error or "it ends inside a table"}') from error
    if not data.paos:
        raise ValueError(f'{name} is not an ion file: it holds no orbitals')
    for found, declared, what in ((len(data.paos), n_paos, 'orbitals'),
                                  (len(data.kbs), n_kbs, 'projectors')):
        if declared not in (None, found):
            raise ValueError(f'{name} is not a complete ion file: it holds {found} {what} '
                             f'where its header says {declared}')
    for found, what in (
            (data.vna is not None, 'neutral-atom potential'),
            (has_local, 'local potential'),
            (data.core is not None or 'ncludes partial core corr' not in data.pseudo_info,
             'core charge, which its header announces')):
        if not found:
            raise ValueError(f'{name} is not a complete ion file: it has no {what}')
    return data


def _read_body(lines, data):
    """Fill ``data`` from the lines that follow the preamble.

    Returns the numbers of orbitals and projectors that the header declares
    (``None`` when it does not name them as CONQUEST does), and whether the
    local potential is there.
    """
    section = None
    n_paos = n_kbs = None
    has_chlocal = False
    for line in lines:
        fields = line.split()
        if line.startswith('#'):
            section = line.lstrip('# ').split(':')[0]
            if section in ('Vna', 'Vlocal', 'Core'):
                setattr(data, section.lower(), _radial_function(lines))
            elif section == 'Chlocal':
                # What a Siesta ion file has in place of Vlocal.
                _radial_function(lines)
                has_chlocal = True
        elif section == 'PAOs' and 'orbital l' in line:
            l, n, z, is_pol = (int(value) for value in fields[:4])
            data.paos.append({'l': l, 'n': n, 'z': z, 'is_pol': is_pol,
                              'pop': fortran_float(fields[4]), **_radial_function(lines)})
        elif section == 'KBs' and 'kb l, n' in line:
            # Written with (2i3,f21.16): an energy under -100 Ry touches n.
            l, n, energy = re.match(r'(\d+)\s+(\d+)\s*(-?\d+\.\S*)', line).groups()
            data.kbs.append({'l': int(l), 'n': int(n),
                             'energy': fortran_float(energy), **_radial_function(lines)})
        elif 'no of orbitals' in line:
            n_paos = int(fields[1])
        elif 'no of proj' in line:
            n_kbs = int(fields[1])
        elif 'Element symbol' in line and not data.symbol:
            data.symbol = fields[0]
        elif 'Mass' in line and 'Self energy' not in line:
            data.mass = fortran_float(fields[0])
        elif 'Valence charge' in line:
            data.valence_charge = fortran_float(fields[0])
    return n_paos, n_kbs, data.vlocal is not None or has_chlocal


# Highest zeta of the occupied and of the polarisation shells.
_BASIS_SET_TYPES = {
    (1, 0): 'SZ (minimal)',
    (1, 1): 'SZP (small)',
    (2, 1): 'DZP (medium)',
    (2, 2): 'DZDP',
    (3, 3): 'TZTP (large)',
}


def get_basis_set_type(ion_data):
    """The usual name of a basis set, from the zetas of its PAOs."""
    occupied = max((pao['z'] for pao in ion_data.paos if not pao['is_pol']), default=0)
    polarisation = max((pao['z'] for pao in ion_data.paos if pao['is_pol']), default=0)
    return _BASIS_SET_TYPES.get((occupied, polarisation), 'Custom')


def format_basis_set(ion_data):
    """The basis set and the pseudopotential of an ion file, as text."""
    rule = '-' * 28
    return '\n'.join([
        f"Basis Set Info for {ion_data.symbol or 'Unknown'}:", rule,
        ion_data.basis_info or 'No basis info found in file.',
        '',
        'Pseudopotential Info:', rule,
        ion_data.pseudo_info or 'No pseudopotential info found in file.',
    ])
