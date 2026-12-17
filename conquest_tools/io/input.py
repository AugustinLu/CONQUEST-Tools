"""Reader for ``Conquest_input`` and the meaning of what it holds."""

import os
import re

from ase.data import atomic_numbers

from ..input_schema import BLOCK_KEYWORDS, documented_spellings, packed_keyword
from ._text import fortran_float, read_text

# CONQUEST's own FDF tokenizer (src/input_module.f90) treats '!', '#' and ';'
# as comment characters, and ignores them inside a string delimited by " ' or `.
# Mirror that here so an inline comment never leaks into a keyword's value.
_COMMENT_CHARS = '!#;'
_STRING_DELIMITERS = "\"'`"

# CONQUEST stores a LibXC GGA functional pair as a negative six-digit value:
# the first three digits are the exchange functional and the last three are
# the correlation functional.  Keep the small display vocabulary here rather
# than making the GUI know about CONQUEST's internal encoding.
_LIBXC_EXCHANGE_NAMES = {
    101: "PBE",
    102: "revPBE",
    116: "PBEsol",
    117: "RPBE",
    118: "Wu–Cohen",
}
_LIBXC_CORRELATION_NAMES = {
    130: "PBE",
    133: "PBEsol",
}


# Keys that parse_conquest_input() makes up from the species and DFT+U blocks.
# They contain species labels, which are not CONQUEST keywords: 'Si_1' and
# 'Si1' may be two species, so these keys are matched as written.
_GENERATED_PREFIXES = ('ChemicalSpecies.', 'DFTplusU.')


class ConquestInput(dict):
    """The settings of a ``Conquest_input``, found the way CONQUEST finds them.

    A plain ``dict`` whose keys keep the spelling of the file, which is what
    iterating over it gives and what the input checker reports on. Looking a
    key up (``[]``, ``in``, ``get``) ignores case and the characters ``.``,
    ``_`` and ``-``, as CONQUEST does: ``data.get('IO.Coordinates')`` finds a
    line written ``io.coordinates`` or ``iocoordinates``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.update(*args, **kwargs)

    def _stored(self, key):
        """The spelling under which ``key`` is stored, or ``key`` itself."""
        if (not isinstance(key, str) or dict.__contains__(self, key)
                or key.startswith(_GENERATED_PREFIXES)):
            return key
        packed = packed_keyword(key)
        for stored in dict.keys(self):
            if (isinstance(stored, str)
                    and not stored.startswith(_GENERATED_PREFIXES)
                    and packed_keyword(stored) == packed):
                return stored
        return key

    def __contains__(self, key):
        return super().__contains__(self._stored(key))

    def __getitem__(self, key):
        return super().__getitem__(self._stored(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._stored(key), value)

    def __delitem__(self, key):
        super().__delitem__(self._stored(key))

    def get(self, key, default=None):
        return super().get(self._stored(key), default)

    def pop(self, key, *default):
        return super().pop(self._stored(key), *default)

    def setdefault(self, key, default=None):
        return super().setdefault(self._stored(key), default)

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def copy(self):
        return type(self)(self)


# The words fdf_boolean (src/input_module.f90) takes for true and for false.
_TRUE_WORDS = ('yes', 'true', '.true.', 't', 'y')
_FALSE_WORDS = ('no', 'false', '.false.', 'f', 'n')


def flag_value(value):
    """A logical input value as CONQUEST reads it, or ``None`` if it is not one.

    ``yes``, ``true``, ``.true.``, ``t`` and ``y`` are true, as is a keyword
    given with no value; ``no``, ``false``, ``.false.``, ``f`` and ``n`` are
    false; case does not matter.
    """
    words = str(value).split()
    if not words:
        return True
    word = words[0].lower()
    if word in _TRUE_WORDS:
        return True
    if word in _FALSE_WORDS:
        return False
    return None


def read_flag(input_data, keyword, default):
    """The logical input ``keyword`` of a parsed ``Conquest_input``.

    ``default`` is returned when the input does not give the keyword, and
    also when its value is not a logical one: CONQUEST stops on such an
    input, which a viewer has no reason to do.
    """
    if keyword not in input_data:
        return default
    value = flag_value(input_data[keyword])
    return default if value is None else value


def uses_kpoint_path(directory):
    """Whether the run sampled k-points along lines.

    ``Diag.KspaceLines T`` says so, unless ``Diag.MPMesh`` is true: CONQUEST
    then ignores it (initial_read_module.f90).  A list of k-points can be a
    path or a mesh; the ASE calculator notes in the input when it is a path.
    """
    path = os.path.join(directory, 'Conquest_input')
    input_data = parse_conquest_input(path)
    if read_flag(input_data, 'Diag.MPMesh', False):
        return False
    return (read_flag(input_data, 'Diag.KspaceLines', False)
            or (os.path.exists(path) and KPOINT_PATH_NOTE in read_text(path)))


def distance_units(value):
    """``'bohr'`` or ``'angstrom'`` for a value of ``General.DistanceUnits``.

    CONQUEST looks at the first letters only (initial_read_module.f90), so
    ``Ang``, ``A`` and ``Angstrom`` are the same.
    """
    name = str(value).strip().lower()
    if name.startswith(('a0', 'bo')):
        return 'bohr'
    if name.startswith('a'):
        return 'angstrom'
    raise ValueError(f'Unknown General.DistanceUnits {value!r}: CONQUEST has '
                     'Bohr and Angstrom')


def species_labels(input_data):
    """``{species index: label}`` from the ``ChemicalSpeciesLabel`` block.

    Indices are strings, as they are in the coordinate file. ``input_data`` is
    what :func:`parse_conquest_input` returned.
    """
    labels = {}
    block = input_data.get('%block ChemicalSpeciesLabel', '')
    for line in str(block).splitlines():
        parts = strip_comment(line).split()
        if len(parts) >= 3:
            labels[parts[0]] = parts[2]
    return labels


#: Comment the ASE calculator writes above a list of k-points that is a band
#: path. Nothing else in the file tells such a list from a mesh.
KPOINT_PATH_NOTE = '# k-points along a band path'


# An element followed by a spin direction, as in NiU and NiD.
_SPIN_LABEL = re.compile(r'([A-Z][a-z]?)(?:U|D|[Uu][Pp]|[Dd][Nn]|[Dd]own|DOWN)$')


def clean_species_label(label):
    """Element of a species label: ``SiCQ`` -> ``Si``, ``O_1`` -> ``O``.

    MakeIonFiles names its ion files ``<element>CQ.ion`` and the species label
    takes that stem, so the ``CQ`` suffix is trimmed before any ``_`` or digit
    suffix.  So is a spin direction, as in ``NiU`` and ``NiD`` (or ``Niup`` and
    ``Nidn``) for the two sublattices of an antiferromagnet, unless the label
    is an element written in another case: ``CU`` is copper.  A label that
    names no element is returned without its suffix.
    """
    label = str(label)
    clean = re.sub(r'CQ(?=$|[_0-9])', '', label)
    clean = re.sub(r'[_0-9].*$', '', clean)
    if not clean:
        clean = re.sub(r'[^a-zA-Z]', '', label)
    for candidate in (clean, clean.capitalize()):
        if candidate in atomic_numbers:
            return candidate
    spin = _SPIN_LABEL.match(clean)
    if spin and spin.group(1) in atomic_numbers:
        return spin.group(1)
    return clean or label


def format_functional_type(value):
    """Return a readable name for CONQUEST's functional setting.

    Older inputs use small positive CONQUEST codes while LibXC inputs may use
    a negative exchange/correlation pair such as ``-116133`` for PBEsol.
    Unknown values remain visible so the display never hides input data.
    """
    raw = str(value).strip()
    try:
        numeric = int(raw)
    except (TypeError, ValueError):
        return raw or "Unknown"

    if numeric < 0:
        digits = str(abs(numeric))
        if len(digits) == 6:
            exchange = int(digits[:3])
            correlation = int(digits[3:])
            x_name = _LIBXC_EXCHANGE_NAMES.get(exchange, f"exchange {exchange}")
            c_name = _LIBXC_CORRELATION_NAMES.get(correlation, f"correlation {correlation}")
            if x_name == c_name:
                return f"{x_name} (LibXC {exchange}/{correlation})"
            return f"LibXC {x_name} + {c_name} ({exchange}/{correlation})"

    return raw


_TOKEN_EXTRA = frozenset('$%&*+-./@^_~')


def fdf_tokens(line):
    """The ``[first, last]`` character spans of the tokens of an input line.

    As CONQUEST's ``fdf_parse`` (input_module.f90): letters, digits and
    ``$%&*+-./@^_~`` make tokens; anything else, ``=`` included, separates
    them; ``"``, ``'`` and a backquote delimit a string, which is one token
    without its quotes; ``!``, ``#`` and ``;`` start a comment outside one.
    """
    spans, in_token, delimiter = [], False, None
    for index, character in enumerate(line):
        if character in _COMMENT_CHARS and delimiter is None:
            break
        if delimiter is not None:
            if character == delimiter:
                delimiter, in_token = None, False
            else:
                spans[-1][1] = index
        elif character.isascii() and (character.isalnum() or character in _TOKEN_EXTRA):
            if not in_token:
                in_token = True
                spans.append([index, index])
            spans[-1][1] = index
        elif character == '<':
            spans.append([index, index])
            in_token = False
        elif character in _STRING_DELIMITERS:
            if in_token:
                spans[-1][1] = index
            else:
                delimiter, in_token = character, True
                spans.append([index + 1, index + 1])
        else:
            in_token = False
    return spans


def strip_comment(line):
    """Return ``line`` with any trailing FDF comment removed."""
    delimiter = None
    for index, character in enumerate(line):
        if delimiter is not None:
            if character == delimiter:
                delimiter = None
        elif character in _STRING_DELIMITERS:
            delimiter = character
        elif character in _COMMENT_CHARS:
            return line[:index]
    return line


def parse_dft_plus_u_block(block_content):
    """Parse a CONQUEST 1.6 ``DFTplusU`` projector block.

    Each non-comment line contains ``species n l zeta U`` with ``U`` in
    Hartree.  Values are returned with their natural Python numeric types.  A
    malformed row is retained with an ``error`` field so callers such as the
    input checker can report every bad line in one pass.
    """
    projectors = []
    for line_number, line in enumerate(block_content.splitlines(), start=1):
        clean = strip_comment(line).strip()
        if not clean:
            continue
        fields = clean.split()
        projector = {"line": line_number, "raw": clean}
        if len(fields) != 5:
            projector["error"] = "expected 5 fields: species n l zeta U"
            projectors.append(projector)
            continue
        try:
            projector.update({
                "species": int(fields[0]),
                "n": int(fields[1]),
                "l": int(fields[2]),
                "zeta": int(fields[3]),
                "U": fortran_float(fields[4]),
            })
        except ValueError:
            projector["error"] = "species, n, l and zeta must be integers and U must be numeric"
        projectors.append(projector)
    return projectors


def _extract_blocks(text):
    """Return FDF blocks and the input text outside them.

    A line-oriented scan is preferable to a regular expression here because
    CONQUEST ignores directives after ``!``, ``#`` or ``;``.  In particular,
    ``# %block DFTplusU`` must not silently enable a commented example.
    """
    blocks = {}
    seen = set()
    outside = []
    block_name = None
    block_lines = []

    for line in text.splitlines():
        directive = strip_comment(line).strip()
        if block_name is None:
            match = re.match(r'^%block\s+(\S+)\s*$', directive, re.IGNORECASE)
            if match:
                block_name = match.group(1)
                block_lines = []
            else:
                outside.append(line)
            continue

        if re.match(r'^%endblock(?:\s+\S+)?\s*$', directive, re.IGNORECASE):
            # Of a repeated block CONQUEST takes the first, however it is spelled.
            if packed_keyword(block_name) not in seen:
                seen.add(packed_keyword(block_name))
                blocks[block_name] = '\n'.join(block_lines).strip()
            block_name = None
            block_lines = []
        else:
            block_lines.append(line)

    # Match the old parser's behavior for an unterminated block: do not expose
    # it as valid input and do not parse its body as scalar keywords.
    return blocks, '\n'.join(outside)


def parse_conquest_input(filepath):
    """Parses Conquest_input and returns its settings as a :class:`ConquestInput`.

    Keys keep the spelling of the file and are looked up as CONQUEST looks
    them up, whatever their case and punctuation.
    """
    data = ConquestInput()
    if not os.path.exists(filepath):
        return data

    text = read_text(filepath)

    # Block names may be dotted CONQUEST keywords (Diag.KpointLines,
    # cDFT.AtomGroups, ...) as well as bare species labels.
    blocks, text_no_blocks = _extract_blocks(text)

    for line in text_no_blocks.split('\n'):
        line = strip_comment(line).strip()
        if not line:
            continue

        spans = fdf_tokens(line)
        if not spans:
            continue
        keyword = line[spans[0][0]:spans[0][1] + 1]
        # The value is what fdf_string returns: from the second token to the
        # end of the last, quotes and '=' left out.
        value = line[spans[1][0]:spans[-1][1] + 1] if len(spans) > 1 else ''
        # CONQUEST also reads a keyword without its dot ('iocoordinates').
        if ('.' in keyword or keyword == 'fdf-debug'
                or packed_keyword(keyword) in documented_spellings()):
            # Of a repeated keyword, CONQUEST takes the first (fdf_locate).
            data.setdefault(keyword, value)

    # Process ChemicalSpeciesLabel first.  Species blocks are allowed to occur
    # before it in the file, and DFTplusU/pDOS blocks must not be mistaken for
    # species merely because their names are not dotted.
    species_labels = set()
    chemical_species_name = next(
        (name for name in blocks if packed_keyword(name) == "chemicalspecieslabel"), None)
    if chemical_species_name is not None:
        block_content = blocks[chemical_species_name]
        for line in block_content.split('\n'):
            line = strip_comment(line).strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3:
                species_idx = parts[0]
                atomic_mass = parts[1]
                label = parts[2]
                species_labels.add(label)

                # CONQUEST reads a fourth field, the ion file, only with
                # General.PAOFromFiles T, and <label>.ion otherwise
                # (initial_read_module.f90, pseudo_tm_info.f90).
                from_files = read_flag(data, 'General.PAOFromFiles', False)
                ion_file = parts[3] if from_files and len(parts) >= 4 else f"{label}.ion"

                data[f"ChemicalSpecies.{label}.label_index"] = species_idx
                data[f"ChemicalSpecies.{label}.atomic_mass"] = atomic_mass
                data[f"ChemicalSpecies.{label}.ion_file"] = ion_file

    known_blocks_packed = {packed_keyword(name) for name in BLOCK_KEYWORDS}
    species_labels_lower = {name.lower(): name for name in species_labels}

    # Process properties embedded within individual blocks.
    for block_name, block_content in blocks.items():
        if packed_keyword(block_name) == "chemicalspecieslabel":
            continue
        if packed_keyword(block_name) == "dftplusu":
            for row_index, projector in enumerate(
                    parse_dft_plus_u_block(block_content), start=1):
                prefix = f"DFTplusU.{row_index}"
                for field in ("species", "n", "l", "zeta", "U", "error"):
                    if field in projector:
                        data[f"{prefix}.{field}"] = projector[field]
        elif packed_keyword(block_name) in known_blocks_packed:
            # Other well-known blocks are preserved below in raw form.  Their
            # numeric rows are not Atom.* properties.
            continue
        elif block_name.lower() in species_labels_lower:
            # Extract atomic mass, label, etc for each species
            species_name = species_labels_lower[block_name.lower()]
            seen = set()
            for line in block_content.split('\n'):
                line = strip_comment(line).strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    # Strip the 'Atom.' prefix from the parameter name if present for cleaner display
                    # In the documented spelling, since CONQUEST ignores case and
                    # punctuation here too, and of a repeated one the first counts.
                    packed = re.sub('^atom', '', packed_keyword(parts[0]))
                    param_name = re.sub(r'(?i)^atom[._-]+', '', documented_spellings().get(
                        'atom' + packed, parts[0]))
                    if packed not in seen:
                        seen.add(packed)
                        data[f"ChemicalSpecies.{species_name}.{param_name}"] = " ".join(parts[1:])

    # Also save the raw block texts so combine_data can parse them if needed
    for k, v in blocks.items():
        data[f"%block {k}"] = v

    return data
