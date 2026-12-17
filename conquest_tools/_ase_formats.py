"""File formats that CONQUEST-tools adds to ``ase.io.read`` and ``write``.

ASE loads these through the ``ase.ioformats`` entry points declared in
pyproject.toml. The readers and writers are in
:mod:`conquest_tools.io.ase_io` and are importable from :mod:`conquest_tools.io`.
"""

from ase.utils.plugins import ExternalIOFormat

conquest = ExternalIOFormat(
    desc='CONQUEST structure file',
    code='1F',
    module='conquest_tools.io',
)
conquest_input = ExternalIOFormat(
    desc='CONQUEST input file',
    code='1F',
    module='conquest_tools.io',
    glob='*Conquest_input*',
)
conquest_out = ExternalIOFormat(
    desc='CONQUEST output file',
    code='1F',
    module='conquest_tools.io',
    glob=['*Conquest_out*', '*Conquest_out_ase*'],
)
