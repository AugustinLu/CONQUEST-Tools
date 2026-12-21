import os

import pytest


@pytest.fixture
def conquest_factory():
    """Calculators that run CONQUEST, for tests that need the executable.

    They run it only with ``CONQUEST_TOOLS_RUN_ENGINE=1``: a test suite must
    not start a calculation because the machine happens to be set up for one.
    Uses the ``[conquest]`` section of the ASE configuration file
    (``command``, ``pseudo_path``).
    """
    if os.environ.get('CONQUEST_TOOLS_RUN_ENGINE') != '1':
        pytest.skip('runs CONQUEST: set CONQUEST_TOOLS_RUN_ENGINE=1')

    from ase.config import cfg

    from conquest_tools import Conquest

    if 'conquest' not in cfg.parser:
        # Asked for and not possible: a skip would look like a success.
        pytest.fail('CONQUEST_TOOLS_RUN_ENGINE=1 needs a [conquest] section in the '
                    'ASE configuration')

    class Factory:
        def calc(self, **kwargs):
            return Conquest(**kwargs)

    return Factory()
