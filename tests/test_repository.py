"""What is in the repository: links that resolve, nothing personal."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / name for name in ('README.rst', 'CHANGELOG.rst', 'AGENTS.md')]
PAGES += sorted((ROOT / 'docs').rglob('*.rst')) + sorted((ROOT / 'docs').rglob('*.md'))
PAGES += [ROOT / 'examples' / 'README.md']

LINKS = re.compile(r'`[^`]*<([^`>]+)>`_'                          # reStructuredText link
                   r'|^\s*\.\. (?:image|figure):: (\S+)'          # its pictures
                   r'|\]\(([^)\s]+)\)', re.MULTILINE)             # Markdown link

# PyPI shows README.rst too, where only full addresses work.
PUBLIC = re.compile(r'https://(?:github\.com/AugustinLu/CONQUEST-Tools/(?:blob|tree)'
                    r'|raw\.githubusercontent\.com/AugustinLu/CONQUEST-Tools)/main/')

PERSONAL = {
    'a home directory': re.compile(r'/(?:Users|home)/(?!runner\b)[A-Za-z0-9][\w.-]*/'
                                   r'|\b[A-Za-z]:\\Users\\(?!runneradmin\b)\w'),
    'an e-mail address': re.compile(r'\b[\w.+-]+@[\w-]+\.(?:[\w-]+\.)*[A-Za-z]{2,}\b'),
    'an attachment of a private issue': re.compile(r'github\.com/user-' + 'attachments'),
    'a credential': re.compile(r'\b(?:gh[pousr]_|github_pat_|sk-|AKIA)[A-Za-z0-9_-]{16,}'
                               r'|-----BEGIN [A-Z ]*PRIVATE KEY'),
}


def tracked_files():
    try:
        listing = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True,
                                 capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('not a git checkout')
    return [ROOT / name for name in listing.split('\0') if name and (ROOT / name).is_file()]


@pytest.mark.parametrize('page', PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_local_links_resolve(page):
    links = [''.join(match) for match in LINKS.findall(page.read_text(encoding='utf-8'))]
    local = [link.split('#')[0] for link in links if '://' not in link and not link.startswith('#')]
    assert [link for link in local if not (page.parent / unquote(link)).exists()] == []
    public = [PUBLIC.sub('', link).split('#')[0] for link in links if PUBLIC.match(link)]
    assert [link for link in public if not (ROOT / unquote(link)).exists()] == []


def test_the_readme_works_on_pypi():
    """Its picture and seven of its links pointed into the repository."""
    links = [''.join(match) for match in LINKS.findall((ROOT / 'README.rst').read_text(encoding='utf-8'))]
    assert len([link for link in links if PUBLIC.match(link)]) >= 8
    assert [link for link in links if '://' not in link] == []


def personal_information(text):
    """Line and kind of each match, not the match: the log of CI is public."""
    return [f'line {text.count(chr(10), 0, match.start()) + 1}: {what}'
            for what, pattern in PERSONAL.items() for match in pattern.finditer(text)]


def test_a_credential_is_reported_without_its_value():
    secret = 'gh' + 'p_' + 'x' * 30
    assert personal_information(f'first line\ntoken = {secret}\n') == ['line 2: a credential']


def test_home_directories_of_every_system_are_recognised():
    for start in ('/Us' + 'ers/', '/ho' + 'me/', 'C:\\Us' + 'ers\\'):
        assert personal_information(start + 'someone/file') == ['line 1: a home directory']


def test_no_personal_information_in_the_text_files():
    found = []
    for path in tracked_files():
        if path.suffix == '.png':
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        found += [f'{path.relative_to(ROOT)}, {what}' for what in personal_information(text)]
    assert found == []


def test_pictures_carry_no_metadata():
    """Screenshots may hold the author, the machine or the date in text chunks."""
    for path in tracked_files():
        if path.suffix == '.png':
            data = path.read_bytes()
            assert not [chunk for chunk in (b'tEXt', b'iTXt', b'zTXt', b'eXIf', b'tIME')
                        if chunk in data], path.name
