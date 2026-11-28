"""Release configuration (V14 freeze): the tests run with ZEE_INPUTS=modern2026 and the general charged-charged T term (legacy T OFF); this file sets nothing legacy.
Tests that reproduce the archived first-release objects (campaign archive prod1, its start points, the first-release benchmark records) need the printed-HG T term and live in
tests/legacy_archive/, which has its own conftest and is collected only with  ZEE_ARCHIVE_TESTS=1 pytest tests/legacy_archive  (separate process; see scripts/reproduce.sh)."""
import os
if os.environ.get('ZEE_ARCHIVE_TESTS') != '1':
    os.environ.setdefault('ZEE_INPUTS', 'modern2026')
if os.environ.get('ZEE_ARCHIVE_TESTS') != '1':
    collect_ignore_glob = ['legacy_archive/*']
else:   # archive mode: only the archive tests
    collect_ignore_glob = ['test_*.py']
