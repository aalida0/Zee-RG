"""Archive-reproduction mode (first release): the archived campaign (prod1), its start points and chain records were produced with the printed-HG charged-charged T term and the inputs of the first release;
the V13 referee report showed that term to be wrong.  These tests reproduce those archived objects and therefore set ZEE_STU_LEGACY_HG=1 and the first-release inputs.  They are collected only with
ZEE_ARCHIVE_TESTS=1 and run in their own pytest process (scripts/reproduce.sh); nothing here is used by the release code."""
import os, pytest
if os.environ.get('ZEE_ARCHIVE_TESTS') != '1':
    collect_ignore_glob = ['test_*.py']
else:
    os.environ['ZEE_STU_LEGACY_HG'] = '1'; os.environ['ZEE_INPUTS'] = 'modern'   # first-release inputs (rounded z, DESI-2024, frozen oblique fit)
