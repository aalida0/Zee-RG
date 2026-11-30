import os, sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gate2"))
from scan_order import ordering, check_order


def test_ordering_defaults_and_environment(monkeypatch):
    monkeypatch.delenv("ORD",raising=False)
    assert ordering()=="NO"
    monkeypatch.setenv("ORD","IO")
    assert ordering()=="IO" and ordering("NO")=="NO"
    with pytest.raises(ValueError): ordering("bad")


def test_ordering_mismatch_fails_closed():
    check_order({"ordering":"IO"},"IO")
    with pytest.raises(ValueError): check_order({"ordering":"NO"},"IO")
    with pytest.raises(ValueError): check_order({},"NO")
