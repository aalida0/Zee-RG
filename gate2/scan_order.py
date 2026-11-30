"""Mass ordering is a run-level configuration, not a chain coordinate."""
import os


def ordering(value=None):
    value = os.environ.get("ORD", "NO") if value is None else value
    if value not in ("NO", "IO"):
        raise ValueError("Mass ordering must be NO or IO")
    return value


def check_order(record, expected):
    if record.get("ordering") != ordering(expected):
        raise ValueError("Missing or mismatched mass ordering in run record")
