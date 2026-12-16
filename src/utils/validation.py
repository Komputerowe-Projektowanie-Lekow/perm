"""Checks of everything that can be known before the slow work starts: the input file, the output location, writable directories.

Nothing in this package catches an exception. A condition that can be checked is checked here, and the caller exits with the returned
one-line message; anything else (a bug, a network failure during the first download) is allowed to fail loudly.
"""
import csv, io, os
from pathlib import Path
import pandas as pd


def can_write(path):
    """True if `path` exists and is writable (a directory also has to be enterable), or can be created below an existing writable directory."""
    p = Path(path)
    if p.exists():
        return os.access(p, os.W_OK) and (not p.is_dir() or os.access(p, os.X_OK))
    a = p.parent
    while not a.exists():
        a = a.parent
    return a.is_dir() and os.access(a, os.W_OK | os.X_OK)


def parse_input(path):
    """CSV with a 'smiles' column and an optional 'id' column -> (table, None), or (None, message) if the file cannot be used.

    UTF-8 (a BOM, e.g. from Excel, is accepted); header names are matched case-insensitively; blank lines are skipped; every value stays text (an id
    "007" stays "007"); an empty or missing SMILES cell becomes "" (status invalid_smiles); fields beyond the header are ignored."""
    p = Path(path)
    if not p.exists():
        return None, f"{path}: no such file"
    if not p.is_file():
        return None, f"{path}: not a regular file"
    if not os.access(p, os.R_OK):
        return None, f"{path}: not readable"
    data = p.read_bytes()
    if not data.strip():
        return None, f"{path}: the input file is empty"
    text = data.decode("utf-8-sig", errors="replace")
    if "\ufffd" in text:
        return None, f"{path}: not valid UTF-8 text (save the CSV as UTF-8)"
    csv.field_size_limit(max(len(text) + 1, csv.field_size_limit()))   # a field can never be longer than the file: the reader cannot hit the limit
    rows = [r for r in csv.reader(io.StringIO(text, newline="")) if r]
    header = [c.strip().lower() for c in rows[0]]
    if "smiles" not in header:
        return None, f"{path}: input CSV needs a 'smiles' column (optional 'id'); found {rows[0]}"
    cell = lambda r, i: r[i] if i < len(r) else ""
    si = header.index("smiles"); table = pd.DataFrame({"smiles": [cell(r, si) for r in rows[1:]]})
    if "id" in header:
        ii = header.index("id"); table["id"] = [cell(r, ii) for r in rows[1:]]
    return table, None


def read_input(path):
    """parse_input for library use: the table, or ValueError with the message."""
    table, problem = parse_input(path)
    if problem:
        raise ValueError(problem)
    return table


def output_problem(path):
    """Message if `path` (and its <path>.meta.json) cannot be written, else None."""
    for p in (Path(path), Path(str(path) + ".meta.json")):
        if p.is_dir():
            return f"{p}: is a directory"
        if not can_write(p):
            return f"{p}: cannot be written (no permission, or a parent that is not a directory)"
    return None
