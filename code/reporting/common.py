"""Small dependency-free helpers shared by the formal report scripts."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def number(value, *, allow_blank=False):
    if value is None or value == "":
        if allow_blank:
            return None
        raise ValueError("blank numeric field")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite numeric field")
    return result


def integer(value, *, allow_blank=False):
    result = number(value, allow_blank=allow_blank)
    if result is None:
        return None
    if result != int(result):
        raise ValueError("nonintegral count")
    return int(result)


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def close(a, b, tol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def script_path(path):
    return Path(path).resolve()

