"""Load the released BCE-safeguarded PAVA extension."""
from __future__ import annotations

import importlib.util
from pathlib import Path


def load():
    root = Path(__file__).resolve().parents[2]
    library = root / "backend" / "pava_safeguarded_pilot.so"
    spec = importlib.util.spec_from_file_location("pava_safeguarded_pilot", str(library))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
