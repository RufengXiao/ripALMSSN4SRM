"""Start the final scaled_n10-aligned AS/Cold/Warm path stage (Test3).

When imported by run_as_scaled_n10_rerun.py, this module re-exports the
unchanged path implementation from as_path_core.py.
"""
from __future__ import annotations

from as_path_core import *


if __name__ == "__main__":
    from Test3_RunAS import main
    raise SystemExit(main())
