"""Run the final scaled_n10-aligned AS/Cold/Warm path stage (Test3).

When imported by run_as_scaled_n10_rerun.py, this module re-exports the
unchanged path implementation from as_path_core.py.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from as_path_core import *


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new or existing AS output directory")
    parser.add_argument("--synthetic-reference", type=Path, required=True,
                        help="completed Synthetic output used for data-byte alignment")
    parser.add_argument("--resume", action="store_true",
                        help="resume a stopped aligned queue with the reporting-only guard")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    script_dir = ROOT / "scripts"
    if args.resume:
        runner = script_dir / "run_as_scaled_n10_report_resume.py"
        extra = ["--resume"]
    else:
        runner = script_dir / "run_as_scaled_n10_rerun.py"
        extra = []
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), str(script_dir), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(runner), "--out", str(out),
               "--synthetic-reference", str(args.synthetic_reference.resolve()), *extra]
    return subprocess.run(command, cwd=ROOT, env=env).returncode

if __name__ == "__main__":
    raise SystemExit(main())
