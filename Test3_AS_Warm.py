"""Run AS/Cold/Warm with the unified ALM preparation and 350-iteration cap."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new or existing AS output directory")
    parser.add_argument("--suite", choices=("synthetic", "real"), default="synthetic",
                        help="Synthetic paths, or the LiverC/BreastC real-data paths")
    parser.add_argument("--synthetic-reference", type=Path,
                        help="completed Synthetic output used for data-byte alignment")
    parser.add_argument("--real-reference", type=Path,
                        help="completed Test2 directory with cached LiverC/BreastC X/y")
    parser.add_argument("--resume", action="store_true",
                        help="resume complete seed checkpoints with the same frozen configuration")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    script_dir = ROOT / "scripts"
    if args.threads != 8:
        parser.error("the frozen experiment protocol uses exactly 8 threads")
    if args.suite == "synthetic" and not args.synthetic_reference:
        parser.error("--synthetic-reference is required for the synthetic suite")
    if args.suite == "real" and not args.real_reference:
        parser.error("--real-reference is required for the real suite")
    runner = script_dir / "as_path" / (
        "run_as_unified.py" if args.suite == "synthetic" else "as_real_unified_rerun.py")
    extra = ["--resume"] if args.resume else []
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    ref_flag = "--synthetic-reference" if args.suite == "synthetic" else "--real-reference"
    reference = args.synthetic_reference if args.suite == "synthetic" else args.real_reference
    command = [sys.executable, "-B", "-u", str(runner), "--out", str(out),
               ref_flag, str(reference.resolve()), *extra]
    return subprocess.run(command, cwd=ROOT, env=env).returncode

if __name__ == "__main__":
    raise SystemExit(main())
