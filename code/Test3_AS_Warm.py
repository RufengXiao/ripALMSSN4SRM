"""Run AS/Cold/Warm with the unified ALM preparation and 350-iteration cap.

Synthetic AS generates its own training data; a Test1 reference is optional.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from experiment_protocol import AS_SYNTHETIC_SEEDS, THREADS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new or existing AS output directory")
    parser.add_argument("--suite", choices=("synthetic", "real"), default="synthetic",
                        help="Synthetic paths, or the LiverC/BreastC real-data paths")
    parser.add_argument("--synthetic-reference", type=Path,
                        help="optional complete Test1 output for protocol alignment auditing")
    parser.add_argument("--real-reference", type=Path,
                        help="completed Test2 directory with cached LiverC/BreastC X/y")
    parser.add_argument("--resume", action="store_true",
                        help="resume complete seed checkpoints with the same frozen configuration")
    parser.add_argument("--threads", type=int, default=THREADS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=AS_SYNTHETIC_SEEDS,
                        default=AS_SYNTHETIC_SEEDS, help="synthetic AS seed subset")
    args = parser.parse_args()
    out = args.out.resolve()
    script_dir = ROOT / "scripts"
    if args.threads != THREADS:
        parser.error("the frozen experiment protocol uses exactly 8 threads")
    if args.suite == "real" and not args.real_reference:
        parser.error("--real-reference is required for the real suite")
    runner = script_dir / "as_path" / (
        "run_as_unified.py" if args.suite == "synthetic" else "as_real_unified_rerun.py")
    extra = ["--resume"] if args.resume else []
    if args.suite == "synthetic":
        extra += ["--seeds", *map(str, args.seeds)]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(runner), "--out", str(out)]
    if args.suite == "synthetic":
        if args.synthetic_reference:
            command += ["--synthetic-reference", str(args.synthetic_reference.resolve())]
    else:
        command += ["--real-reference", str(args.real_reference.resolve())]
    command += extra
    return subprocess.run(command, cwd=ROOT, env=env).returncode

if __name__ == "__main__":
    raise SystemExit(main())
