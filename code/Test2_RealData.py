"""Run the final real-data ALM/ADMM comparison (Test2)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
from experiment_protocol import THREADS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; existing results are never overwritten")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory containing the real-data files listed in data/README.txt")
    parser.add_argument("--threads", type=int, default=THREADS)
    args = parser.parse_args()
    if args.threads != THREADS:
        parser.error("the frozen experiment protocol uses exactly 8 threads")
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               RIPALMSSN_DATA_ROOT=str(args.data_root.resolve()),
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    script_dir = ROOT / "scripts" / "real"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(script_dir / "run_target_real_comparison.py"),
               "--out", str(args.out.resolve())]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
