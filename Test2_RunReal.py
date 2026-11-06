"""Start the formal real-data ALM/ADMM comparison under the Test2 stage."""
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
                        help="new output directory; existing results are never overwritten")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory containing data/Liver_GSE50579.csv etc.")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               RIPALMSSN_DATA_ROOT=str(args.data_root.resolve()),
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    command = [sys.executable, "-B", "-u", str(ROOT / "run_target_real_comparison.py"),
               "--out", str(args.out.resolve()), "--backend-manifest",
               str(ROOT / "backend" / "backend_manifest.json")]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
