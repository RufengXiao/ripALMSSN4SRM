"""Start the formal Synthetic ALM/ADMM comparison.

This launcher keeps the manuscript-facing Test1 name while delegating all
scientific logic and checkpointing to run_formal_scaled_n10.py.
"""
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
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    protocol = ROOT / "protocols" / "synthetic_scaled_n10_protocol.json"
    backend = ROOT / "backend" / "backend_manifest.json"
    script_dir = ROOT / "scripts"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), str(script_dir), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(script_dir / "run_formal_scaled_n10.py"),
               "--out", str(args.out.resolve()), "--protocol", str(protocol),
               "--backend-manifest", str(backend)]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
