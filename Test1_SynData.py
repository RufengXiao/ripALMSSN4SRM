"""Start the formal Synthetic ALM/ADMM comparison.

This launcher keeps the manuscript-facing Test1 name while delegating all
scientific logic and checkpointing to the synthetic runner.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


# This is the manuscript-facing frozen protocol.  Keeping it beside the
# public synthetic entrypoint makes the experiment self-contained: the
# runner, workers, and a recorded output all use the same object.
FORMAL_PROTOCOL = {
    "data_family": "scaled_common_class_conditional_gaussian",
    "support_size_rule": "min(d,max(20,floor(n/10)))",
    "signal_energy": 20.0,
    "sparsity": 0.7,
    "risks": {
        "superquantile": 0.85,
        "esrm": 1.0,
        "extremile": 2.0,
    },
    "losses": [
        "binary_cross_entropy",
        "smoothed_hinge",
        "hinge",
    ],
    "eta_by_loss": {
        "binary_cross_entropy": 0.03,
        "smoothed_hinge": 0.03,
        "hinge": 0.1,
    },
    "cases": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "seeds": [217, 42, 2017, 2021, 2024],
    "n_rule": "250*case",
    "d_rule": "5000*case",
    "alm_max_iter": 350,
    "admm_max_iter": 30000,
    "tol": 1e-5,
    "objtol": 1e-7,
    "threads": 8,
    "expected_fits": 810,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; existing results are never overwritten")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads != FORMAL_PROTOCOL["threads"]:
        parser.error("the frozen experiment protocol uses exactly 8 threads")
    script_dir = ROOT / "scripts" / "synthetic"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(script_dir / "synthetic_runner.py"),
               "--out", str(args.out.resolve())]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
