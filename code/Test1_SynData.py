"""Start the formal Synthetic ALM/ADMM comparison.

This launcher keeps the public Test1 name while delegating all
scientific logic and checkpointing to the synthetic runner.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import experiment_protocol as protocol


ROOT = Path(__file__).resolve().parent


# This is the frozen protocol.  Keeping it beside the
# public synthetic entrypoint makes the experiment self-contained: the
# runner, workers, and a recorded output all use the same object.
FORMAL_PROTOCOL = {
    "data_family": "scaled_common_class_conditional_gaussian",
    "support_size_rule": protocol.SYNTHETIC_SUPPORT_RULE,
    "signal_energy": protocol.SYNTHETIC_SIGNAL_ENERGY,
    "sparsity": protocol.SYNTHETIC_EXACT_ZERO_RATE,
    "risks": dict(protocol.RISKS),
    "losses": list(protocol.LOSSES),
    "eta_by_loss": dict(protocol.FORMAL_ETA_BY_LOSS),
    "lambda_basis": protocol.LAMBDA_BASIS,
    "objective_scale": protocol.OBJECTIVE_SCALE,
    "cases": list(protocol.SYNTHETIC_CASES),
    "seeds": list(protocol.SYNTHETIC_SEEDS),
    "n_rule": "250*case",
    "d_rule": "5000*case",
    "alm_max_iter": protocol.SYNTHETIC_ALM_MAX_ITER,
    "admm_max_iter": protocol.ADMM_MAX_ITER,
    "tol": protocol.TOL,
    "objtol": protocol.OBJ_TOL,
    "threads": protocol.THREADS,
    "timeout_seconds": protocol.RUN_TIMEOUT_SECONDS,
    "fixed_penalty_schedule": protocol.USE_FIXED_PENALTY_SCHEDULE,
    "expected_fits": protocol.SYNTHETIC_EXPECTED_FITS,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="new output directory; existing results are never overwritten")
    parser.add_argument("--seeds", type=int, nargs="+", choices=protocol.SYNTHETIC_SEEDS,
                        default=protocol.SYNTHETIC_SEEDS,
                        help="optional subset of the registered synthetic seeds")
    parser.add_argument("--threads", type=int, default=protocol.THREADS)
    args = parser.parse_args()
    if args.threads != FORMAL_PROTOCOL["threads"]:
        parser.error("the frozen experiment protocol uses exactly 8 threads")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")
    script_dir = ROOT / "scripts" / "synthetic"
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    command = [sys.executable, "-B", "-u", str(script_dir / "synthetic_runner.py"),
               "--out", str(args.out.resolve()), "--seeds", *map(str, args.seeds)]
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
