"""Run the three manuscript stages serially into one new result directory.

The stages are deliberately sequential so timing comparisons are not affected
by cross-stage CPU contention. Each underlying runner writes per-task results
before moving to the next task and refuses to overwrite a nonempty output.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True,
                        help="new parent directory for synthetic, real and AS outputs")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="directory containing the five real-data inputs")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    out = args.out_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    stages = [
        ("Test1_SynData.py", out / "synthetic", []),
        ("Test2_RealData.py", out / "real",
         ["--data-root", str(args.data_root.resolve())]),
        ("Test3_AS_Warm.py", out / "as",
         ["--synthetic-reference", str((out / "synthetic").resolve())]),
    ]
    manifest = dict(schema="ripALMSSN_final_three_stage_v1",
                    created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                    threads=args.threads, serial=True,
                    synthetic_protocol="scaled_n10_q085_esrm1_ext2",
                    real_protocol="original_real_data_q085_esrm1_ext2",
                    as_protocol="scaled_n10_solution_path_aligned_q085_esrm1_ext2",
                    stages=[name for name, _, _ in stages])
    write_json(out / "run_manifest.json", manifest)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               RIPALMSSN_DATA_ROOT=str(args.data_root.resolve()),
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), NUMEXPR_NUM_THREADS=str(args.threads))
    for name, stage_out, extra in stages:
        command = [sys.executable, "-B", "-u", str(ROOT / name),
                   "--out", str(stage_out), "--threads", str(args.threads), *extra]
        write_json(out / "stage_status.json", dict(
            status="running", current=name, command=command,
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S")))
        log_path = out / (stage_out.name + ".controller.log")
        with log_path.open("a", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
        write_json(out / (stage_out.name + ".stage.json"), dict(
            stage=name, command=command, returncode=completed.returncode,
            finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
        if completed.returncode:
            write_json(out / "stage_status.json", dict(
                status="failed", failed_stage=name,
                returncode=completed.returncode))
            return completed.returncode
        write_json(out / "stage_status.json", dict(
            status="completed", completed=name,
            updated_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    write_json(out / "completion.json", dict(
        status="finished", stages=[name for name, _, _ in stages],
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
