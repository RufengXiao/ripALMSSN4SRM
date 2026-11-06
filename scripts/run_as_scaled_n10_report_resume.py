"""Resume aligned AS with the existing empty-feature final-report guard.

The archived runner and solver sources stay unchanged. Record an explicit
manifest revision before enabling the one-expression, reporting-only guard
for all AS/Cold/Warm solves. Preserve completed results and failed attempts.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import time

import run_as_scaled_n10_rerun as base


ORIGINAL_SOURCES = base.sources
EXTRA_SOURCES = ("scripts/" + Path(__file__).name, "alm_empty_feature_report_guard.py")


def sources():
    result = ORIGINAL_SOURCES()
    result.update({name: base.digest(base.ROOT / name) for name in EXTRA_SOURCES})
    return result


def prepare_guard(install=False):
    import DPALM_solver
    import alm_empty_feature_report_guard as reporting
    guarded, metadata = reporting.guarded_method(DPALM_solver.ripALMSSN.ripALM)
    if install:
        DPALM_solver.ripALMSSN.ripALM = guarded
    return metadata


def assert_worker_stopped(directory):
    process_path = directory / "process.json"
    if not process_path.exists():
        return
    pid = base.read_json(process_path)["pid"]
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return
    raise RuntimeError(f"recorded worker PID {pid} still exists; inspect before resuming")


def revise_manifest(out):
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = out / "config.json"
        config = base.read_json(config_path)
        expected = sources()
        if config["source_manifest"] == expected:
            if config.get("reporting_guard_revision", {}).get("guard") != prepare_guard():
                raise RuntimeError("guard metadata differs from the recorded revision")
            return
        if config["source_manifest"] != ORIGINAL_SOURCES():
            raise RuntimeError("original archived sources changed; refusing manifest revision")
        completed, incomplete = [], []
        for task in base.tasks(out):
            directory = out / "runs" / task["id"]
            if not directory.exists():
                continue
            result = directory / "result.json"
            if result.exists() and base.read_json(result)["status"] == "finished":
                completed.append(dict(task=task["id"], result_json_sha256=base.digest(result),
                                      result_pickle_sha256=base.digest(directory / "result.pkl")))
            else:
                assert_worker_stopped(directory)
                incomplete.append(directory)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        provenance = out / "provenance" / ("empty_feature_report_guard_" + stamp)
        provenance.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(config_path, provenance / "config.before.json")
        archived = []
        for directory in incomplete:
            destination = out / "failed_attempts" / (directory.name + "_" + stamp)
            destination.parent.mkdir(parents=True, exist_ok=True)
            directory.rename(destination)
            archived.append(str(destination.relative_to(out)))
        revision = dict(
            revised_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            reason="empty restricted feature set caused division by zero in final nnz percentage print",
            entrypoint=Path(__file__).name, guard=prepare_guard(),
            unchanged_scientific_sources=ORIGINAL_SOURCES(),
            scientific_configuration_unchanged=True,
            retained_completed_results=completed, archived_incomplete_attempts=archived,
            old_config=str((provenance / "config.before.json").relative_to(out)),
        )
        base.write_json(provenance / "revision.json", revision)
        config["source_manifest"] = expected
        config["reporting_guard_revision"] = revision
        base.write_json(config_path, config)
        print("AS_REPORT_GUARD_REVISION", len(completed), "completed results retained;",
              len(archived), "incomplete attempts archived", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--resume", action="store_true")
    args, _ = parser.parse_known_args()
    if args.worker:
        prepare_guard(install=True)
    elif args.out and args.resume:
        revise_manifest(args.out.resolve())
    else:
        raise RuntimeError("this entrypoint requires an existing --out and --resume")
    base.sources = sources
    # The original controller derives its child entrypoint from this variable.
    # ROOT and SOURCE_FILES retain their original definitions and fingerprints.
    base.__file__ = str(Path(__file__).resolve())
    base.main()


if __name__ == "__main__":
    main()
