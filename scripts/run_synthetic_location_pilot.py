"""Independent sparse Gaussian-location pilot; no solver/legacy edits.

Both predeclared strengths are retained: mu=1 primary, mu=.5 sensitivity.
All design/regularization decisions use validation risk, never method speed.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from run_synthetic_design_pilot import (
    LOSSES, WEIGHTS, aggregate, choose_candidates, configure_numeric,
    read_json, run_task, source_hashes, write_json,
)


def generate_location_data(n_train, n_validation, d, seed, *, mu=1., support_size=20, sparsity=.7):
    """Masked N(y*mu*sign_j,1) on S, masked N(0,1) off S.

    Independent RNGs isolate support, training and validation. No transform
    uses validation. True coefficients denote a discriminating DIRECTION,
    not exact logistic coefficients after row normalization.
    """
    if (n_train < 1 or n_validation < 0 or d < 1 or not 0 < support_size <= d
            or not 0 <= sparsity < 1 or not math.isfinite(mu) or mu <= 0):
        raise ValueError("invalid data geometry")
    streams = np.random.SeedSequence(seed).spawn(3)
    support_rng, train_rng, validation_rng = [np.random.default_rng(s) for s in streams]
    support = support_rng.choice(d, support_size, replace=False)
    signs = support_rng.choice(np.array([-1., 1.]), support_size)

    def sample(rng, n):
        labels = rng.choice(np.array([-1., 1.], dtype=np.float32), n)
        features = rng.standard_normal((n, d), dtype=np.float32)
        features[:, support] += labels[:, None] * (mu * signs.astype(np.float32))[None, :]
        features *= rng.random((n, d), dtype=np.float32) >= sparsity
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1.
        features /= norms
        return features.astype(np.float64), labels.astype(np.float64)

    X, y = sample(train_rng, n_train)
    V, v = sample(validation_rng, n_validation)
    direction = signs * math.sqrt(d / support_size)
    meta = dict(seed=seed, mu=mu, sparsity=sparsity, support_size=support_size,
                support_indices=support.tolist(),
                true_coefficients={str(int(j)): float(b) for j, b in zip(support, direction)},
                family="sparse_gaussian_location", label_rule="balanced-prior class labels then conditional Gaussian features",
                true_coefficients_meaning="known discriminating direction; not exact logistic coefficients after row normalization")
    return X, V, y, v, meta


def prepare_location_data(out, case, seed, config):
    import torch
    from src.util.data_loader import calculate_l1_reg_max

    data = out / "data" / f"case{case}_seed{seed}"
    if (data / "metadata.json").exists():
        return data
    n, d = 250 * case, 5000 * case
    X, V, y, v, meta = generate_location_data(
        n, config["n_validation"], d, seed, mu=config["mu"],
        support_size=config["support_size"], sparsity=config["sparsity"])
    T, labels = torch.from_numpy(X), torch.from_numpy(y)
    support = meta["support_indices"]
    beta = np.array([meta["true_coefficients"][str(j)] for j in support])
    meta.update(case=case, n=n, d=d, n_validation=len(v), evaluation_split="validation",
                test_generated=False, lambda_ref_hinge=float((T.T @ labels).abs().max()),
                legacy_upper_hinge={w: float(calculate_l1_reg_max(T, labels, w, arg, "hinge")) for w, arg in WEIGHTS},
                no_signal_train_rows=int((X[:, support] == 0).all(axis=1).sum()),
                no_signal_validation_rows=int((V[:, support] == 0).all(axis=1).sum()),
                oracle_train_accuracy=float(np.mean((X[:, support] @ beta >= 0) == (y > 0))),
                oracle_validation_accuracy=float(np.mean((V[:, support] @ beta >= 0) == (v > 0))),
                zero_fraction_train=float(np.mean(X == 0)),
                label_positive_train=float(np.mean(y > 0)), label_positive_validation=float(np.mean(v > 0)))
    data.mkdir(parents=True, exist_ok=True)
    for name, array in (("X", X), ("V", V), ("y", y), ("v", v)):
        np.save(str(data / (name + ".npy")), array, allow_pickle=False)
        meta[name + "_sha256"] = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    write_json(data / "metadata.json", meta)
    print("LOCATION_DATA", case, seed, config["mu"], "oracle_val", meta["oracle_validation_accuracy"], flush=True)
    return data


def task_for(out, config, stage, case, seed, loss, weight, arg, eta, method="ALM"):
    data = prepare_location_data(out, case, seed, config)
    return dict(id=f"{stage}_case{case}_seed{seed}_{weight}_{loss}_{method}_eta{eta:g}",
                out=str(out), data_dir=str(data), stage=stage, case=case, seed=seed,
                loss=loss, weight_function=weight, weight_arg=arg, eta=eta, method=method)


def run_family(out, args, mu):
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(cases=[1], losses=list(LOSSES), etas=[.3, .1, .03],
                  screen_seed=111, confirmation_seed=222, support_size=20, sparsity=.7,
                  n_validation=1000, threads=2, screen_timeout=240., paired_timeout=900.,
                  alm_max_iter=350, admm_max_iter=30000, tol=1e-5, objtol=1e-7,
                  mu=mu, source_hashes=source_hashes(),
                  location_pilot_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  lambda_policy="eta*c_loss*norm_inf(X.T@y), c_BCE=.5, other c=1",
                  test_generated=False, timing_is_formal=False,
                  primary_family=mu == 1., selection_metric="validation spectral risk only, never time/nnz/support")
    if (out / "config.json").exists():
        if read_json(out / "config.json") != config:
            raise RuntimeError("configuration/source mismatch; use a new output directory")
    else:
        write_json(out / "config.json", config)
    print("LOCATION_FAMILY", mu, args.mode, time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    if args.mode in ("screen", "all"):
        for weight, arg in WEIGHTS:
            for loss in LOSSES:
                for eta in config["etas"]:
                    run_task(task_for(out, config, "screen", 1, 111, loss, weight, arg, eta), config)
                    aggregate(out)
        recommendations = choose_candidates(aggregate(out), config)
        write_json(out / "recommendations.json", recommendations)
        for item in recommendations:
            if item["eta"] is not None:
                run_task(task_for(out, config, "confirmation", 1, 222, item["loss"],
                         item["weight_function"], item["weight_arg"], item["eta"]), config)
                aggregate(out)
    if args.mode in ("verify", "all") and mu == 1.:
        if not (out / "recommendations.json").exists():
            raise RuntimeError("screening must finish before large-case verification")
        # All provisional candidates are checked, even if confirmation missed
        # KKT or zero baseline. No favorable subset of them is hidden.
        for item in read_json(out / "recommendations.json"):
            if item["eta"] is None:
                continue
            for case in (4, 9):
                run_task(task_for(out, config, "large_confirmation", case, 222, item["loss"],
                         item["weight_function"], item["weight_arg"], item["eta"]), config)
                aggregate(out)
        for item in read_json(out / "recommendations.json"):
            if item["eta"] is None:
                continue
            for method in ("ALM", "ADMM"):
                run_task(task_for(out, config, "paired", 4, 222, item["loss"],
                         item["weight_function"], item["weight_arg"], item["eta"], method), config)
                aggregate(out)
    write_json(out / ("completion_" + args.mode + ".json"), dict(
        finished=True, time=time.strftime("%Y-%m-%d %H:%M:%S"), rows=len(aggregate(out))))
    print("LOCATION_FAMILY_DONE", mu, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("screen", "verify", "all"), default="screen")
    args = parser.parse_args()
    configure_numeric(2)
    for mu, name in ((.5, "mu05_sensitivity"), (1., "mu1_primary")):
        run_family(args.out.resolve() / name, args, mu)


if __name__ == "__main__":
    main()
