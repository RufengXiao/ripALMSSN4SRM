"""Isolated, serial real ALM/ADMM target-risk pilot; no old outputs overwritten.

Original five datasets/factor grids/preprocessing/stops, a common checked PAVA
backend, and the existing ALM numerical profile. This is single-run development
evidence, not formal repeated timing. Optionally waits on a specific live pilot.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import alm_empty_feature_report_guard as reporting
import bce_newton_damping_probe as damping
import run_findstep_bracket_probe as bracket
import run_synthetic_design_pilot as pilot
import safeguarded_pava_backend as backend
import target_risk_real_protocol as protocol
from verified_location_solver import admm_measurement


ROOT = Path(__file__).resolve().parent.parent


def hashes():
    import verified_location_solver
    result = dict(protocol.source_hashes(), **{str(ROOT / name): sha
                  for name, sha in pilot.source_hashes().items()})
    for module in (reporting, damping, bracket, backend, verified_location_solver):
        result[str(Path(module.__file__).resolve())] = backend.digest(module.__file__)
    result[str(Path(__file__).resolve())] = backend.digest(__file__)
    return result


def check_sources(config):
    if hashes() != config['source_hashes']:
        raise RuntimeError('frozen real pilot sources changed')
    if backend.digest(config['backend_manifest']) != config['backend_manifest_sha256']:
        raise RuntimeError('checked backend manifest changed')


def common_class(original, loss):
    outer, outer_meta = reporting.guarded_method(original.ripALM)
    findstep, line_meta = bracket.bracket_method(original.findstep, 'midpoint_recompute')
    # Let the current DPALM_solver resolve the BCE Newton policy from the
    # loss, dimension, and spectral risk. This keeps real-data runs aligned
    # with the latest native policy: high-dimensional BCE ESRM/EXT use the
    # safeguard, while Superquantile remains undamped.
    newton, newton_meta = original.semismooth_newton, dict(
        policy='native_risk_aware_bce_newton_activation')

    class Prepared(original):
        ripALM = outer
        semismooth_newton = newton

    Prepared.findstep = findstep
    return Prepared, dict(reporting=outer_meta, line_search=line_meta, newton=newton_meta,
                          ADMM_method_unchanged=Prepared.ADMM_loop is original.ADMM_loop)


def classify_alm(iterations, residuals, cap=300, tol=1e-5):
    finite = all(math.isfinite(v) and v >= 0 for v in residuals.values())
    kkt = max(residuals.values()) if finite else None
    strict = kkt is not None and kkt <= tol
    stop = ('nonfinite' if kkt is None else 'kkt_converged' if strict else
            'iteration_cap' if iterations >= cap else 'stopped_without_strict_kkt')
    return dict(iterations=iterations, residuals_iteration=iterations,
                residuals_are_final_iteration=True, final_kkt=kkt,
                strict_converged=strict, stop_reason=stop)


def summarize_pairs(rows):
    """Retain failed/unpaired targets; never average only winning runs."""
    groups = {}
    for row in rows:
        group = groups.setdefault(row['pair_id'], {})
        if row['method'] in group:
            raise ValueError('duplicate pair/method result')
        group[row['method']] = row
    comparisons = []
    for pair_id, group in groups.items():
        item = dict(pair_id=pair_id, methods_present=sorted(group), pair_complete=len(group) == 2,
                    stop_reasons={k: r['stop_reason'] for k, r in group.items()},
                    both_strict=False, admm_over_alm_seconds=None, signed_relative_objective_difference=None)
        if len(group) == 2:
            alm, admm = group['ALM'], group['ADMM']
            complete_models = all(r['status'] == 'finished' for r in (alm, admm))
            if complete_models:
                if (alm['data_fingerprint'] != admm['data_fingerprint'] or
                        alm['backend_library_sha256'] != admm['backend_library_sha256'] or
                        alm['source_hashes'] != admm['source_hashes'] or
                        alm['l1_reg'] != admm['l1_reg'] or
                        any(alm[k] != admm[k] for k in ('dataset', 'loss', 'weight_function', 'weight_arg', 'factor'))):
                    raise RuntimeError('paired algorithms do not have the same data/target/backend/source')
                item['signed_relative_objective_difference'] = (
                    (alm['final_objective'] - admm['final_objective']) / (1 + abs(admm['final_objective'])))
                item['both_strict'] = bool(alm['strict_converged'] and admm['strict_converged'])
                # Strict-pair speed ratio is explicitly a conditional metric, not all-grid success.
                if item['both_strict'] and alm['elapsed_seconds'] > 0:
                    item['admm_over_alm_seconds'] = admm['elapsed_seconds'] / alm['elapsed_seconds']
        comparisons.append(item)
    strict = [c for c in comparisons if c['both_strict']]
    return dict(expected_pairs=135, observed_pairs=len(groups), results_seen=len(rows),
                completed_pairs=sum(c['pair_complete'] for c in comparisons), both_strict_pairs=len(strict),
                strict_pairs_alm_faster=sum(c['admm_over_alm_seconds'] > 1 for c in strict),
                all_targets_strict_and_alm_faster=(len(comparisons) == 135 and len(strict) == 135
                    and all(c['admm_over_alm_seconds'] > 1 for c in strict)),
                comparisons=comparisons, single_run_pilot_not_formal=True)


def solve(X, y, task, extension):
    """No file edits/initialization from other algorithms; called in a fresh worker."""
    import numpy as np
    import torch
    import DPALM_solver
    from src.optim.objective import get_weights

    lam, upper, kwargs, parameter_meta = protocol.lambda_and_kwargs(
        X, y, task['loss'], task['weight_function'], task['weight_arg'], task['factor'])
    saved = DPALM_solver.run_PAVA
    DPALM_solver.run_PAVA = extension.run_PAVA
    try:
        # Build AFTER installing backend: AST-generated methods copy their global namespace.
        cls, preparation = common_class(DPALM_solver.ripALMSSN, task['loss'])
        setup = time.perf_counter()
        solver = cls(X, y, task['weight_function'], task['weight_arg'],
                     loss=task['loss'], l1_reg=lam, X_test=X, y_test=y)
        setup = time.perf_counter() - setup
        started = time.perf_counter()
        if task['method'] == 'ALM':
            solver.ripALM(**kwargs)
            elapsed = time.perf_counter() - started
            w = solver.w.detach().numpy().copy()
            iterations = int(solver.ALM_iter) + 1
            residuals = {k: float(getattr(solver, k + '_history')[-1]) for k in pilot.RESIDUALS}
            measurement = classify_alm(iterations, residuals)
            objective_recorded = float(solver.train_losses[-1])
            details = dict(actual_settings=kwargs, ssn_iterations=int(sum(solver.ssn_num_history)),
                           pava_seconds=float(solver.PAVA_total_time),
                           equation_seconds=float(solver.equation_total_time),
                           findstep_seconds=float(solver.findstep_total_time),
                           solve_inv_seconds=float(solver.solve_inv_time),
                           rho_final=float(solver.rho), beta_final=float(solver.beta))
            trace = solver.alm_iteration_trace
        else:
            admm_kwargs = dict(max_iter=30000, tol=1e-5, objtol=1e-7, rho=1., verbose=False)
            result = solver.ADMM_loop(**admm_kwargs)
            elapsed = time.perf_counter() - started
            w = result[2].detach().numpy().copy()
            residuals = {k: float(result[8 + i][-1]) for i, k in enumerate(pilot.RESIDUALS)}
            measurement = admm_measurement(len(result[3]), 30000, residuals, 1e-5)
            objective_recorded = float(result[3][-1])
            details, trace = dict(actual_settings=admm_kwargs, ssn_iterations=None), None
        if w.shape != (X.shape[1],) or not np.isfinite(w).all():
            raise RuntimeError('invalid complete returned model')
        metrics = pilot.scores_metrics(X.numpy() @ w, y.numpy(), task['loss'],
            get_weights(task['weight_function'], task['weight_arg'])(len(y)).numpy())
        objective = len(y) * metrics['risk'] + lam * float(np.abs(w).sum())
        if not math.isclose(objective_recorded, objective, rel_tol=1e-10, abs_tol=1e-8):
            raise RuntimeError('independent sum-risk objective audit disagrees')
        row = dict(task, status='finished', **measurement, **residuals,
                   n=X.shape[0], d=X.shape[1], l1_reg=lam, l1_max=upper,
                   elapsed_seconds=elapsed, setup_seconds=setup, total_call_seconds=elapsed + setup,
                   timing_scope='single_run_pilot_solver_wall_time_setup_separate',
                   evaluation_split='training_monitor_only_not_holdout',
                   final_objective=objective, nnz=int(np.sum(np.abs(w) > 1e-6)),
                   training_metrics=metrics, parameter_metadata=parameter_meta,
                   numerical_preparation=preparation, **details,
                   warm_start=False, final_stopping_rules_changed=False,
                   formal_result=False, production_promotion=False)
        return row, w, trace
    finally:
        DPALM_solver.run_PAVA = saved


def worker(task_path):
    import numpy as np
    import torch

    task = pilot.read_json(task_path)
    declared = {key: task[key] for key in ('dataset', 'loss', 'weight_function', 'weight_arg', 'factor')}
    if task['method'] not in ('ALM', 'ADMM') or declared not in protocol.task_grid():
        raise ValueError('undeclared real task or algorithm')
    config = pilot.read_json(Path(task['out']) / 'config.json')
    check_sources(config)
    pilot.configure_numeric(config['threads'])
    data = Path(task['out']) / 'data' / task['dataset']
    meta = pilot.read_json(data / 'metadata.json')
    arrays = {k: np.load(data / (k + '.npy'), mmap_mode='c', allow_pickle=False) for k in ('X', 'y')}
    if (tuple(arrays['X'].shape) != tuple(protocol.SPECS[task['dataset']]['shape']) or
            arrays['y'].shape != (arrays['X'].shape[0],) or
            arrays['X'].dtype != np.float64 or arrays['y'].dtype != np.float64):
        raise RuntimeError('cached input is not the declared complete original real problem')
    if any(hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest() != meta[k + '_sha256']
           for k, a in arrays.items()):
        raise RuntimeError('cached real array fingerprint mismatch')
    extension, manifest = backend.load_backend(config['backend_manifest'])
    row, w, trace = solve(torch.from_numpy(arrays['X']), torch.from_numpy(arrays['y']), task, extension)
    check_sources(config)
    if any(hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest() != meta[k + '_sha256']
           for k, a in arrays.items()):
        raise RuntimeError('solver changed its real input; result not accepted')
    row.update(data_fingerprint=meta, backend_library_sha256=manifest['library_sha256'],
               source_hashes=config['source_hashes'])
    directory = Path(task_path).parent
    np.savez_compressed(directory / 'model.npz', w=w)
    if trace is not None:
        pilot.write_json(directory / 'iteration_trace.json', trace)
    pilot.write_json(directory / 'result.json', row)
    print('REAL_RESULT', task['id'], row['stop_reason'], row['elapsed_seconds'], row['final_kkt'], flush=True)


def run_one(task, config):
    directory = Path(task['out']) / 'runs' / task['id']
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'task.json'
    pilot.write_json(path, task)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    started = time.monotonic()
    with (directory / 'solver.log').open('x') as log:
        process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                    '--worker', str(path)], cwd=str(ROOT), env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pilot.write_json(directory / 'process.json', dict(pid=process.pid, started_at=time.time()))
        try:
            code = process.wait(timeout=config['per_run_timeout'])
            stop = 'worker_error' if code else 'missing_result'
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code, stop = process.returncode, 'timeout'
    if code or not (directory / 'result.json').exists():
        # Never publish partial values as a final KKT/objective or a completed solve time.
        row = dict(task, status=stop, stop_reason=stop, strict_converged=False,
                   final_kkt=None, final_objective=None, elapsed_seconds=None,
                   residuals_are_final_iteration=False, process_seconds=time.monotonic() - started,
                   returncode=code, formal_result=False)
        if (directory / 'result.json').exists():
            (directory / 'result.json').rename(directory / 'unverified_result.json')
        pilot.write_json(directory / 'result.json', row)
        if stop != 'timeout':
            raise RuntimeError('real worker error; queue stopped; inspect ' + str(directory))
    return pilot.read_json(directory / 'result.json')


def process_identity(pid):
    path = Path('/proc') / str(pid)
    try:
        start = path.joinpath('stat').read_text().rsplit(')', 1)[1].split()[19]
        command = path.joinpath('cmdline').read_bytes().replace(b'\0', b' ').decode()
        return dict(pid=pid, start_ticks=start, command=command)
    except FileNotFoundError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return None
        raise RuntimeError('process observation transient; refusing to treat it as finished')


def wait_for_predecessor(root, config):
    predecessor = config.get('predecessor')
    if not predecessor:
        return
    expected = predecessor['process_identity']
    while process_identity(expected['pid']) == expected:
        check_sources(config)
        pilot.write_json(root / 'controller_status.json', dict(status='waiting',
                         predecessor=predecessor['root'], completed=0))
        time.sleep(30)
    done = pilot.read_json(Path(predecessor['root']) / 'completion.json')
    if done.get('finished') is not True or done.get('completed_targets') != 18:
        raise RuntimeError('predecessor did not finish the declared 18 targets')
    # start_new_session workers can outlive their controller on an abnormal exit.
    needle = predecessor['root'].encode()
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit():
            try:
                cmd = (proc / 'cmdline').read_bytes()
            except FileNotFoundError:
                continue
            if b'--worker' in cmd and needle in cmd:
                raise RuntimeError('predecessor worker still live; refusing concurrent timing')


def planned_tasks(out):
    grid = protocol.task_grid()
    order = {name: i for i, name in enumerate(('dexter', 'Liver_GSE50579', 'Breast_GSE45827',
                                              'colon-cancer', 'arcene'))}
    grid.sort(key=lambda t: order[t['dataset']])
    tasks = []
    for i, target in enumerate(grid):
        methods = ('ALM', 'ADMM') if i % 2 == 0 else ('ADMM', 'ALM')
        pair_id = f"{target['dataset']}_{target['loss']}_{target['weight_function']}_{target['factor']:g}"
        for method in methods:
            tasks.append(dict(target, id=pair_id + '_' + method, pair_id=pair_id,
                              out=str(out), method=method))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--backend-manifest', type=Path)
    parser.add_argument('--wait-for', type=Path)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.plan_only:
        print('135 paired targets / 270 serial solves; weights:', protocol.WEIGHTS)
        return
    if not args.out or not args.backend_manifest or bool(args.wait_for) != bool(args.wait_pid):
        parser.error('--out/--backend-manifest required, --wait-for/--wait-pid supplied together')
    root = args.out.resolve()
    if root.exists():
        parser.error('fresh output required; never overwrite or resume old experiments')
    predecessor = None
    if args.wait_pid:
        identity = process_identity(args.wait_pid)
        if identity is None or str(args.wait_for.resolve()) not in identity['command']:
            parser.error('predecessor must be the specified live controller, not a stale PID')
        predecessor = dict(root=str(args.wait_for.resolve()), process_identity=identity)
    extension, manifest = backend.load_backend(args.backend_manifest)
    config = dict(source_hashes=hashes(), backend_manifest=str(args.backend_manifest.resolve()),
                  backend_manifest_sha256=backend.digest(args.backend_manifest),
                  backend_library_sha256=manifest['library_sha256'], threads=8,
                  predecessor=predecessor, per_run_timeout=600., expected_solves=270,
                  single_run_development_pilot=True, formal_result=False)
    tasks = planned_tasks(root)
    root.mkdir(parents=True)
    with (root / 'run.lock').open('x') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        pilot.write_json(root / 'config.json', config)
        pilot.write_json(root / 'predeclared_tasks.json', tasks)
        wait_for_predecessor(root, config)
        check_sources(config)
        pilot.configure_numeric(8)
        import numpy as np
        for name in protocol.SPECS:
            X, y, meta = protocol.load_preprocessed(name, ROOT)
            data = root / 'data' / name
            data.mkdir(parents=True)
            np.save(data / 'X.npy', X.numpy(), allow_pickle=False)
            np.save(data / 'y.npy', y.numpy(), allow_pickle=False)
            pilot.write_json(data / 'metadata.json', meta)
        rows = []
        for i, task in enumerate(tasks):
            check_sources(config)
            pilot.write_json(root / 'controller_status.json', dict(status='running', completed=i,
                             expected=len(tasks), current_task=task['id']))
            row = run_one(task, config)
            rows.append(row)
            pilot.write_json(root / 'results.json', rows)
            pilot.aggregate(root)
            pilot.write_json(root / 'paired_summary.json', summarize_pairs(rows))
            print('REAL_DONE', i + 1, len(tasks), task['id'], row['stop_reason'],
                  row.get('elapsed_seconds'), row.get('final_kkt'), flush=True)
        pilot.write_json(root / 'completion.json', dict(finished=True, completed_targets=len(rows),
            strict=sum(bool(r['strict_converged']) for r in rows),
            stop_counts={s: sum(r['stop_reason'] == s for r in rows) for s in
                         ('kkt_converged', 'stopped_without_strict_kkt', 'iteration_cap', 'timeout', 'nonfinite')},
            formal_result=False, finished_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        pilot.write_json(root / 'controller_status.json', dict(status='finished', completed=len(rows)))


if __name__ == '__main__':
    main()
