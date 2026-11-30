"""Run the serial real-data ALM/ADMM comparison for Test2."""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.common import experiment_runtime as runtime
from src.util.safeguarded_pava import load as load_pava
import real_data as protocol
from experiment_protocol import (
    ADMM_MAX_ITER, OBJ_TOL, REAL_ALM_MAX_ITER, RUN_TIMEOUT_SECONDS, THREADS, TOL,
    SCALE_SETTINGS, USE_FIXED_PENALTY_SCHEDULE,
)


ROOT = Path(__file__).resolve().parents[2]


def admm_measurement(actual_iterations, cap, residuals, tol):
    """Audit the native ADMM update count and sparse residual sampling."""
    if not 1 <= actual_iterations <= cap:
        raise ValueError("ADMM update count outside requested budget")
    sample_iteration = ((actual_iterations - 1) // 44) * 44 + 1
    final_sample = sample_iteration == actual_iterations
    finite = all(math.isfinite(float(value)) and float(value) >= 0
                 for value in residuals.values())
    kkt = max(float(value) for value in residuals.values()) if finite else None
    strict = kkt is not None and kkt <= tol and final_sample
    stop = ("kkt_converged" if strict else "nonfinite" if kkt is None else
            "iteration_cap" if actual_iterations >= cap else "stopped_without_strict_kkt")
    if stop == "stopped_without_strict_kkt" and (not final_sample or kkt > 10 * tol):
        raise RuntimeError("early ADMM return does not satisfy native stopping conditions")
    return dict(iterations=actual_iterations, residuals_iteration=sample_iteration,
                residuals_are_final_iteration=final_sample, final_kkt=kkt,
                strict_converged=strict, stop_reason=stop)


def classify_alm(iterations, residuals, cap=REAL_ALM_MAX_ITER, tol=TOL):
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
        item = dict(pair_id=pair_id, methods_present=sorted(group), pair_complete=False,
                    stop_reasons={k: r['stop_reason'] for k, r in group.items()},
                    both_strict=False, admm_over_alm_seconds=None, signed_relative_objective_difference=None)
        if len(group) == 2:
            alm, admm = group['ALM'], group['ADMM']
            complete_models = all(r['status'] == 'finished' for r in (alm, admm))
            item['pair_complete'] = complete_models
            if complete_models:
                if (alm['l1_reg'] != admm['l1_reg'] or
                        any(alm[k] != admm[k] for k in ('dataset', 'loss', 'weight_function', 'weight_arg', 'factor'))):
                    raise RuntimeError('paired algorithms do not have the same data or target')
                item['signed_relative_objective_difference'] = (
                    (admm['final_objective'] - alm['final_objective']) /
                    (1 + abs(admm['final_objective'])))
                item['both_strict'] = bool(alm['strict_converged'] and admm['strict_converged'])
                # Strict-pair speed ratio is explicitly a conditional metric, not all-grid success.
                if item['both_strict'] and alm['elapsed_seconds'] > 0:
                    item['admm_over_alm_seconds'] = admm['elapsed_seconds'] / alm['elapsed_seconds']
        comparisons.append(item)
    strict = [c for c in comparisons if c['both_strict']]
    return dict(expected_pairs=len(protocol.task_grid()), observed_pairs=len(groups), results_seen=len(rows),
                completed_pairs=sum(c['pair_complete'] for c in comparisons), both_strict_pairs=len(strict),
                strict_pairs_alm_faster=sum(c['admm_over_alm_seconds'] > 1 for c in strict),
                all_targets_strict_and_alm_faster=(len(comparisons) == len(protocol.task_grid())
                    and len(strict) == len(protocol.task_grid())
                    and all(c['admm_over_alm_seconds'] > 1 for c in strict)),
                comparisons=comparisons)


def solve(X, y, task, extension):
    """No file edits/initialization from other algorithms; called in a fresh worker."""
    import numpy as np
    import torch
    import DPALM_solver

    lam, upper, kwargs, parameter_meta = protocol.lambda_and_kwargs(
        X, y, task['loss'], task['weight_function'], task['weight_arg'], task['factor'])
    saved = DPALM_solver.run_PAVA
    DPALM_solver.run_PAVA = extension.run_PAVA
    try:
        setup = time.perf_counter()
        solver = DPALM_solver.ripALMSSN(X, y, task['weight_function'], task['weight_arg'],
                     loss=task['loss'], l1_reg=lam, X_test=X, y_test=y,
                     objective_multiplier=X.shape[0])
        setup = time.perf_counter() - setup
        started = time.perf_counter()
        if task['method'] == 'ALM':
            solver.ripALM(**kwargs)
            elapsed = time.perf_counter() - started
            w = solver.w.detach().numpy().copy()
            iterations = int(solver.ALM_iter) + 1
            residuals = dict(zip(runtime.RESIDUALS, solver.final_residuals()))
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
            admm_kwargs = dict(max_iter=ADMM_MAX_ITER, tol=TOL, objtol=OBJ_TOL, rho=1., verbose=False)
            result = solver.ADMM_loop(**admm_kwargs)
            elapsed = time.perf_counter() - started
            w = result[2].detach().numpy().copy()
            residuals = dict(zip(runtime.RESIDUALS, solver.final_residuals()))
            # ADMM stores the initial point as well as one time entry per update.
            # The loss history is not a reliable update counter at termination.
            measurement = admm_measurement(len(result[5]) - 1, ADMM_MAX_ITER, residuals, TOL)
            objective_recorded = float(result[3][-1])
            details, trace = dict(actual_settings=admm_kwargs, ssn_iterations=None), None
        if w.shape != (X.shape[1],) or not np.isfinite(w).all():
            raise RuntimeError('invalid complete returned model')
        nnz = int(np.count_nonzero(w))
        row = dict(task, status='finished', **measurement, **residuals,
                   n=X.shape[0], d=X.shape[1], l1_reg=lam, l1_max=upper,
                   outer_iterations=(measurement['iterations'] if task['method'] == 'ALM' else None),
                   total_inner_iterations=(details.get('ssn_iterations')
                                            if task['method'] == 'ALM' else None),
                   nnz=nnz, nnz_fraction=nnz / float(w.size),
                   elapsed_seconds=elapsed, setup_seconds=setup, total_call_seconds=elapsed + setup,
                   timing_scope='serial_solver_wall_time_setup_separate',
                   final_objective=objective_recorded,
                   objective_scale='normalized_mean', lambda_basis='a_loss_max_abs_XTy_over_n',
                   parameter_metadata=parameter_meta,
                   **details,
                   warm_start=False)
        row.update(runtime.solver_measurements(solver, measurement['iterations'], TOL))
        directory = Path(task['out']) / 'runs' / task['id']
        if directory.is_dir():
            runtime.save_solver_history(directory, solver, None if task['method'] == 'ALM' else result)
        return row, w, trace
    finally:
        DPALM_solver.run_PAVA = saved


def worker(task_path):
    import numpy as np
    import torch

    task = runtime.read_json(task_path)
    declared = {key: task[key] for key in ('dataset', 'loss', 'weight_function', 'weight_arg', 'factor')}
    if task['method'] not in ('ALM', 'ADMM') or declared not in protocol.task_grid():
        raise ValueError('undeclared real task or algorithm')
    config = runtime.read_json(Path(task['out']) / 'config.json')
    runtime.configure_numeric(config['threads'])
    data = Path(task['out']) / 'data' / task['dataset']
    arrays = {k: np.load(data / (k + '.npy'), mmap_mode='c', allow_pickle=False) for k in ('X', 'y')}
    if (tuple(arrays['X'].shape) != tuple(protocol.SPECS[task['dataset']]['shape']) or
            arrays['y'].shape != (arrays['X'].shape[0],) or
            arrays['X'].dtype != np.float64 or arrays['y'].dtype != np.float64):
        raise RuntimeError('cached input is not the declared complete original real problem')
    extension = load_pava()
    row, w, trace = solve(torch.from_numpy(arrays['X']), torch.from_numpy(arrays['y']), task, extension)
    directory = Path(task_path).parent
    np.savez_compressed(directory / 'solution.npz', w=w)
    if trace is not None:
        runtime.write_json(directory / 'iteration_trace.json', trace)
    runtime.write_json(directory / 'result.json', row)
    print('REAL_RESULT', task['id'], row['stop_reason'], row['elapsed_seconds'], row['final_kkt'], flush=True)


def run_one(task, config):
    directory = Path(task['out']) / 'runs' / task['id']
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / 'task.json'
    runtime.write_json(path, task)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS), OPENBLAS_NUM_THREADS=str(THREADS))
    started = time.monotonic()
    with (directory / 'solver.log').open('x') as log:
        process = subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                                    '--worker', str(path)], cwd=str(ROOT), env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        runtime.write_json(directory / 'process.json', dict(pid=process.pid, started_at=time.time()))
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
                   outer_iterations=None, total_inner_iterations=None,
                   nnz=None, nnz_fraction=None,
                   residuals_are_final_iteration=False, process_seconds=time.monotonic() - started,
                   returncode=code)
        if (directory / 'result.json').exists():
            (directory / 'result.json').rename(directory / 'unverified_result.json')
        runtime.write_json(directory / 'result.json', row)
        if stop != 'timeout':
            raise RuntimeError('real worker error; queue stopped; inspect ' + str(directory))
    return runtime.read_json(directory / 'result.json')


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
        runtime.write_json(root / 'controller_status.json', dict(status='waiting',
                         predecessor=predecessor['root'], completed=0))
        time.sleep(30)
    done = runtime.read_json(Path(predecessor['root']) / 'completion.json')
    expected_targets = 2 * len(protocol.task_grid())
    if done.get('finished') is not True or done.get('completed_targets') != expected_targets:
        raise RuntimeError(f'predecessor did not finish the declared {expected_targets} targets')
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
    order = {name: i for i, name in enumerate(('dexter', 'Liver_GSE50579', 'Breast_GSE45827'))}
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
    parser.add_argument('--wait-for', type=Path)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--worker', type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if not args.out or bool(args.wait_for) != bool(args.wait_pid):
        parser.error('--out required, --wait-for/--wait-pid supplied together')
    root = args.out.resolve()
    if root.exists():
        parser.error('fresh output required; never overwrite or resume old experiments')
    predecessor = None
    if args.wait_pid:
        identity = process_identity(args.wait_pid)
        if identity is None or str(args.wait_for.resolve()) not in identity['command']:
            parser.error('predecessor must be the specified live controller, not a stale PID')
        predecessor = dict(root=str(args.wait_for.resolve()), process_identity=identity)
    config = dict(threads=THREADS,
                  predecessor=predecessor, per_run_timeout=RUN_TIMEOUT_SECONDS,
                  expected_solves=2 * len(protocol.task_grid()),
                  objective_scale='normalized_mean', lambda_basis='a_loss_max_abs_XTy_over_n',
                  alm_max_iter=REAL_ALM_MAX_ITER, admm_max_iter=ADMM_MAX_ITER,
                  tol=TOL, objtol=OBJ_TOL,
                  **SCALE_SETTINGS,
                  fixed_penalty_schedule=USE_FIXED_PENALTY_SCHEDULE)
    tasks = planned_tasks(root)
    root.mkdir(parents=True)
    with (root / 'run.lock').open('x') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime.write_json(root / 'config.json', config)
        runtime.write_json(root / 'predeclared_tasks.json', tasks)
        wait_for_predecessor(root, config)
        runtime.configure_numeric(THREADS)
        import numpy as np
        for name in protocol.SPECS:
            X, y, meta = protocol.load_preprocessed(name, ROOT)
            data = root / 'data' / name
            data.mkdir(parents=True)
            np.save(data / 'X.npy', X.numpy(), allow_pickle=False)
            np.save(data / 'y.npy', y.numpy(), allow_pickle=False)
            runtime.write_json(data / 'metadata.json', meta)
        rows = []
        for i, task in enumerate(tasks):
            runtime.write_json(root / 'controller_status.json', dict(status='running', completed=i,
                             expected=len(tasks), current_task=task['id']))
            row = run_one(task, config)
            rows.append(row)
            runtime.write_json(root / 'results.json', rows)
            runtime.aggregate(root)
            runtime.write_json(root / 'paired_summary.json', summarize_pairs(rows))
            print('REAL_DONE', i + 1, len(tasks), task['id'], row['stop_reason'],
                  row.get('elapsed_seconds'), row.get('final_kkt'), flush=True)
        runtime.write_json(root / 'completion.json', dict(finished=True, completed_targets=len(rows),
            strict=sum(bool(r['strict_converged']) for r in rows),
            stop_counts={s: sum(r['stop_reason'] == s for r in rows) for s in
                         ('kkt_converged', 'objtol_converged', 'iteration_cap', 'timeout', 'nonfinite')},
            finished_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        runtime.write_json(root / 'controller_status.json', dict(status='finished', completed=len(rows)))


if __name__ == '__main__':
    main()
