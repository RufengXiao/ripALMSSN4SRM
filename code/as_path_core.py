import time
import numpy as np
import torch

# Import solvers
from DPALM_solver import ripALMSSN, select_alm_settings
from AS_DPALM_solver import AS_NALM_Solver
from scripts.common.experiment_runtime import alm_arguments
from experiment_protocol import (
    AS_ALM_MAX_ITER,
    AS_SCREENING_TOL,
    OBJ_TOL,
    TOL,
    USE_FIXED_PENALTY_SCHEDULE,
)

def run_single_experiment(experiment_data, dataset_name, loss, weight_function, weight_arg):
    repeats = len(experiment_data)
    avg_results = {
        'AS': {'times': [], 'nnzs': [], 'active_sizes': [], 'iters': [], 'objs': [], 'diff_ratios': [],
               'full_kkt': [], 'screening_residuals': [], 'screening_converged': []},
        'Cold': {'times': [], 'nnzs': [], 'objs': []},
        'Warm': {'times': [], 'nnzs': [], 'objs': [], 'diff_ratios': []}
    }
    
    print(f"  Running experiment with {repeats} repeats...")

    def alm_kwargs(l1_reg):
        return alm_arguments(X.shape[0], X.shape[1], loss, l1_reg, l1_max,
            dict(alm_max_iter=AS_ALM_MAX_ITER, tol=TOL, objtol=OBJ_TOL),
            objective_multiplier=X.shape[0])

    for r, (X, y, l1_regs, l1_max) in enumerate(experiment_data):
        print(f"    [Repeat {r+1}/{repeats}]")
        
        # --- Run one full pass ---
        # 1. AS
        as_solver = AS_NALM_Solver(X, y, {
            'tol': AS_SCREENING_TOL,
            'loss': loss,
            'weight_function': weight_function,
            'weight_function_arg': weight_arg,
            'l1_regs': l1_regs,
            'l1_max': l1_max,
            'problem_dim': X.shape[1],
        })
        
        if loss == "hinge":
            if dataset_name.startswith("Syn"):
                first_index_num = 10 * int(X.shape[1] ** 0.5)
            else:
                first_index_num = 20 * int(X.shape[1] ** 0.5) #int(X.shape[1]/10)
        else:
            if dataset_name.startswith("Syn"):
                first_index_num = 10 * int(X.shape[1] ** 0.5)
            else:
                first_index_num = int(X.shape[1] ** 0.5)
        _, _, stats_as = as_solver.solve_path(first_index_num=first_index_num)
        print(f"      [AS] Total Time: {sum(stats_as['times']):.4f}s")
        
        # 2. Cold
        times_cold, nnz_cold, objs_cold = [], [], []
        first_run_state = None
        for idx_c, l1_reg in enumerate(l1_regs):
            start_t = time.time()
            alm = ripALMSSN(X, y, weight_function, weight_arg, loss, l1_reg,
                            X_test=X, y_test=y, objective_multiplier=X.shape[0])
            alm.ripALM(**alm_kwargs(l1_reg))
            elapsed = time.time() - start_t
            print(f"      [Cold] l1={l1_reg:.4e}, Time={elapsed:.4f}s")
            times_cold.append(elapsed)
            nnz_cold.append(torch.sum(alm.w != 0).item())
            objs_cold.append(alm.train_losses[-1])
            
            if idx_c == 0:
                first_run_state = {'u': alm.u.clone(), 'w': alm.w.clone(), 'z': alm.z.clone(), 'x': alm.x.clone()}

        print(f"      [Cold] Total Time: {sum(times_cold):.4f}s")

        # 3. Warm
        times_warm, nnz_warm, objs_warm = [], [], []
        u_prev, w_prev, z_prev, x_prev = None, None, None, None
        for idx_w, l1_reg in enumerate(l1_regs):
            if idx_w == 0 and first_run_state is not None:
                times_warm.append(times_cold[0])
                nnz_warm.append(nnz_cold[0])
                objs_warm.append(objs_cold[0])
                u_prev, w_prev, z_prev, x_prev = first_run_state['u'].clone(), first_run_state['w'].clone(), first_run_state['z'].clone(), first_run_state['x'].clone()
                print(f"      [Warm] l1={l1_reg:.4e}, Time={times_cold[0]:.4f}s (Copied from Cold)")
                continue

            start_t = time.time()
            alm = ripALMSSN(X, y, weight_function, weight_arg, loss, l1_reg,
                            u0=u_prev, w0=w_prev, z0=z_prev, X_test=X, y_test=y,
                            objective_multiplier=X.shape[0])
            alm.ripALM(**alm_kwargs(l1_reg), x0=x_prev)
            elapsed = time.time() - start_t
            print(f"      [Warm] l1={l1_reg:.4e}, Time={elapsed:.4f}s")
            times_warm.append(elapsed)
            nnz_warm.append(torch.sum(alm.w != 0).item())
            objs_warm.append(alm.train_losses[-1])
            u_prev, w_prev, z_prev, x_prev = alm.u.clone(), alm.w.clone(), alm.z.clone(), alm.x.clone()
        print(f"      [Warm] Total Time: {sum(times_warm):.4f}s")
            
        # --- Accumulate ---
        def accum_list(target_dict, key, new_list):
            if not target_dict[key]:
                target_dict[key] = [x for x in new_list]
            else:
                for i in range(len(new_list)):
                    target_dict[key][i] += new_list[i]
                    
        accum_list(avg_results['AS'], 'times', stats_as['times'])
        accum_list(avg_results['AS'], 'nnzs', stats_as['nnzs'])
        accum_list(avg_results['AS'], 'active_sizes', stats_as['active_sizes'])
        accum_list(avg_results['AS'], 'iters', stats_as['iters'])
        if 'objs' in stats_as: accum_list(avg_results['AS'], 'objs', stats_as['objs'])
        for key in ('full_kkt', 'screening_residuals', 'screening_converged'):
            accum_list(avg_results['AS'], key, stats_as[key])
        
        accum_list(avg_results['Cold'], 'times', times_cold)
        accum_list(avg_results['Cold'], 'nnzs', nnz_cold)
        accum_list(avg_results['Cold'], 'objs', objs_cold)
        
        accum_list(avg_results['Warm'], 'times', times_warm)
        accum_list(avg_results['Warm'], 'nnzs', nnz_warm)
        accum_list(avg_results['Warm'], 'objs', objs_warm)

        # Recalculate diff ratios for this run and accumulate
        if 'objs' in stats_as:
            diff_as = []
            for i in range(len(stats_as['objs'])):
                if i < len(objs_cold):
                    # (AS - Cold) / (1 + Cold)
                    val = (stats_as['objs'][i] - objs_cold[i]) / (1 + objs_cold[i])
                    diff_as.append(val)
            avg_results['AS']['diff_ratios'].extend(diff_as)
        
        diff_warm = []
        for i in range(len(objs_warm)):
             if i < len(objs_cold):
                 # (Warm - Cold) / (1 + Cold)
                 val = (objs_warm[i] - objs_cold[i]) / (1 + objs_cold[i])
                 diff_warm.append(val)
        avg_results['Warm']['diff_ratios'].extend(diff_warm)

    # --- Average ---
    for strategy in ['AS', 'Cold', 'Warm']:
        for key in avg_results[strategy]:
            if key == 'diff_ratios': continue
            if not avg_results[strategy][key]: continue
            # Average lists
            avg_results[strategy][key] = [x / repeats for x in avg_results[strategy][key]]
            
    return avg_results
