
import os
import time
import sys
from datetime import datetime
import numpy as np
import torch
import pickle
from sklearn.preprocessing import StandardScaler

# Import solvers
from DPALM_solver import ripALMSSN, select_alm_settings
from AS_DPALM_solver import AS_NALM_Solver

# Import Data Loader
from src.util.data_loader import load_real_data_general, calculate_l1_reg_max

# Logger class: Output to both console and file
class Logger(object):
    def __init__(self, fileN="experiment.log"):
        self.terminal = sys.stdout
        self.log = open(fileN, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # Flush in real-time

    def flush(self):
        self.terminal.flush()
        self.log.flush()

# --- Configuration ---
CONFIG = {
    "datasets": [
        "Liver_GSE50579",
        "Breast_GSE45827",
        "Syn1",
        "Syn2"
    ],
    
    # Parameters
    "weight_functions": [ "esrm", "extremile", "superquantile"],
    "losses": ["binary_cross_entropy", "smoothed_hinge","hinge"], #
    
    # L1 Regs Logic
    "l1_steps": 40,
    "l1_start_scale": 0.2,
    "l1_step_scale": 0.004,    
    "output_dir": "plot_data/as_comparison",
    "repeats": 3  # Number of repetitions for averaging
}

# --- Helper Functions ---
def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def generate_data(num_row, num_feature, seed, sparsity=0.7):
    # Same generation logic as notebook
    np.random.seed(seed)
    torch.manual_seed(seed)
    num_pos = num_row // 2
    num_neg = num_row - num_pos
    A_pos = np.random.normal(1.0, 1.0, (num_pos, num_feature))
    A_neg = np.random.normal(-1.0, 1.0, (num_neg, num_feature))
    A = np.vstack([A_pos, A_neg])
    b = np.array([1.0] * num_pos + [-1.0] * num_neg)
    mask = np.random.binomial(1, 1 - sparsity, size=A.shape)
    A = A * mask
    indices = np.random.permutation(num_row)
    A = A[indices]
    b = b[indices]
    scaler = StandardScaler()
    A = scaler.fit_transform(A)
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms[norms == 0] = 1
    A = A / norms
    return (torch.from_numpy(A).double(), torch.from_numpy(b).double())


def get_weight_arg(func):
    if func == "extremile": return 1.05
    if func == "superquantile": return 0.15
    return 0.1

def run_single_experiment(experiment_data, dataset_name, loss, weight_function, weight_arg):
    repeats = len(experiment_data)
    avg_results = {
        'AS': {'times': [], 'nnzs': [], 'active_sizes': [], 'iters': [], 'objs': [], 'diff_ratios': []},
        'Cold': {'times': [], 'nnzs': [], 'objs': []},
        'Warm': {'times': [], 'nnzs': [], 'objs': [], 'diff_ratios': []}
    }
    
    print(f"  Running experiment with {repeats} repeats...")

    def alm_kwargs(l1_reg):
        settings = select_alm_settings(X.shape[0], X.shape[1], loss, l1_reg, l1_max)
        return {
            "max_iter": 100,
            "max_subiter": settings.max_subiter,
            "tol": 1e-5,
            "objtol": 1e-7,
            "rho0": settings.rho0,
            "beta0": settings.beta0,
            "rho_scale": settings.rho_scale,
            "beta_scale": settings.beta_scale,
            "scale_count": settings.scale_count,
            "adaptive_beta_rho": settings.adaptive_beta_rho,
            "adaptive_ratio_base": max(settings.beta0 / settings.rho0, 0.1),
            "adaptive_ratio_min": 0.1,
            "adaptive_ratio_max": 3.0,
            "adaptive_ratio_up": 1.25,
            "adaptive_ratio_down": 1.1,
        }

    for r, (X, y, l1_regs, l1_max) in enumerate(experiment_data):
        print(f"    [Repeat {r+1}/{repeats}]")
        
        # --- Run one full pass ---
        # 1. AS
        as_solver = AS_NALM_Solver(X, y, {
            'tol': 1e-6,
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
            alm = ripALMSSN(X, y, weight_function, weight_arg, loss, l1_reg, X_test=X, y_test=y)
            alm.ripALM(**alm_kwargs(l1_reg), verbose=False)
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
            alm = ripALMSSN(X, y, weight_function, weight_arg, loss, l1_reg, X_test=X, y_test=y,
                            u0=u_prev, w0=w_prev, z0=z_prev)
            alm.ripALM(**alm_kwargs(l1_reg), verbose=False, x0=x_prev)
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

def print_experiment_summary(dataset_name, loss, weight_func, seed_info, l1_regs, res):
    stats_as = res['AS']
    stats_cold = res['Cold']
    stats_warm = res['Warm']
    
    total_time_as = sum(stats_as['times'])
    total_time_cold = sum(stats_cold['times'])
    total_time_warm = sum(stats_warm['times'])
    
    print(f"\n=== Summary: {dataset_name} | {loss} | {weight_func} | {seed_info} ===")
    print(f"{'Idx':<4} {'Lambda':<10} {'AS Obj':<10} {'Full Obj':<10} {'Warm Obj':<10} {'AS Active':<10} {'AS NNZ':<8} {'Full NNZ':<8} {'AS Iter':<8} {'AS Time':<10} {'Cold Time':<10} {'Warm Time':<10}")
    
    for i, l1_reg in enumerate(l1_regs):
        nnz_as = stats_as['nnzs'][i]
        active_size = stats_as['active_sizes'][i]
        as_iter = stats_as['iters'][i]
        as_time = stats_as['times'][i]
        if 'objs' in stats_as:
            as_obj = stats_as['objs'][i]
        else:
            as_obj = 0.0

        cold_time = stats_cold['times'][i]
        warm_time = stats_warm['times'][i]
        nnz_f = stats_cold['nnzs'][i]
        
        obj_f = stats_cold.get('objs', [])[i] if i < len(stats_cold.get('objs', [])) else 0.0
        obj_w = stats_warm.get('objs', [])[i] if i < len(stats_warm.get('objs', [])) else 0.0
        
        print(f"{i:<4} {l1_reg:<10.4e} {as_obj:<10.4e} {obj_f:<10.4e} {obj_w:<10.4e} {active_size:<10} {nnz_as:<8} {nnz_f:<8} {as_iter:<8} {as_time:<10.4f} {cold_time:<10.4f} {warm_time:<10.4f}")

    print("-" * 140)
    print(f"Total Time AS:         {total_time_as:.4f}s")
    print(f"Total Time Full(Cold): {total_time_cold:.4f}s")
    print(f"Total Time Full(Warm): {total_time_warm:.4f}s")
    print("=" * 120 + "\n")

def main():
    ensure_dir(CONFIG["output_dir"])
    
    # Initialize Logger
    log_file = os.path.join(CONFIG["output_dir"], f"experiment_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
    sys.stdout = Logger(log_file)
    print(f"Logging to {log_file}")
    print(f"Configuration: {CONFIG}")
                    
    # Data
    for dataset_name in CONFIG["datasets"]:
        print(f"\nProcessing Data: {dataset_name}...")
        
        raw_datasets = []
        repeats = CONFIG["repeats"]
        
        if dataset_name.startswith("Syn"):
            if dataset_name == "Syn1":
                 num_row, num_feature = 200, 25000
            elif dataset_name == "Syn2":
                 num_row, num_feature = 500, 50000
            else:
                raise ValueError(f"Unknown synthetic dataset: {dataset_name}")
             
            base_seed = [217, 42, 2024]
            for r in range(repeats):
                X, y = generate_data(num_row, num_feature, base_seed[r])
                raw_datasets.append((X, y))
        else:
            X, y = load_real_data_general(dataset_name)
            if X is None:
                print(f"Skipping {dataset_name}, load failed.")
                continue
            # Real data: run only once
            for r in range(1):
                raw_datasets.append((X, y))
        
        for loss in CONFIG["losses"]:
            for weight_func in CONFIG["weight_functions"]:
                weight_arg = get_weight_arg(weight_func)
                print(f"  > Setting: {loss}, {weight_func}")
                
                # Adjust scales dynamically for hinge loss
                if loss != "hinge": 
                    if dataset_name.startswith("Syn"):
                        start_scale = 0.1
                        step_scale = 0.002
                    else:
                        start_scale = CONFIG["l1_start_scale"]
                        step_scale = CONFIG["l1_step_scale"]
                else:
                    start_scale = 0.1
                    step_scale = 0.002

                experiment_data = []
                for X, y in raw_datasets:
                    l1_max = calculate_l1_reg_max(X, y, weight_func, weight_arg, loss)
                    l1_regs = [(start_scale - step_scale * i) * l1_max for i in range(CONFIG["l1_steps"])]
                    experiment_data.append((X, y, l1_regs, l1_max))
                
                res = run_single_experiment(experiment_data, dataset_name, loss, weight_func, weight_arg)
                
                # Print Summary for this dataset (using first run's regs as ref)
                print_experiment_summary(dataset_name, loss, weight_func, "Real/Syn Data", experiment_data[0][2], res)
                
                # Wrap in list to match structure (single "seed")
                agg_results = {
                    'AS': [res['AS']],
                    'Cold': [res['Cold']],
                    'Warm': [res['Warm']]
                }
                
                save_path = os.path.join(CONFIG["output_dir"], f"res_{dataset_name}_{loss}_{weight_func}.pkl")
                with open(save_path, 'wb') as f:
                    pickle.dump(agg_results, f)

if __name__ == "__main__":
    main()
