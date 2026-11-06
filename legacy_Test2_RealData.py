
import pandas as pd
import numpy as np
import torch
import os
import time
import sys
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix
from datetime import datetime
import pickle

# Import custom modules
from DPALM_solver import ripALMSSN, select_alm_settings
from src.optim.objective import rankbasedObjective

# ==========================================
# 1. Dataset Loading Functions (Adapted)
# ==========================================

def load_csv_data(data_path):
    print(f"Loading CSV data from {data_path}...")
    df = pd.read_csv(data_path)
    y_raw = df['type'].values
    X_raw = df.iloc[:, 2:].values
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_raw)
    
    # Binary: 'normal' (1) vs Others (-1)
    target_class = 'normal'
    if target_class in le.classes_:
        target_idx = le.transform([target_class])[0]
        y_encoded = np.where(y_encoded == target_idx, 1.0, -1.0)
    else:
        y_encoded = np.where(y_encoded == 0, 1.0, -1.0)
        
    X_raw = X_raw.astype(np.float32)
    y = y_encoded.astype(np.float32)
    return X_raw, y

def load_libsvm_data(data_path, max_samples=None):
    print(f"Loading LIBSVM data from {data_path}...")
    try:
        X, y = load_svmlight_file(data_path)
        X = X.toarray()
        y = y.astype(np.float32)
        # Uniform labels to {-1, 1}
        # Common cases: {0, 1}, {1, 2}, {-1, 1}
        uniques = np.unique(y)
        if set(uniques) == {1, 2}:
            y[y == 2] = -1
        elif set(uniques) == {0, 1}:
            y[y == 0] = -1
        # If already {-1, 1}, do nothing
            
        if max_samples and X.shape[0] > max_samples:
            indices = np.random.choice(X.shape[0], max_samples, replace=False)
            X = X[indices]
            y = y[indices]
            
        return X, y
    except Exception as e:
        print(f"Error loading libsvm file: {e}")
        return None, None

def load_uci_data(data_path, label_path, num_features=20000, max_samples=None):
    print(f"Loading UCI data from {data_path}...")
    y = np.loadtxt(label_path)
    try:
        X = np.loadtxt(data_path)
    except ValueError:
        # Sparse format manual parsing
        rows, cols, vals = [], [], []
        with open(data_path, 'r') as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            parts = line.strip().split()
            for p in parts:
                if ':' in p:
                    idx, val = p.split(':')
                    idx = int(idx)
                    val = float(val)
                else:
                    idx = int(p)
                    val = 1.0
                if idx < num_features:
                    rows.append(i)
                    cols.append(idx)
                    vals.append(val)
        X = csr_matrix((vals, (rows, cols)), shape=(len(lines), num_features)).toarray()
    
    # Label processing
    y[y != 1] = -1
    
    if max_samples and X.shape[0] > max_samples:
        indices = np.random.choice(X.shape[0], max_samples, replace=False)
        X = X[indices]
        y = y[indices]
        
    return X, y

def preprocess_data(X, y):
    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Column normalization (Euclidean norm)
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms
    
    # To Tensor
    X_t = torch.from_numpy(X).double()
    y_t = torch.from_numpy(y).double()
    return X_t, y_t

# ==========================================
# 2. Main Experiment Logic
# ==========================================

# Logger class
class Logger(object):
    def __init__(self, fileN="real_data_exp.log"):
        self.terminal = sys.stdout
        self.log = open(fileN, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def run_real_experiments():
    # Setup
    sys.stdout = Logger(f"real_data_experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Datasets Config
    base_path = os.getcwd()
    datasets = [
        {
            "name": "colon-cancer",
            "type": "libsvm",
            "path": os.path.join(base_path, "data/libsvm/colon-cancer.bz2"),
            "max_samples": None
        },
        {
            "name": "arcene",
            "type": "uci",
            "path": os.path.join(base_path, "data/uci/arcene_train.data"),
            "label_path": os.path.join(base_path, "data/uci/arcene_train.labels"),
            "max_samples": None
        },
        {
            "name": "dexter",
            "type": "uci",
            "path": os.path.join(base_path, "data/uci/dexter_train.data"),
            "label_path": os.path.join(base_path, "data/uci/dexter_train.labels"),
            "max_samples": None
        },
        {
            "name": "Liver_GSE50579",
            "type": "csv",
            "path": os.path.join(base_path, "data/Liver_GSE50579.csv"),
            "max_samples": None
        },
        {
            "name": "Breast_GSE45827",
            "type": "csv",
            "path": os.path.join(base_path, "data/Breast_GSE45827.csv"),
            "max_samples": None
        },
    ]
    
    # Parameter Search Space
    loss_functions = ["binary_cross_entropy", "smoothed_hinge", "hinge"]
    
    weight_settings = [
        ("extremile", 1.05),
        ("superquantile", 0.15),
        ("esrm", 0.1)
    ]

    for loss_name in loss_functions:
        for weight_name, weight_arg in weight_settings:
            
            output_file = f"results_real_{loss_name}_{weight_name}.csv"
            print(f"\n{'#'*80}\nSTARTING BLOCK: {loss_name} + {weight_name}\nOUTPUT: {output_file}\n{'#'*80}")
            
            # Check if file exists to handle headers
            file_exists = os.path.isfile(output_file)
            
            for ds_info in datasets:
                print(f"\n{'='*60}\nProcessing Dataset: {ds_info['name']}\n{'='*60}")
                
                # 1. Load Data
                X_raw, y_raw = None, None
                if ds_info['type'] == 'csv':
                    X_raw, y_raw = load_csv_data(ds_info['path'])
                elif ds_info['type'] == 'libsvm':
                    # Use dataset specific max_samples if present, else default
                    ms = ds_info.get('max_samples', 2000)
                    X_raw, y_raw = load_libsvm_data(ds_info['path'], max_samples=ms)
                elif ds_info['type'] == 'uci':
                    X_raw, y_raw = load_uci_data(ds_info['path'], ds_info['label_path'])
                        
                if X_raw is None:
                    print(f"Skipping {ds_info['name']} (File not found or error).")
                    continue
                    
                print(f"Data Loaded. Shape: {X_raw.shape}")
                
                # 2. Preprocess
                try:
                    X_train_np, X_test_np, y_train_np, y_test_np = X_raw, X_raw, y_raw, y_raw
                    X_train, y_train = preprocess_data(X_train_np, y_train_np)
                    X_test, y_test = preprocess_data(X_test_np, y_test_np)
                    X_train, y_train = X_train.to(device), y_train.to(device)
                    X_test, y_test = X_test.to(device), y_test.to(device)
                except Exception as e:
                    print(f"Preprocessing failed: {e}")
                    continue
                
                # 3. Compute Max L1 (Lambda Max)
                try:
                    # Initialize temp objective just to compute sigmas
                    temp_obj = rankbasedObjective(X_train, y_train, weight_name, weight_arg, loss_name, l1_reg=0)
                    sigma_array = temp_obj.sigmas.detach().cpu().numpy().reshape(-1)
                    X_np = X_train.cpu().numpy()
                    y_np = y_train.cpu().numpy()
                    
                    sigma_sorted = np.sort(sigma_array)
                    D = -y_np.reshape(-1, 1) * X_np
                    D_sorted = np.sort(D, axis=0) 
                    
                    val1 = np.abs(D_sorted.T @ sigma_sorted)
                    val2 = np.abs(D_sorted.T @ sigma_sorted[::-1])
                    if loss_name == "binary_cross_entropy":
                        l1_reg_max = 0.5 * np.max(np.maximum(val1, val2))
                    else:
                        l1_reg_max = np.max(np.maximum(val1, val2))
                        
                    print(f"l1_reg_max approx: {l1_reg_max:.4e}")
                except Exception as e:
                    print(f"Error computing l1_max: {e}")
                    l1_reg_max = 1.0 # Fallback
                
                dataset_results = []

                if loss_name == "hinge" or loss_name == "smoothed_hinge":
                    l1_regs_factors = [1e-1, 5e-2, 1e-2]
                elif loss_name == "binary_cross_entropy":
                    l1_regs_factors = [2e-1, 7e-2, 3e-2]

                for factor in l1_regs_factors:
                    l1_reg = factor * l1_reg_max
                    print(f"\n--- Testing l1_reg = {factor} * l1_max = {l1_reg:.4e} ---")
                    
                    # Single execution because real data is deterministic
                    try:
                        # A. ALM Solver
                        settings = select_alm_settings(
                            X_train.shape[0], X_train.shape[1], loss_name,
                            l1_reg, l1_reg_max
                        )
                            
                        alm_solver = ripALMSSN(X_train, y_train, weight_name, weight_arg, loss_name, l1_reg=l1_reg, X_test=X_test, y_test=y_test)
                        alm_solver.ripALM(max_iter=300, max_subiter=settings.max_subiter, tol=1e-5, objtol=1e-7,
                                        rho0=settings.rho0, beta0=settings.beta0,
                                        rho_scale=settings.rho_scale, beta_scale=settings.beta_scale,
                                        scale_count=settings.scale_count, verbose=False,
                                        adaptive_beta_rho=settings.adaptive_beta_rho,
                                        adaptive_ratio_base=max(settings.beta0 / settings.rho0, 0.1),
                                        adaptive_ratio_min=0.1, adaptive_ratio_max=3.0,
                                        adaptive_ratio_up=1.25, adaptive_ratio_down=1.1)
                        
                        t_alm = alm_solver.time_array[-1]
                        
                        # Metrics ALM
                        if hasattr(alm_solver, 'w'):
                            w_alm = alm_solver.w
                            nnz_alm = torch.sum(torch.abs(w_alm) > 1e-6).item()
                        else: nnz_alm = 0
                        ssn_iter_alm = sum(alm_solver.ssn_num_history)
                        iter_alm = alm_solver.ALM_iter + 1 if hasattr(alm_solver, 'ALM_iter') else 0
                        
                        if len(alm_solver.primal_fea1_history) > 0:
                            pf1 = alm_solver.primal_fea1_history[-1]
                            pf2 = alm_solver.primal_fea2_history[-1]
                            primal_fea_alm = max(pf1, pf2)
                        else: primal_fea_alm = -1.0
                        
                        if len(alm_solver.dual_fea1_history) > 0:
                            df1 = alm_solver.dual_fea1_history[-1]
                            df2 = alm_solver.dual_fea2_history[-1]
                            df3 = alm_solver.dual_fea3_history[-1]
                            dual_fea_alm = max(df1, df2, df3)
                        else: dual_fea_alm = -1.0
                            
                        if hasattr(alm_solver, 'train_losses') and len(alm_solver.train_losses) > 0:
                            obj_alm = alm_solver.train_losses[-1]
                            if isinstance(obj_alm, torch.Tensor): obj_alm = obj_alm.item()
                        else: obj_alm = -1.0

                        # B. ADMM Dual Solver
                        admm_solver = ripALMSSN(X_train, y_train, weight_name, weight_arg, loss_name, l1_reg=l1_reg, X_test=X_test, y_test=y_test)
                        
                        res_admm = admm_solver.ADMM_loop(tol=1e-5, objtol=1e-7, rho=1, max_iter=30000, verbose=False)
                        # Unpack
                        admm_w = res_admm[2]
                        admm_losses = res_admm[3]
                        admm_pf1 = res_admm[8]
                        admm_pf2 = res_admm[9]
                        admm_df1 = res_admm[10]
                        admm_df2 = res_admm[11]
                        admm_df3 = res_admm[12]
                        t_admm = res_admm[5][-1] if len(res_admm[5]) > 0 else 0.0
                        
                        # Metrics ADMM
                        nnz_admm = torch.sum(torch.abs(admm_w) > 1e-6).item()
                        iter_admm = len(admm_losses)
                        
                        if len(admm_pf1) > 0:
                            primal_fea_admm = max(admm_pf1[-1], admm_pf2[-1])
                        else: primal_fea_admm = -1
                        if len(admm_df1) > 0:
                            dual_fea_admm = max(admm_df1[-1], admm_df2[-1], admm_df3[-1])
                        else: dual_fea_admm = -1
                        if len(admm_losses) > 0:
                            obj_admm = admm_losses[-1]
                            if isinstance(obj_admm, torch.Tensor): obj_admm = obj_admm.item()
                        else: obj_admm = -1
                        ssn_iter_admm = 0 

                        row = {
                            "dataset": ds_info['name'],
                            "loss": loss_name,
                            "weight_func": weight_name,
                            "weight_arg": weight_arg,
                            "l1_factor": factor,
                            "l1_val": l1_reg,
                            
                            "alm_nnz": nnz_alm,
                            "alm_ssn_iter": ssn_iter_alm,
                            "alm_iter": iter_alm,
                            "alm_time": t_alm,
                            "alm_obj": obj_alm,
                            "alm_primal_fea": primal_fea_alm,
                            "alm_dual_fea": dual_fea_alm,
                            
                            "admm_nnz": nnz_admm,
                            "admm_ssn_iter": ssn_iter_admm,
                            "admm_iter": iter_admm,
                            "admm_time": t_admm,
                            "admm_obj": obj_admm,
                            "admm_primal_fea": primal_fea_admm,
                            "admm_dual_fea": dual_fea_admm
                        }
                        
                        dataset_results.append(row)
                        print(f"RES: {ds_info['name']} | Reg {factor} | ALM T={t_alm:.2f} | ADMM T={t_admm:.2f}")

                    except Exception as e:
                        print(f"Error during execution: {e}")
                        import traceback
                        traceback.print_exc()

                # Save results for this dataset immediately (append to file)
                if dataset_results:
                    df = pd.DataFrame(dataset_results)
                    # Helper to append with header only if file is new
                    header_mode = not os.path.isfile(output_file)
                    df.to_csv(output_file, mode='a', header=header_mode, index=False)
                    print(f"Saved {len(dataset_results)} rows to {output_file}")


if __name__ == "__main__":
    run_real_experiments()
