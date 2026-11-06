import pandas as pd
import numpy as np
import torch
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.datasets import load_svmlight_file
from scipy.sparse import csr_matrix
from src.optim.objective import rankbasedObjective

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
        # Fallback if class not found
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
        uniques = np.unique(y)
        if set(uniques) == {1, 2}:
            y[y == 2] = -1
        elif set(uniques) == {0, 1}:
            y[y == 0] = -1
        
        # Ensure labels are exactly -1 and 1
        y[y != 1] = -1
            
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
    try:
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
    except Exception as e:
        print(f"Error loading UCI file: {e}")
        return None, None
        
    # Label processing
    y[y != 1] = -1
    
    if max_samples and X.shape[0] > max_samples:
        indices = np.random.choice(X.shape[0], max_samples, replace=False)
        X = X[indices]
        y = y[indices]
        
    return X, y

def preprocess_data(X, y):
    if X is None: return None, None
    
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

def load_real_data_general(dataset_name):
    base_path = "."
    datasets = [
        {
            "name": "colon-cancer",
            "type": "libsvm",
            "path": "data/libsvm/colon-cancer.bz2",
            "max_samples": None
        },
        {
            "name": "arcene",
            "type": "uci",
            "path": "data/uci/arcene_train.data",
            "label_path": "data/uci/arcene_train.labels",
            "max_samples": None
        },
        {
            "name": "dexter",
            "type": "uci",
            "path": "data/uci/dexter_train.data",
            "label_path": "data/uci/dexter_train.labels",
            "max_samples": None
        },
        {
            "name": "Liver_GSE50579",
            "type": "csv",
            "path": "data/Liver_GSE50579.csv",
            "max_samples": None
        },
        {
            "name": "Breast_GSE45827",
            "type": "csv",
            "path": "data/Breast_GSE45827.csv",
            "max_samples": None
        },
         {
            "name": "leu",
            "type": "libsvm",
            "path": "data/libsvm/leu.bz2", 
            "max_samples": None
        },
    ]

    ds_info = next((d for d in datasets if d["name"] == dataset_name), None)
    if not ds_info:
        print(f"Dataset {dataset_name} not found in configuration.")
        return None, None

    # Resolve paths
    def get_valid_path(rel_path):
        # 1. Try direct relative path
        p = os.path.join(base_path, rel_path)
        if os.path.exists(p): return p
        # 2. Try inside project folder (if running from workspace root)
        # Try finding the directory in current path
        current_dir = os.path.basename(os.getcwd())
        p = os.path.join(base_path, current_dir, rel_path)
        if os.path.exists(p): return p
        
        # Legacy fallback
        p = os.path.join(base_path, "ripALM_SRM_v6.0", rel_path)
        if os.path.exists(p): return p
        
        # 3. Try parent folder (if running from subdirectory)
        p = os.path.join("..", rel_path)
        if os.path.exists(p): return p
        
        return None

    data_path = get_valid_path(ds_info['path'])
    if not data_path:
        print(f"File not found: {ds_info['path']}")
        return None, None
        
    label_path = None
    if 'label_path' in ds_info:
        label_path = get_valid_path(ds_info['label_path'])
        if not label_path:
             print(f"Label file not found: {ds_info['label_path']}")
             return None, None

    X_raw, y_raw = None, None
    if ds_info['type'] == 'csv':
        X_raw, y_raw = load_csv_data(data_path)
    elif ds_info['type'] == 'libsvm':
        ms = ds_info.get('max_samples', None)
        X_raw, y_raw = load_libsvm_data(data_path, max_samples=ms)
    elif ds_info['type'] == 'uci':
        X_raw, y_raw = load_uci_data(data_path, label_path, max_samples=ds_info.get('max_samples'))
        
    return preprocess_data(X_raw, y_raw)

def calculate_l1_reg_max(X_train, y_train, weight_function, weight_function_arg, loss):
    # --- RECALCULATE PARAMETERS FOR REAL DATA ---
    # Need to re-instantiate objective to update sigmas based on new data size
    objective = rankbasedObjective(X_train, y_train, weight_function, weight_function_arg, loss, l1_reg=0)
    sigma_array = objective.sigmas.reshape(-1).detach().numpy()
    X_train_np = X_train.detach().numpy()
    y_train_np = y_train.detach().numpy()

    if loss == "binary_cross_entropy":
        D = - y_train_np.reshape(-1, 1) * X_train_np
        sigma_sorted = np.sort(sigma_array.flatten())
        D_sorted = np.sort(D, axis=0)
        l1_reg_max = 0.5 * np.max(np.maximum(
            np.abs(D_sorted.T @ sigma_sorted),
            np.abs(D_sorted.T @ sigma_sorted[::-1])
        ))
    elif loss == "hinge":
        D = - y_train_np.reshape(-1, 1) * X_train_np
        sigma_sorted = np.sort(sigma_array.flatten())
        D_sorted = np.sort(D, axis=0)
        l1_reg_max = np.max(np.maximum(
            np.abs(D_sorted.T @ sigma_sorted),
            np.abs(D_sorted.T @ sigma_sorted[::-1])
        ))
    elif loss == "smoothed_hinge":
        D = - y_train_np.reshape(-1, 1) * X_train_np
        sigma_sorted = np.sort(sigma_array.flatten())
        D_sorted = np.sort(D, axis=0)
        l1_reg_max = np.max(np.maximum(
            np.abs(D_sorted.T @ sigma_sorted),
            np.abs(D_sorted.T @ sigma_sorted[::-1])
        ))
    else:
        l1_reg_max = 0.0 # Default fallback
        print(f"Warning: Unknown loss function {loss} for l1_reg_max calculation.")

    return l1_reg_max
