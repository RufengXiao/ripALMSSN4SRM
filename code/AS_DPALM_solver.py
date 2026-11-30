import torch
import numpy as np
import time
from DPALM_solver import ripALMSSN, select_alm_settings
from src.optim.objective import rankbasedObjective
from experiment_protocol import AS_ALM_MAX_ITER, OBJ_TOL, TOL, USE_FIXED_PENALTY_SCHEDULE
from scripts.common.experiment_runtime import alm_arguments

def proj_inf(w, r, b=None):
        """
        Compute the (weighted) projection of the vector w on the ball
        with center 0 and radius r in the sense of ell_{inf} norm.

        Parameters:
        w : torch.Tensor
            Input vector to be projected.
        self.reg : float or torch.Tensor
            The radius of the ball.
        b : float, optional
            The weight of w. If provided, the projection will be weighted.

        Returns:
        torch.Tensor
            The (weighted) projection of the input vector w on the ball
            with center 0 and radius r in the sense of ell_{inf} norm.
        """
        if b is None:
            w = torch.maximum(torch.full_like(w, -r), torch.minimum(torch.full_like(w, r), w))
        else:
            w = torch.maximum(torch.full_like(w, -r * b), torch.minimum(torch.full_like(w, r * b), w))

        return w
    
class AS_NALM_Solver:
    def __init__(self, X, y, options):
        self.X = X  # 维度 (m, n)
        self.y = y  # 维度 (m,)
        self.D = -y.unsqueeze(1) * X  # 维度 (m, n)
        self.m, self.n = self.D.shape
        self.options = options
        
        # 提取参数
        self.tol = options.get('tol', 1e-5)
        self.max_itersub = options.get('maxitersub', 100)
        self.loss = options.get('loss', 'hinge')
        self.weight_function = options.get('weight_function', 'erm')
        self.weight_function_arg = options.get('weight_function_arg', {})
        self.l1_regs = options.get('l1_regs', [0.01])
        self.l1_max = options.get('l1_max')
        # AS solves reduced active-set problems, but the ALM schedule should
        # classify difficulty using the original feature dimension.
        self.problem_dim = options.get('problem_dim', self.n)
        self.obj_evaluator = rankbasedObjective(X, y, self.weight_function, self.weight_function_arg, \
                                            loss=self.loss, l1_reg=0)
        self.sigma_array = self.obj_evaluator.sigmas.reshape(-1)
        
    def solve_path(self, first_index_num=300):
        len_reg = len(self.l1_regs)
        n = self.n
        m = self.m
        
        # 初始化输出
        W_path = torch.zeros((n, len_reg), dtype=torch.float64)
        U_path = torch.zeros((m, len_reg), dtype=torch.float64)
        # --- 初始特征筛选 (Initial Sieving) ---
        print("\n=== Starting Adaptive Sieving NALM Solver ===")
        print(f"loss: {self.loss}, weight_function: {self.weight_function}, weight_function_arg: {self.weight_function_arg}")

        print("Selecting initial active features...")
        s = torch.abs(self.X.T @ self.y) / (torch.norm(self.X, dim=0) * torch.norm(self.y) + 1e-16) 
        n_index = first_index_num # int(np.ceil(np.sqrt(n)))
        s_sorted, _ = torch.sort(s, descending=True)
        idx_threshold = min(max(0, n_index - 1), len(s_sorted) - 1)
        s_num = s_sorted[idx_threshold]
        
        indexIb = (s >= s_num) # 激活集索引 (Boolean mask)
        
        print(f"  Initial active features count: {torch.sum(indexIb).item()}/{n}")
        
        # 初始化变量
        w_full = torch.zeros(n, dtype=torch.float64)
        u_new = torch.zeros(m, dtype=torch.float64)
        # 统计信息
        stats = {
            'times': [],
            'iters': [],
            'nnzs': [],
            'active_sizes': [],
            'objs': [],
            'full_kkt': [],
            'screening_residuals': [],
            'screening_converged': [],
        }

        for i, l1_reg in enumerate(self.l1_regs):
            print(f"\n[Path] Lambda index {i+1}/{len_reg}, Lambda = {l1_reg:.4e}")
            
            if i > 0:
                indexIb = (W_path[:, i-1] != 0)
                print(f"  [Re-init] Active set reset to previous nnz: {torch.sum(indexIb).item()}")
            
            start_time = time.time()
            
            # --- 内部 Adaptive Sieving 循环 ---
            final_itersub = 0
            for itersub in range(self.max_itersub):
                final_itersub = itersub
                # 获取当前激活的子矩阵
                active_idx = torch.where(indexIb)[0]
                X_part = self.X[:, active_idx] # 维度 (m, |active_idx|)
                y_part = self.y  # 维度 (m,)
                
                alm_solver = ripALMSSN(X_part,y_part, self.weight_function, self.weight_function_arg, \
                                       loss=self.loss, l1_reg=l1_reg, X_test=X_part, y_test=y_part,
                                       objective_multiplier=self.m)
                
                kwargs = alm_arguments(self.m, self.problem_dim, self.loss, l1_reg, self.l1_max,
                    dict(alm_max_iter=AS_ALM_MAX_ITER, tol=TOL, objtol=OBJ_TOL),
                    objective_multiplier=self.m)
                # Restricted solves use the original dimension for this safeguard.
                from DPALM_solver import resolve_bce_newton_activation
                kwargs['bce_newton_activation'] = resolve_bce_newton_activation(
                    self.loss, self.problem_dim, None, self.weight_function)
                alm_solver.ripALM(**kwargs)
                w_part = alm_solver.w  # 仅子集解
                u_new = alm_solver.u / alm_solver.objective_multiplier
                
                # 更新全量 x
                w_full = torch.zeros(n, dtype=torch.float64)
                w_full[active_idx] = w_part
                
                # --- 计算 KKT 残差与筛选条件 ---
                DTu = self.D.T @ u_new
                proj_inf_val = proj_inf(w_full - DTu, l1_reg)
                
                # Res = || DTu + Proj_inf(w_full - DTu, lambda) ||
                res_val = torch.norm(DTu + proj_inf_val) / (1 + torch.norm(w_full) + torch.norm(DTu))

                print(f"  SubIter {itersub}: Res = {res_val:.2e}, Active Features = {len(active_idx)}")
                print(f"    Non-zero Coefficients: {torch.sum(w_full != 0).item()}")

                if res_val < self.tol:
                    break
                
                # --- 扩展激活集 (Sieving Step) ---
                # 识别不在激活集中但违反 KKT 条件的特征
                cons1 = self.tol / np.sqrt(2 * (n - len(active_idx) + 1e-6))
                indexI = ~indexIb
                # 筛选条件: abs(DTu + proj_inf_val) / (1 + ||w_full|| + ||DTu||) > cons1
                violators = indexI & (torch.abs(DTu + proj_inf_val) / (1 + torch.norm(w_full) + torch.norm(DTu)) > cons1)
                
                if not torch.any(violators):
                    break
                    
                indexIb = indexIb | violators # 合并新特征

            # 记录结果
            end_time = time.time()
            W_path[:, i] = w_full
            U_path[:, i] = u_new
            self.obj_evaluator.l1_reg = l1_reg
            obj_val = self.obj_evaluator.get_arrogate_loss(w_full)
            print(f"    Objective Value: {obj_val:.6e}")
            # 保存统计信息
            stats['times'].append(end_time - start_time)
            stats['iters'].append(final_itersub + 1)
            stats['nnzs'].append(torch.sum(w_full != 0).item())
            stats['active_sizes'].append(torch.sum(indexIb).item())
            stats['objs'].append(obj_val)
            # Complete the restricted dual state on inactive coordinates and
            # audit the returned full model without changing the sieving rule.
            DTu = self.D.T @ u_new
            xi1 = -DTu.clone()
            xi1[active_idx] = alm_solver.xi1 / alm_solver.objective_multiplier
            xi2 = alm_solver.xi2 / alm_solver.objective_multiplier
            z = alm_solver.z
            Dw = self.D @ w_full
            residuals = (
                torch.norm(-DTu - xi1) / (1 + torch.norm(DTu) + torch.norm(xi1)),
                torch.norm(u_new - xi2) / (1 + torch.norm(u_new) + torch.norm(xi2)),
                torch.norm(Dw - z) / (1 + torch.norm(Dw) + torch.norm(z)),
                torch.norm(xi1 - proj_inf(w_full + xi1, l1_reg))
                / (1 + torch.norm(xi1) + torch.norm(w_full)),
                torch.norm(z - alm_solver.prox_f(z + xi2, rho=1 / alm_solver.objective_multiplier))
                / (1 + torch.norm(z) + torch.norm(xi2)),
            )
            stats['full_kkt'].append(max(float(v) for v in residuals))
            stats['screening_residuals'].append(float(res_val))
            stats['screening_converged'].append(float(res_val < self.tol))
            
        return W_path, U_path, stats
