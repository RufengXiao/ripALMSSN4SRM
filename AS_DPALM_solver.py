import torch
import numpy as np
import time
from sklearn.feature_selection import mutual_info_classif
from DPALM_solver import ripALMSSN, select_alm_settings
from src.optim.objective import rankbasedObjective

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
        obj_history = []

        # --- 初始特征筛选 (Initial Sieving) ---
        print("\n=== Starting Adaptive Sieving NALM Solver ===")
        print(f"loss: {self.loss}, weight_function: {self.weight_function}, weight_function_arg: {self.weight_function_arg}")

        print("Calculating mutual information for initial sieving...")
        # Check if tensor, convert to numpy
        # X_np = self.X.cpu().numpy() if isinstance(self.X, torch.Tensor) else self.X
        # y_np = self.y.cpu().numpy() if isinstance(self.y, torch.Tensor) else self.y
        # # mutual_info_classif requires 1D y
        # if y_np.ndim > 1: y_np = y_np.ravel()
        
        # mi = mutual_info_classif(X_np, y_np, random_state=42)
        # s = |<X_i, y>| / (||X_i|| * ||y||)
        s = torch.abs(self.X.T @ self.y) / (torch.norm(self.X, dim=0) * torch.norm(self.y) + 1e-16) 
        n_index = first_index_num # int(np.ceil(np.sqrt(n)))
        s_sorted, _ = torch.sort(s, descending=True)
        # s_num = s_sorted[n_index]
        idx_threshold = min(max(0, n_index - 1), len(s_sorted) - 1)
        s_num = s_sorted[idx_threshold]
        
        indexIb = (s >= s_num) # 激活集索引 (Boolean mask)
        
        # # 使用第一个 l1_reg 全量问题的解的 w 的非零位置作为激活集 index 启动
        # print("Initialization: Solving full problem with the first l1_reg...")
        # if self.loss == "hinge":
        #     rho0 = max(50 * self.l1_regs[0], 20)
        #     beta0 = max(50 * self.l1_regs[0], 5)
        #     rho_scale = 2
        #     beta_scale = 1
        #     scale_count = 1
        #     max_subiter = 15
        # else:
        #     rho0 = max(20 * self.l1_regs[0], 20)
        #     beta0 = max(20 * self.l1_regs[0], 5)
        #     rho_scale = 3
        #     beta_scale = 1
        #     scale_count = 2
        #     max_subiter = 15
        # alm_solver_init = ripALMSSN(self.X, self.y, self.weight_function, self.weight_function_arg, 
        #                             loss=self.loss, l1_reg=self.l1_regs[0], X_test=self.X, y_test=self.y)
        
        # alm_solver_init.ripALM(max_iter=100, max_subiter=max_subiter, tol=1e-5, objtol=1e-8, rho0=rho0, beta0=beta0, 
        #                               rho_scale=rho_scale, beta_scale=beta_scale, 
        #                               scale_count=scale_count, verbose=False)
        
        # w_init = alm_solver_init.w
        # indexIb = (w_init != 0) # 激活集索引 (Boolean mask)
        # # 随机从 indexIb 里选 first_index_num 个作为新的 indexIb
        # true_indices = torch.where(indexIb)[0]
        # if len(true_indices) > first_index_num:
        #     perm = torch.randperm(len(true_indices))
        #     selected_indices = true_indices[perm[:first_index_num]]
        #     indexIb = torch.zeros_like(indexIb, dtype=torch.bool)
        #     indexIb[selected_indices] = True

        print(f"  Initial active features count: {torch.sum(indexIb).item()}/{n}")
        
        # 初始化变量
        w_full = torch.zeros(n, dtype=torch.float64)
        u_new = torch.zeros(m, dtype=torch.float64)
        z_new = torch.zeros(m, dtype=torch.float64)

        # 统计信息
        stats = {
            'times': [],
            'iters': [],
            'nnzs': [],
            'active_sizes': [],
            'objs': []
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
                
                # --- 调用你提供的 NALM 求解器 (ripALMSSN) ---
                # 注意：此处需根据你的类定义映射参数
                # 假设 ripALMSSN 接受子特征矩阵
                alm_solver = ripALMSSN(X_part,y_part, self.weight_function, self.weight_function_arg, \
                                       loss=self.loss, l1_reg=l1_reg, X_test=X_part, y_test=y_part)
                
                # 运行 ALM 循环
                # 这里根据你给出的代码片段调用
                settings = select_alm_settings(
                    self.m, self.problem_dim, self.loss, l1_reg, self.l1_max
                )
                rho0 = settings.rho0
                beta0 = settings.beta0
                rho_scale = settings.rho_scale
                beta_scale = settings.beta_scale
                scale_count = settings.scale_count
                max_subiter = settings.max_subiter
                alm_solver.ripALM(max_iter=100, max_subiter=max_subiter, tol=1e-5, objtol=1e-7, 
                                  rho0=rho0, beta0=beta0, rho_scale=rho_scale, beta_scale=beta_scale, \
                                  scale_count=scale_count, verbose=True,
                                  adaptive_beta_rho=settings.adaptive_beta_rho,
                                  adaptive_ratio_base=max(beta0 / rho0, 0.1),
                                  adaptive_ratio_min=0.1, adaptive_ratio_max=3.0,
                                  adaptive_ratio_up=1.25, adaptive_ratio_down=1.1)
                # alm_w, alm_time_array, alm_train_losses, alm_train_acc_array, alm_test_losses, alm_test_acc_array, \
                #     alm_ssn_num_history, alm_line_search_history = alm_solver.final_res()
                
                # 获取子问题解
                # 假设 final_res 返回 (w, ...)
                w_part = alm_solver.w  # 仅子集解
                u_new = alm_solver.u  
                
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
            
        return W_path, U_path, stats
