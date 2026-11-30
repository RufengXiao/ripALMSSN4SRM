import torch
import math
import time
from dataclasses import dataclass
from src.optim.objective import rankbasedObjective
from src.util.linear_algebra import generate_ICform, generate_hingeSMW_H, matvec_ICform, \
    generate_VIinv, generate_SC1_J, apply_VIinv
from src.util.calculate_acc import calculate_accuracy
from src.util.PAVA import run_PAVA
from src.util.PSQMR_solver import psqmr
from typing import Optional, Tuple


def resolve_bce_newton_activation(loss: str, num_feature: int,
                                  activation: Optional[float],
                                  weight_function: Optional[str] = None) -> float:
    """Select the established safeguard for high-dimensional, non-SQ BCE."""
    if activation is None:
        activation = (0.5 if loss == "binary_cross_entropy" and num_feature >= 20_000
                      and weight_function != "superquantile" else 0.0)
    if not math.isfinite(float(activation)) or activation < 0:
        raise ValueError("bce_newton_activation must be finite and nonnegative")
    return float(activation)


@dataclass(frozen=True)
class ALMSettings:
    """Shared ALM policy for real and synthetic experiments."""

    rho0: float
    beta0: float
    rho_scale: float
    beta_scale: float
    scale_count: int
    max_subiter: int
    adaptive_beta_rho: bool
    large_dimension: bool
    difficult_band: bool


def select_alm_settings(
    n: int,
    d: int,
    loss: str,
    l1_reg: float,
    lambda_scale_reference: Optional[float] = None,
    large_dimension_threshold: int = 20_000,
) -> ALMSettings:
    """Select the common ALM starting policy used by the experiments.

    The manuscript summarizes the penalty choices but does not prescribe a
    complete update schedule.  The released experiments therefore retain the
    established residual-triggered update and recovery policy.  The optional
    adaptive branch is based only on dimension, loss, and normalized lambda;
    it never depends on case, risk type, or dataset name.
    """
    del n
    if loss == "hinge":
        rho0 = max(50.0 * l1_reg, 20.0)
        beta0 = max(50.0 * l1_reg, 5.0)
        return ALMSettings(rho0, beta0, 2.0, 1.0, 1, 15, False,
                           d >= large_dimension_threshold, False)

    rho0 = max(20.0 * l1_reg, 20.0)
    beta0 = max(20.0 * l1_reg, 5.0)
    large_dimension = d >= large_dimension_threshold
    normalized_l1 = (
        l1_reg / max(float(lambda_scale_reference), torch.finfo(torch.float64).eps)
        if lambda_scale_reference else None
    )
    difficult_band = bool(
        large_dimension
        and normalized_l1 is not None
        and (
            loss == "binary_cross_entropy"
            or (loss == "smoothed_hinge" and normalized_l1 >= 0.05)
        )
    )
    if difficult_band:
        return ALMSettings(rho0, beta0, 2.0, 1.0, 2, 15, True,
                           large_dimension, True)
    return ALMSettings(rho0, beta0, 3.0, 1.0, 2, 15, False,
                       large_dimension, False)

class ripALMSSN:
    def __init__(self, X, y, weight_function="extremile", weight_function_arg=None, loss="hinge", l1_reg=None, n_class=None,
                 u0=None, w0=None,z0=None, X_test=None, y_test=None,
                 objective_multiplier=1.0):
        self.loss = loss
        self.weight_function = weight_function
        self.weight_function_arg = weight_function_arg
        self.num_row, self.num_feature = X.shape
        self.In = torch.eye(self.num_row, dtype=X.dtype, device=X.device)
        self.en = torch.ones(self.num_row, dtype=X.dtype, device=X.device)
        self.zeron = torch.zeros(self.num_row, dtype=X.dtype, device=X.device)

        self.u0 = u0
        self.w0 = w0
        self.z0 = z0
        self.objective_multiplier = float(objective_multiplier)
        if not math.isfinite(self.objective_multiplier) or self.objective_multiplier <= 0:
            raise ValueError("objective_multiplier must be positive and finite")
        # Evaluators and stopping use F.  Only f, g and their proximal maps
        # use the internally scaled objective. Warm solver states stay internal.
        self.normalized_lambda = float(l1_reg)
        self.reg = self.normalized_lambda * self.objective_multiplier
        self.normalized_monitor_seconds = 0.0
        self.tau = 0.05

        if loss == "hinge" or loss == "smoothed_hinge":
            self.maxrho = 1e5
            self.minbeta = 1e-5
        else:
            self.maxrho = 1e5
            self.minbeta = 1e-5

        # Objective setup
        self.objective = rankbasedObjective(X, y, weight_function, weight_function_arg, loss, l1_reg=l1_reg, n_class=n_class)
        self.D = -y[:, None] * X
        self.D = self.D.double()
        self.Dnorm = torch.norm(self.D)
        # self.D = self.D @ torch.diag(1.0 / norm_mat)  # 按列标准化
        self.sigma_array = self.objective.sigmas.reshape(-1) * self.objective_multiplier
        self.sigma_array_cpu = self.sigma_array.detach().cpu().contiguous().to(torch.float64)
        
        if weight_function == "superquantile":
            indexset = torch.where(self.sigma_array == 0)[0]
            self.firstnozeroindex = indexset[-1] + 1 if len(indexset) > 0 else 0     
            
        self.line_search_iterations = 0
        
        self.test_objective = None
        if X_test is not None and y_test is not None:
            self.test_objective = rankbasedObjective(X_test, y_test, weight_function, weight_function_arg, loss, l1_reg=l1_reg, n_class=n_class)
        
        # store time for analysis
        self.PAVA_total_time = 0.0
        self.findstep_total_time = 0.0
        self.equation_total_time = 0.0
        self.solve_inv_time = 0.0
        
        self.store = True

    def _init_loss_matrices(self, loss, X):
        """Build optional dense loss matrices on explicit request.

        The active ALM path uses PAVA/SMW operators directly, so these dense
        matrices are intentionally not built during solver construction.
        """
        if loss == "binary_cross_entropy" or loss == "smoothed_hinge":
            self.B = torch.zeros(self.num_row-1, self.num_row, dtype=X.dtype, device=X.device)
            for i in range(self.num_row-1):
                self.B[i, i] = 1
                self.B[i, i+1] = -1
            self.BBTinv = torch.linalg.inv(self.B @ self.B.t())
            self.BTBBTinvB = self.B.t() @ self.BBTinv @ self.B
        elif loss == "hinge":
            self.C = torch.zeros(self.num_row, self.num_row, dtype=X.dtype, device=X.device)
            for i in range(self.num_row):
                self.C[i, i] = -1
                if i > 0:
                    self.C[i, i-1] = 1

    def final_res(self, need_log=True, need_test=True):
        if not self.store:
            raise ValueError("The results are not stored, please call start_store() before main_loop().")
        
        if need_log:
            return self._get_final_results(need_test)
        return self.w, self.lam, self.rho

    def _get_final_results(self, need_test):
        """Return the final results."""
        if need_test and self.test_objective is not None:
            return self.w, self.time_array, self.train_losses, self.train_acc_array, self.test_losses, self.test_acc_array, self.ssn_num_history, self.line_search_history
        return self.w, self.time_array, self.train_losses, self.train_acc_array
        
    def f(self, z, sortdone=False):
        if not sortdone:
            z = torch.sort(z.clone()).values
        if self.loss == "hinge":
            return torch.sum(self.sigma_array * torch.maximum(self.zeron, 1 + z))
        elif self.loss == "smoothed_hinge":
            temp = self.zeron.clone()
            mask1 = z > 0
            mask2 = (z <= 0) & (z > -1)
            temp[mask1] = 0.5 + z[mask1]
            temp[mask2] = 0.5 * (1 + z[mask2])**2
            return torch.sum(self.sigma_array * temp)
        elif self.loss == "binary_cross_entropy":
            temp = self.zeron.clone()
            mask = z < 0
            temp[mask] = torch.log1p(torch.exp(z[mask]))
            temp[~mask] = z[~mask] + torch.log1p(torch.exp(-z[~mask]))
            return torch.sum(self.sigma_array * temp)
        else:
            raise ValueError("Unsupported loss function type")

    def g(self, w):
        return self.reg * torch.sum(torch.abs(w))

    def proj_inf(self, w, r, b=None):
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
    
    def prox_f(self, x, rho=None, need_sort=False):
        if rho is None:
            rho = self.rho
        sort_index = torch.argsort(x)
        sorted_x = x[sort_index]
        
        PAVA_solve_start = time.time()
        if self.loss == "hinge":
            indexset = torch.where(sorted_x < -1)[0]
            if len(indexset) == 0:
                k_0 = -1
            else:
                k_0 = indexset[-1].item()
                

            pav_res, Iset = run_PAVA(self.sigma_array_cpu[k_0+1:], 
                                     sorted_x[k_0+1:].detach().cpu().contiguous().to(torch.float64), 
                                     float(1 / rho), self.loss, self.weight_function,
                                        int(max(self.firstnozeroindex - (k_0+1),0)) if self.weight_function == 'superquantile' else 0,
                                        True)
            
            pav_res = torch.cat((sorted_x[:k_0+1], pav_res))
            if k_0 < self.num_row - 1 and pav_res[k_0+1] == -1:
                Iset.insert(0, 0)
        else:
            pav_res, Iset = run_PAVA(self.sigma_array_cpu,
                                                  sorted_x.detach().cpu().to(torch.float64),
                                                  float(1 / rho), self.loss, self.weight_function,
                                                  int(self.firstnozeroindex) if self.weight_function == 'superquantile' else 0,
                                                  True)
            k_0 = None
        self.PAVA_total_time += time.time() - PAVA_solve_start
        
        if need_sort:
            return pav_res, sort_index, sorted_x, k_0, Iset
        else:
            res = self.zeron.clone()
            res[sort_index] = pav_res
            
            return res
    
    def prox_g(self, x, rho=None):
        # return torch.sign(x) * torch.maximum(torch.abs(x) - self.reg * self.rho, torch.zeros_like(x))
        if rho is None:
            rho = self.rho
        return x - self.proj_inf(x, self.reg * rho)

    def J_prox_g(self, x, tol=1e-12):
        one_index = torch.where(torch.abs(x) > self.reg * self.rho)[0]
        Jprox_g = torch.zeros(self.num_feature, self.num_feature, dtype=x.dtype, device=x.device)
        Jprox_g[one_index, one_index] = 1
        return Jprox_g

    def findstep(self,
                x1_sub: torch.Tensor,
                x2_sub: torch.Tensor,
                w: torch.Tensor,
                z: torch.Tensor,
                u0: torch.Tensor,
                u_old: torch.Tensor,
                du: torch.Tensor,  # the Newton direction
                gradphi: torch.Tensor,  # the negative gradient direction
                Ly0: float,  # the negative objective value of subproblem at u0 in the manuscript
                tol: float,
                sort_index: tuple,
                Iset: tuple,
                k_0: int,
                debug: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int, float, torch.Tensor, torch.Tensor, float, int, torch.Tensor, float]:

        printlevel = 0
        eps = torch.finfo(torch.float64).eps
        
        # Use provided tol if reasonable, else default
        # refined maxit calculation
        maxit = math.ceil(math.log(1.0 / (tol + eps)) / math.log(2.0))
        
        c1 = 1e-4
        c2 = 0.9
        
        Ly = None
        g0 = torch.dot(du, gradphi).item()
        DTdu = self.D.t() @ du

        tmp1 = self.rho * DTdu
        tmp2 = self.rho * du
        tmp3 = (self.beta / self.rho) * torch.dot(du, du).item()
        tmp4 = (self.beta / self.rho) * torch.dot(du, (u0 - u_old)).item()

        normdelu = 0.0
        maxiterfs = 0

        # Optimization: Use no_grad for line search calculations
        with torch.no_grad():
            if g0 <= 0:
                if printlevel:
                    print(f"\n Need an ascent direction, {g0:e}")
                
                # Return current point (step size 0)
                u = u0.clone()
                w_new = w.clone()
                z_new = z.clone()
                # Re-evaluate or copy necessary structures? 
                # Actually if step is 0, we can return the input states.
                # However, the caller expects x1_snew etc. 
                x1_snew = x1_sub.clone()
                x2_snew = x2_sub.clone()
                xp_new = self.proj_inf(x1_snew, self.rho)
                Ly = Ly0
                normdelu = torch.norm(u - u_old).item()
                # Note: returning input sort_index/Iset/k_0 as no change
                # We need Pz_new corresponding to z_new[sort_index], which is z[sort_index]
                Pz_new = z[sort_index]
                return u, w_new, z_new, 0.0, 0, x1_snew, x2_snew, Ly, xp_new, sort_index, Iset, k_0, Pz_new

            alpha = 1.0
            # Midpoint bracketing is the fixed line-search rule used by the
            # released experiments.
            alpconst = 0.5
            
            LB = 0.0
            UB = 1.0
            gLB = g0
            gUB = 0.0 # Will be set in loop
            
            for iter_cnt in range(1, maxit + 1):
                if iter_cnt > 1:
                    alpha = alpconst * (LB + UB)

                u = u0 + alpha * du
                
                # In-place optimizations or direct compute
                x1_snew = x1_sub - alpha * tmp1
                xp_new = self.proj_inf(x1_snew, self.rho * self.reg)
                x2_snew = x2_sub + alpha * tmp2

                w_new = x1_snew - xp_new
                Pz_new, sort_index_new, sorted_x, k_0_new, Iset_new = self.prox_f(x2_snew, self.rho, need_sort=True)
                
                z_new = torch.zeros_like(z)
                z_new[sort_index_new] = Pz_new

                galp = (torch.dot(DTdu, w_new) - torch.dot(du, z_new) - alpha * tmp3 - tmp4).item() 

                # Helper to compute Ly only when needed
                def compute_Ly():
                    normdelu_val = torch.norm(u - u_old).item()
                    Mf = self.f(Pz_new, sortdone=True) + 1 / (2.0 * self.rho) * torch.sum((x2_snew-z_new)**2)
                    Mg = self.g(w_new) + 1 / (2.0 * self.rho) * torch.sum(xp_new**2)
                    Ly_val = (-(1 / (2 * self.rho)) * ((torch.sum(x1_snew ** 2) + torch.sum(x2_snew ** 2)))
                            - (self.beta / (2 * self.rho)) * (normdelu_val ** 2)) + Mf + Mg
                    return Ly_val

                # Check 1: If alpha=1 and direction is still ascent (or not reversed sign), accept it.
                # Logic: Concave function, if g(0)>0 and g(1)>0, then we haven't passed the peak, 
                # or we are on the rising slope. Since max step is 1, we take it.
                if iter_cnt == 1:
                    gUB = galp
                    if gLB * gUB > 0: 
                        if printlevel: print('|', end='')
                        Ly = compute_Ly()
                        return u, w_new, z_new, alpha, iter_cnt, x1_snew, x2_snew, Ly, xp_new, sort_index_new, Iset_new, k_0_new, Pz_new

                # Check 2: Strong Wolfe (approx) / Curvature condition
                if abs(galp) < c2 * abs(g0):
                    Ly = compute_Ly()
                    # Check 3: Armijo / Sufficient Increase
                    if (Ly - Ly0 - c1 * alpha * g0) > -1e-8 / max(1.0, abs(Ly0)):
                        if printlevel: print(':', end='')
                        return u, w_new, z_new, alpha, iter_cnt, x1_snew, x2_snew, Ly, xp_new, sort_index_new, Iset_new, k_0_new, Pz_new

                if galp * gUB < 0:
                    LB = alpha
                    gLB = galp
                elif galp * gLB < 0:
                    UB = alpha
                    gUB = galp

            if iter_cnt == maxit:
                maxiterfs = 1

            if printlevel:
                print('m', end='')

            Ly = compute_Ly()

            return u, w_new, z_new, alpha, iter_cnt, x1_snew, x2_snew, Ly, xp_new, sort_index_new, Iset_new, k_0_new, Pz_new

    def semismooth_newton(self, u0, z, w, x, max_iter=20, verbose=False, debug=False,
                          trace=False, smw_cholesky=False, findstep_tol=1e-4,
                          linear_solver_mode="auto", bce_newton_activation=0.0):
        bce_newton_activation = resolve_bce_newton_activation(
            self.loss, self.num_feature, bce_newton_activation,
            self.weight_function)
        u = u0.clone()
        z0 = z.clone()
        w0 = w.clone()
        obj_history = []
        grad_norm_history = []
        step_size_history = []
        linesearch_steps_history = []
        linesearch_count = 0
        solve_ok_history = []
        linsolver_history = [] if trace else None
        active_set_history = [] if trace else None
        Iset_size_history = [] if trace else None
        equation_time_history = [] if trace else None
        findstep_time_history = [] if trace else None
        iteration_trace = [] if trace else None

        def solve_linear_system(matrix, rhs):
            if smw_cholesky:
                try:
                    factor, info = torch.linalg.cholesky_ex(matrix)
                    if int(info.item()) == 0:
                        return torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)
                except RuntimeError:
                    pass
            return torch.linalg.solve(matrix, rhs)
        
        pava_start_time = self.PAVA_total_time
        x2_sub = self.rho * u + z0
        Pz, sort_index, sorted_x, k_0, Iset = self.prox_f(x2_sub, self.rho, need_sort=True)
        initial_pava_time = self.PAVA_total_time - pava_start_time
        z = self.zeron.clone()
        z[sort_index] = Pz
        x1_sub = w0 - self.rho * self.D.t() @ u
        xp_new = self.proj_inf(x1_sub, self.rho * self.reg)
            
        Mf = self.f(Pz, sortdone=True) + 1 / (2.0 * self.rho) * torch.sum((x2_sub-z)**2)
        w = x1_sub - xp_new
        Mg = self.g(w) + 1 / (2.0 * self.rho) * torch.sum(xp_new**2)
        normdelu_sq = torch.sum((u - u0)**2).item()
        Ly = (-(1 / (2 * self.rho)) * ((torch.sum(x1_sub ** 2) + torch.sum(x2_sub ** 2)))
                    - (self.beta / (2 * self.rho)) * normdelu_sq) + Mf + Mg
        gradphi = self.D @ w - z -  self.beta / self.rho * (u - u0) # - gradient of phi
        grad_norm = torch.norm(gradphi)
        obj_history.append(-Ly)
        grad_norm_history.append(grad_norm)
        d = self.zeron.clone()
        Pd = self.zeron.clone()
        
        bad_flag = False
        bad_subproblem_flag = 0 # 0: normal, 1: hard/stagnated (use result), 2: exploded (discard result)
        good_terminate_flag = False

        if verbose:
            header = (
                f"{'SSN iter':<9} | {'Lf obj':<12} | {'Lf grad_norm':<12} | {'k_0':<5} | {'|Iset|':<7} | {'ls_stepsize':<8} | "
                f"{'ls_count':<9} | {'iteration_time (s)':<14} | {'linsolver':<8} | {'equation_time (s)':<14} | {'equation_time (%)':<6}"
            )
            print(header)
            print("-" * len(header))
            print(f"{0:9d} | {-Ly:.6f} | {grad_norm:.6e} | {'N/A':5} | {'N/A':6} | {'N/A':10} | {'N/A':8} | {'N/A':6} | {'N/A':3} | {'N/A':6} | {'N/A':6}")

        i = 0
        while True:
            iter_start_time = time.time()
            pava_before = self.PAVA_total_time
            # Check for gradient explosion or extreme values early
            if grad_norm > 1e10 or torch.isnan(grad_norm) or torch.isinf(grad_norm):
                bad_subproblem_flag = 2
                if verbose:
                    print(f"Gradient explosion detected at iter {i}: {grad_norm:.4e}")
                break

            if 2 * self.rho * abs(torch.dot(x - u, gradphi).item()) + (self.rho * grad_norm) ** 2 < \
                self.tau * ((torch.sum(z - z0)**2).item() + torch.sum((w - w0)**2).item() + self.beta * (torch.sum(u - u0)**2).item()) :
                if step_size_history and step_size_history[-1] < 3e-1:
                    good_terminate_flag = True
                    if verbose:
                        print("=" * 50)
                        print(f"good termination for ALM at iter {i}")
                        print(f'SSNiter {i} | final Lf obj: {-Ly:.6f} | final Lf grad_norm: {grad_norm:.6e}')
                        print("=" * 50)
                    break

            if grad_norm < 1e-8:
                good_terminate_flag = True
                if verbose:
                    print("=" * 50)
                    print(f"good termination for ALM at iter {i}")
                    print(f'SSNiter {i} | final Lf obj: {-Ly:.6f} | final Lf grad_norm: {grad_norm:.6e}')
                    print("=" * 50)
                break

            equation_solve_start = time.time()
            Jproxg_index = torch.where(torch.abs(x1_sub) > self.reg * self.rho)[0]
            # Only the active columns are needed by all Newton linear
            # systems.  Selecting them before the PAVA row permutation avoids
            # materializing the full n x d matrix at every SSN iteration.
            PDJ = self.D[:, Jproxg_index][sort_index, :]
            Prhs = gradphi[sort_index]
            
            s = len(Jproxg_index)
            if linear_solver_mode == "psqmr":
                linsolver = 'PSQMR'
            elif linear_solver_mode == "direct":
                linsolver = 'DIRECT'
            elif bad_flag:
                linsolver = 'DIRECT'
            else:
                if len(self.ssn_num_history) >= 0:
                    if min(s, self.num_row) > 10000:
                        linsolver = 'PSQMR'
                    elif s <= self.num_row:
                        linsolver = 'SMW'
                    else:
                        linsolver = 'DIRECT'
                    
                    if len(solve_ok_history) > 0 and solve_ok_history[-1] == -1:
                        linsolver = 'DIRECT'
                else:
                    linsolver = 'PSQMR'

            if trace:
                linsolver_history.append(linsolver)
                active_set_history.append(s)
                Iset_size_history.append(len(Iset))

            # prepare parameters for psqmr
            if linsolver == 'PSQMR':
                maxitpsqmr = 100  # initial max iterations for PSQMR
                dualfeas_sub = max(self.dual_fea1_history[-1], self.dual_fea2_history[-1], self.dual_fea3_history[-1])

                # -------------------choose maxitpsqmr----------------------------
                if (dualfeas_sub > 1e-3):
                    maxitpsqmr = max(maxitpsqmr, 100)
                elif (dualfeas_sub > 1e-4):
                    maxitpsqmr = max(maxitpsqmr, 300)
                elif (dualfeas_sub > 1e-5):
                    maxitpsqmr = max(maxitpsqmr, 400)
                elif (dualfeas_sub > 5e-6):
                    maxitpsqmr = max(maxitpsqmr, 500)
                else:
                    maxitpsqmr = max(maxitpsqmr, 800)

                minitpsqmr = 3  # minimum iterations for PSQMR

                # -----------------------choose stagnate_check_psqmr------------
                stagnate_check_psqmr = 20  # default value
                if dualfeas_sub > 1e-4:
                    stagnate_check_psqmr = max(stagnate_check_psqmr, 20)
                else:
                    stagnate_check_psqmr = max(stagnate_check_psqmr, 60)

                if (i > 3) and (dualfeas_sub < 5e-5) and (len(solve_ok_history) >= 3):
                    if all(val <= -1 for val in solve_ok_history[i-3:i]):
                        stagnate_check_psqmr = max(stagnate_check_psqmr, 100)

                # ------------------------- tolpsqmr -------------------------------
                tolpsqmr = 0.5 * min(5e-5, 0.1 * torch.norm(Prhs))

            # Optional BCE-only regularization of the Newton linear system.
            # This changes neither the ALM objective nor the outer penalty
            # updates.  The coefficient persists across inner/outer solves
            # within one ripALM call and is reset at ripALM initialization.
            newton_system_beta = self.beta
            if self.loss == "binary_cross_entropy" and bce_newton_activation > 0:
                previous_step = float(step_size_history[-1]) if step_size_history else None
                coefficient = float(getattr(self, "_bce_newton_damping_coefficient", 0.0))
                if previous_step is not None and previous_step <= 0.25:
                    coefficient = min(128.0, max(float(bce_newton_activation), 2.0 * coefficient))
                elif previous_step is not None and previous_step >= 0.75:
                    coefficient *= 0.5
                self._bce_newton_damping_coefficient = coefficient
                newton_system_beta = self.beta + self.rho * coefficient * float(grad_norm)
                    
            if self.loss == "hinge":
                I_set_size = len(Iset)
                curiter_k_0 = k_0

                if linsolver == 'SMW':
                    ######## SMW #################
                    scale1 = 1 / (self.rho + newton_system_beta / self.rho)
                    scale2 = self.rho ** 2 / (newton_system_beta * (self.rho + newton_system_beta /self.rho))
                    
                    temp1 = matvec_ICform(Prhs, Iset, k_0, scale1, - scale2)
                    temp2 = PDJ.t() @ temp1
                    H_matrix = generate_hingeSMW_H(PDJ, Iset, k_0, scale1, - scale2, self.rho)
                    if len(Jproxg_index) <= 1500:
                        temp3 = solve_linear_system(H_matrix, temp2)
                        residual_norm = torch.norm(H_matrix @ temp3 - temp2)
                    else:
                        L = torch.linalg.cholesky(H_matrix)
                        temp3 = torch.cholesky_solve(temp2.unsqueeze(-1), L).squeeze(-1)
                        Ax = L @ (L.T @ temp3)
                        residual = Ax - temp2
                        residual_norm = torch.norm(residual)
                        
                    temp4 = PDJ @ temp3
                    temp5 = matvec_ICform(temp4, Iset, k_0, scale1, -scale2)
                    
                    Pd = temp1 - temp5
                    d = self.zeron.clone()
                    d[sort_index] = Pd
                    if residual_norm / torch.norm(temp2) > 1e-6:
                        solve_ok = -1
                    else:
                        solve_ok = 1
                
                elif linsolver == 'PSQMR':
                #########  PSQMR #####################
                    matvec_PSQMR = lambda x: self.rho * PDJ @ (PDJ.t() @ x) +  self.rho * \
                        matvec_ICform(x, Iset, k_0, 1.0, 1.0) + newton_system_beta / self.rho * x
                    
                    Pd, resnrm, solve_ok = psqmr(
                        Amatvec=matvec_PSQMR,
                        b=Prhs,
                        maxit=maxitpsqmr,
                        x0=Pd,
                        minitpsqmr=minitpsqmr,
                        tol=1e-10,
                        stagnate_check_psqmr=stagnate_check_psqmr
                    )
                    print(f" PSQMR solve residual norm {resnrm[-1]:.6e}/ tolpsqmr {tolpsqmr:.6e} with solve_ok={solve_ok}, iterations={len(resnrm)}")
                    d = self.zeron.clone()
                    d[sort_index] = Pd
                    ########################################
                
                elif linsolver == 'DIRECT':
                    ######## direct solve #################
                    J = generate_ICform(Iset, self.num_row, k_0, 1.0, 1.0)
                    PU = self.rho * (PDJ @ PDJ.t() + J) + newton_system_beta / self.rho * self.In
                    Pd = solve_linear_system(PU, Prhs)
                    residual_norm = torch.norm(PU @ Pd - Prhs)
                    d = self.zeron.clone()
                    d[sort_index] = Pd
                    if residual_norm / torch.norm(Prhs) > 1e-6:
                        solve_ok = -1
                    else:
                        solve_ok = 1
                    ########################################

            elif self.loss == "binary_cross_entropy" or self.loss == "smoothed_hinge":
                I_set_size = len(Iset)
                
                if self.loss == "binary_cross_entropy":
                    curiter_k_0 = None
                    exp_z = torch.exp(-torch.abs(Pz))
                    secd_res = (exp_z / (1 + exp_z)**2).reshape(-1)
                elif self.loss == "smoothed_hinge":
                    curiter_k_0 = k_0
                    secd_res = torch.zeros_like(Pz)
                    mask = (Pz >= -1) & (Pz <= 0)
                    secd_res[mask] = 1
                    
                A_diag = self.rho * self.sigma_array * secd_res
            
                Prhs = gradphi[sort_index]
                
                if linsolver == 'SMW':
                    ######## SMW #################
                    PDJ_T = PDJ.t()
                    inv_start_time = time.time()
                    mu = newton_system_beta / self.rho ** 2
                    E1_diag = (1+mu) * self.en + mu * A_diag
                    inv_E1_diag = 1 / E1_diag
                    E2_diag = self.en + mu * A_diag
                    E3_diag = self.en - inv_E1_diag * E2_diag
                
                    # Ainv = generate_VIinv(E3_diag, Iset, inv_E1_diag, A_diag, mu, self.rho) # sparse matrix tensor
                    # self.solve_inv_time += time.time() - inv_start_time
                    
                    # temp1 = torch.sparse.mm(Ainv, Prhs.unsqueeze(1)).squeeze(1)
                    # AinvPDJ = torch.sparse.mm(Ainv, PDJ)
                    
                    temp1 = apply_VIinv(Prhs, E3_diag, Iset, inv_E1_diag, A_diag, mu, self.rho)
                    AinvPDJ = apply_VIinv(PDJ, E3_diag, Iset, inv_E1_diag, A_diag, mu, self.rho)
                    
                    self.solve_inv_time += time.time() - inv_start_time
                    
                    temp2 = PDJ_T @ temp1
                    if smw_cholesky:
                        H_matrix = PDJ_T @ AinvPDJ
                        H_matrix.diagonal().add_(1 / self.rho)
                    else:
                        H_matrix = (1 / self.rho) * torch.eye(len(Jproxg_index), dtype=u.dtype, device=u.device) + PDJ_T @ AinvPDJ
                    if len(Jproxg_index) <= 1500:
                        temp3 = solve_linear_system(H_matrix, temp2)
                        residual_norm = torch.norm(H_matrix @ temp3 - temp2)
                    else:
                        L = torch.linalg.cholesky(H_matrix)
                        temp3 = torch.cholesky_solve(temp2.unsqueeze(-1), L).squeeze(-1)
                        Ax = L @ (L.T @ temp3)
                        residual = Ax - temp2
                        residual_norm = torch.norm(residual)
                    temp4 = PDJ @ temp3
                    # temp5 = torch.sparse.mm(Ainv, temp4.unsqueeze(1)).squeeze(1)
                    temp5 = apply_VIinv(temp4, E3_diag, Iset, inv_E1_diag, A_diag, mu, self.rho)
                    
                    Pd = temp1 - temp5
                    d = torch.zeros_like(self.zeron)
                    d[sort_index] = Pd
                    if residual_norm / torch.norm(temp2) > 1e-6:
                        solve_ok = -1
                    else:
                        solve_ok = 1
                    ########################################
                elif linsolver == 'PSQMR':
                    #########   PSQMR ####################
                    J = generate_SC1_J(self.num_row, Iset, A_diag)
                    PSQMR_mu = newton_system_beta / self.rho
                    def matvec_PSQMR(x):
                        Ax = self.rho * (PDJ @ (PDJ.t() @ x)) + self.rho * (J @ x) + PSQMR_mu * x
                        return Ax
                    
                    sortPSQMRd, resnrm, solve_ok = psqmr(
                        Amatvec=matvec_PSQMR,
                        b=Prhs,
                        maxit=maxitpsqmr,
                        x0=d,
                        minitpsqmr=minitpsqmr,
                        tol=1e-10,
                        stagnate_check_psqmr=stagnate_check_psqmr
                    )
                    print(f" PSQMR solve residual norm {resnrm[-1]:.6e}/ tolpsqmr {tolpsqmr:.6e} with solve_ok={solve_ok}, iterations={len(resnrm)}")
                    PSQMRd = self.zeron.clone()
                    PSQMRd[sort_index] = sortPSQMRd
                    d = PSQMRd
                    ##################### ###############
                elif linsolver == 'DIRECT':
                    ######## DIRECT #################
                    J = generate_SC1_J(self.num_row, Iset, A_diag)
                    PU = self.rho * (PDJ @ PDJ.t() + J) + newton_system_beta / self.rho * self.In
                    Pd = solve_linear_system(PU, Prhs)
                    residual_norm = torch.norm(PU @ Pd - Prhs)
                    d = self.zeron.clone()
                    d[sort_index] = Pd
                    if residual_norm / torch.norm(Prhs) > 1e-6:
                        solve_ok = -1
                    else:
                        solve_ok = 1
                    ########################################
            
            equation_solving_time = time.time() - equation_solve_start
            self.equation_total_time += equation_solving_time
            
            findstep_start = time.time()
            step_tol = findstep_tol
            u, w, z, step_size, ls_steps, x1_sub, x2_sub, Ly, xp_new, sort_index, Iset, k_0, Pz = self.findstep(
                x1_sub=x1_sub, x2_sub=x2_sub, w=w, z=z, u0=u, u_old=u0, du=d, gradphi=gradphi,
                Ly0=Ly, tol=step_tol, sort_index=sort_index, Iset=Iset, k_0 = k_0)
            findstep_time = time.time() - findstep_start
            self.findstep_total_time += findstep_time
            if step_size == 0:
                solve_ok = -1
                bad_flag = True
                
            solve_ok_history.append(solve_ok)
            step_size_history.append(step_size)
            linesearch_steps_history.append(ls_steps)
            linesearch_count += ls_steps

            if trace:
                equation_time_history.append(equation_solving_time)
                findstep_time_history.append(findstep_time)
            
            gradphi = self.D @ w - z -  self.beta / self.rho * (u - u0) # - gradient of phi
            grad_norm = torch.norm(gradphi)
            obj_history.append(-Ly)
            grad_norm_history.append(grad_norm)

            iter_end_time = time.time()
            iteration_time = iter_end_time - iter_start_time

            if trace:
                iteration_trace.append({
                    'ssn_index': i,
                    'rho': float(self.rho),
                    'beta': float(self.beta),
                    'active_set_size': int(s),
                    'Iset_size': int(I_set_size),
                    'linsolver': linsolver,
                    'newton_system_beta': float(newton_system_beta),
                    'bce_newton_damping_coefficient': float(getattr(
                        self, "_bce_newton_damping_coefficient", 0.0)),
                    'solve_ok': int(solve_ok),
                    'line_search_steps': int(ls_steps),
                    'line_search_total': int(linesearch_count),
                    'step_size': float(step_size),
                    'grad_norm': float(grad_norm),
                    'equation_seconds': float(equation_solving_time),
                    'findstep_seconds': float(findstep_time),
                    'pava_seconds': float(self.PAVA_total_time - pava_before),
                    'iteration_seconds': float(iteration_time),
                })
            
            if i % 1 == 0 and verbose:
                equation_time_percent = 100 * equation_solving_time / iteration_time
                if k_0 is None:
                    k_0_print = '-'
                else:
                    k_0_print = f"{curiter_k_0+1}"
                print(f"{i+1:9d} | {-Ly:.6f} | {grad_norm:.6e} | {k_0_print:5s} | {I_set_size:<6d} | {step_size:<10.2e} |"
                      f"{linesearch_count:<9d} | {iteration_time:.4f} | {linsolver} | {equation_solving_time:.4f} | {equation_time_percent:.1f}")
 
            if i >= 1 and (grad_norm_history[-1] > grad_norm_history[-2] * 10) and step_size < 1e-1:
                if verbose:
                    print(f"Gradient norm increased significantly at iter {i}")
                if grad_norm > 1e2:
                    bad_subproblem_flag = 2
                else:
                    bad_subproblem_flag = 1
                break

            if i >= 1 and (grad_norm_history[-1] > grad_norm_history[-2] and grad_norm > 1e2):
                if verbose:
                    print(f"Gradient norm did not decrease at iter {i}")
                bad_subproblem_flag = 2
                break

            i += 1
            if i == max_iter - 1:
                if self.ALM_iter >= 3 and step_size > 2e-1:
                    if self.loss == "hinge":
                        max_iter = max_iter + 3
                        if max_iter >= 50:
                            break
                    else:
                        max_iter = max_iter + 2
                        if max_iter >= 20:
                            break
                else:
                    break
            
        if not good_terminate_flag and bad_subproblem_flag == 0:
            if i >= max_iter - 1:
                if (grad_norm > 1e0 or step_size < 1e-4):
                    bad_subproblem_flag = 1
        
        result = {
            'u': u,
            'w': w,
            'z': z,
            'xi1': xp_new / self.rho,
            'xi2': (x2_sub-z) / self.rho,
            'gradphi': gradphi,
            'obj_history': obj_history,
            'grad_norm_history': grad_norm_history,
            'step_size_history': step_size_history,
            'linesearch_steps_history': linesearch_steps_history,
            'linesearch_count': linesearch_count,
            'final_obj': -Ly,
            'final_grad_norm': grad_norm,
            'iterations': i,
            'bad_subproblem_flag': bad_subproblem_flag,
        }
        if trace:
            result.update({
                'initial_pava_seconds': float(initial_pava_time),
                'linsolver_history': linsolver_history,
                'active_set_history': active_set_history,
                'Iset_size_history': Iset_size_history,
                'equation_time_history': equation_time_history,
                'findstep_time_history': findstep_time_history,
                'solve_ok_history': solve_ok_history,
                'iteration_trace': iteration_trace,
            })
        
        return result
    
    def fea_compute(self, w, u, z, xi1, xi2, DTu):
        ### Primal feasibility
        primal_fea1 = torch.norm(-DTu-xi1).item() / (1 + torch.norm(DTu).item() + torch.norm(xi1).item())
        primal_fea2 = torch.norm(u-xi2).item() / (1 + torch.norm(u).item() + torch.norm(xi2).item())
        
        ### Dual feasibility
        dual_fea1 = torch.norm(self.D @ w - z).item() / (1 + torch.norm(self.D @ w).item() + torch.norm(z).item())
        dual_fea2 = torch.norm(xi1 - self.proj_inf(w+xi1,self.reg)).item() / (1 + torch.norm(xi1).item() + torch.norm(w).item())
        dual_fea3 = torch.norm(z-self.prox_f(z+xi2,1)).item()  / (1 + torch.norm(z).item() + torch.norm(xi2).item())
        return primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3

    def normalized_residuals(self, w, u, z, xi1, xi2, DTu):
        """Recompute all five KKT residuals for F, including its proximal maps."""
        began = time.perf_counter()
        scale = self.objective_multiplier
        if scale == 1.0:
            values = self.fea_compute(w, u, z, xi1, xi2, DTu)
        else:
            u, xi1, xi2, DTu = u / scale, xi1 / scale, xi2 / scale, DTu / scale
            Dw = self.D @ w
            values = (
                torch.norm(-DTu - xi1).item() / (1 + torch.norm(DTu).item() + torch.norm(xi1).item()),
                torch.norm(u - xi2).item() / (1 + torch.norm(u).item() + torch.norm(xi2).item()),
                torch.norm(Dw - z).item() / (1 + torch.norm(Dw).item() + torch.norm(z).item()),
                torch.norm(xi1 - self.proj_inf(w + xi1, self.normalized_lambda)).item()
                / (1 + torch.norm(xi1).item() + torch.norm(w).item()),
                torch.norm(z - self.prox_f(z + xi2, rho=1 / scale)).item()
                / (1 + torch.norm(z).item() + torch.norm(xi2).item()),
            )
        self.normalized_monitor_seconds += time.perf_counter() - began
        return tuple(float(value) for value in values)

    def final_residuals(self, *, normalized=True):
        """Evaluate the returned state, even after an unsampled ADMM final step."""
        compute = self.normalized_residuals if normalized else self.fea_compute
        return compute(self.w, self.u, self.z, self.xi1, self.xi2, self.DTu)

    def ripALM(self, max_iter=100, max_subiter=30, tol=1e-6, objtol = 1e-6, rho0=1, beta0=1, rho_scale=1.7, beta_scale = 1.7, \
        scale_count=3, x0=None, verbose=True, trace=False, beta_rho_floor=0.0,
        auto_beta_rho_floor=0.0, auto_floor_trigger=2, smw_cholesky=False,
        findstep_tol=1e-4, recovery_mode=False, recovery_stable_steps=3,
        recovery_max_subiter=None, adaptive_beta_rho=False,
        linear_solver_mode="auto",
        bce_newton_activation=None,
        adaptive_ratio_base=1.0, adaptive_ratio_min=0.5,
        adaptive_ratio_max=3.0, adaptive_ratio_up=1.25,
        adaptive_ratio_down=1.1, adaptive_ratio_stable_steps=3,
        fixed_penalty_schedule=True, beta_reference_scale=1.0,
        convergence_monitor=None):
        
        if beta_rho_floor < 0:
            raise ValueError("beta_rho_floor must be nonnegative")
        if auto_beta_rho_floor < 0:
            raise ValueError("auto_beta_rho_floor must be nonnegative")
        if auto_floor_trigger < 1:
            raise ValueError("auto_floor_trigger must be positive")
        if recovery_stable_steps < 1:
            raise ValueError("recovery_stable_steps must be positive")
        if adaptive_ratio_min <= 0 or adaptive_ratio_max < adaptive_ratio_min:
            raise ValueError("adaptive ratio bounds must be positive and ordered")
        if adaptive_ratio_up <= 1 or adaptive_ratio_down <= 1:
            raise ValueError("adaptive ratio update factors must exceed one")
        if adaptive_ratio_stable_steps < 1:
            raise ValueError("adaptive_ratio_stable_steps must be positive")
        if scale_count < 1:
            raise ValueError("scale_count must be positive")
        if not math.isfinite(float(beta_reference_scale)) or beta_reference_scale <= 0:
            raise ValueError("beta_reference_scale must be finite and positive")
        if convergence_monitor is None and self.objective_multiplier != 1.0:
            convergence_monitor = self.normalized_residuals
        if convergence_monitor is not None and not callable(convergence_monitor):
            raise ValueError("convergence_monitor must be callable or None")
        self.convergence_monitor_history = []
        self.stop_reason = "iteration_cap"
        if fixed_penalty_schedule and any((adaptive_beta_rho, recovery_mode,
                                   beta_rho_floor > 0, auto_beta_rho_floor > 0)):
            raise ValueError(
                "fixed_penalty_schedule is incompatible with adaptive/recovery controls; "
                "set fixed_penalty_schedule=False for a diagnostic run"
            )
        bce_newton_activation = resolve_bce_newton_activation(
            self.loss, self.num_feature, bce_newton_activation,
            self.weight_function)
        if recovery_max_subiter is None:
            recovery_max_subiter = max(max_subiter, 25)
        if recovery_max_subiter < max_subiter:
            raise ValueError("recovery_max_subiter must be at least max_subiter")
        initial_max_subiter = int(max_subiter)

        adaptive_ratio_target = min(max(adaptive_ratio_base, adaptive_ratio_min), adaptive_ratio_max)
        adaptive_native_beta = beta0
        adaptive_easy_streak = 0
        adaptive_hard_streak = 0

        def enforce_beta_rho_floor():
            adaptive_floor = adaptive_ratio_target if adaptive_beta_rho else 0.0
            floor = max(beta_rho_floor, auto_beta_rho_floor if auto_floor_active else 0.0, adaptive_floor)
            if floor > 0:
                if adaptive_beta_rho:
                    self.beta = max(adaptive_native_beta, floor * self.rho)
                else:
                    self.beta = max(self.beta, floor * self.rho)

        auto_floor_active = False
        hard_subproblem_streak = 0
        recovery_active = False
        recovery_stable_count = 0
        recovery_max_subiter = int(recovery_max_subiter)
        previous_recovery_primal = None
        previous_recovery_dual = None
        # Adaptive beta/rho protection is evaluated after the current outer
        # residuals are available.  Reaching the SSN cap alone is not enough
        # to classify a subproblem as difficult: the outer residual may still
        # be making healthy progress.
        adaptive_hard_signal = False
        adaptive_easy_signal = False
        # Initialization
        if self.u0 is None:
            u = torch.zeros(self.num_row, dtype=self.D.dtype, device=self.D.device)
        else:
            u = self.u0.clone()
        if self.z0 is None:
            z = u.clone()
        else:
            z = self.z0.clone()
        if self.w0 is None:
            w = self.D.t() @ u
        else:
            w = self.w0.clone()
        if x0 is not None:
            x = x0.clone()
        else:
            x = u.clone()
        xi1 = torch.zeros(self.num_feature, dtype=self.D.dtype, device=self.D.device)
        xi2 = torch.zeros(self.num_row, dtype=self.D.dtype, device=self.D.device)
        train_losses = [self.objective.get_arrogate_loss(w)]
        train_acc_array = [calculate_accuracy(w, self.objective.X, self.objective.y, loss=self.loss)]
        time_array = [0]
        test_losses = []
        test_acc_array = []
        if self.test_objective is not None:
            test_losses = [self.test_objective.get_arrogate_loss(w)]
            test_acc_array = [calculate_accuracy(
                w, self.test_objective.X, self.test_objective.y, loss=self.loss)]
        
        self.rho = rho0
        self.beta = beta0
        self._bce_newton_damping_coefficient = 0.0
        enforce_beta_rho_floor()
        self.rho_arr=[rho0]
        self.beta_arr=[beta0]
        self.adaptive_beta_rho_target_arr = [adaptive_ratio_target]

        self.ssn_num_history = [0]
        self.line_search_history = [0]
        self.line_search_iterations = 0
        self.alm_iteration_trace = [] if trace else None
        
        if self.store:
            self.train_losses = train_losses
            self.train_acc_array = train_acc_array
            self.time_array = time_array
            if self.test_objective is not None:
                self.test_losses = test_losses
                self.test_acc_array = test_acc_array

        DTu = self.D.t() @ u
        primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3 = self.fea_compute(w, u, z, xi1, xi2, w)

        self.primal_fea1_history = [primal_fea1]
        self.primal_fea2_history = [primal_fea2]
        self.dual_fea1_history = [dual_fea1]
        self.dual_fea2_history = [dual_fea2]
        self.dual_fea3_history = [dual_fea3]
            
        t_start = time.time()
        
        bad_subproblem_count = 0
        for i in range(max_iter):
            self.ALM_iter = i
            rho_before = self.rho
            beta_before = self.beta

            # ----------------------------------------
            # Solve the u-subproblem
            # ----------------------------------------
            res = self.semismooth_newton(
                u0=u,
                z=z,
                w=w,
                x=x,
                max_iter=max_subiter,
                verbose=verbose,
                trace=trace,
                smw_cholesky=smw_cholesky,
                findstep_tol=findstep_tol,
                linear_solver_mode=linear_solver_mode,
                bce_newton_activation=bce_newton_activation,
            )
            
            # Track SSN iterations for this run
            self.ssn_num_history.append(res.get('iterations', 0))
            linesearch_count = res.get('linesearch_count', 0)
            self.line_search_history.append(linesearch_count)
            self.line_search_iterations += linesearch_count

            # Detect a generic difficult subproblem pattern: the SSN reaches
            # its inner cap and most accepted-step searches exhaust their
            # backtracking budget while beta/rho is already small.
            line_search_steps = res.get('linesearch_steps_history', [])
            line_search_cap = math.ceil(math.log(1.0 / (1e-4 + torch.finfo(torch.float64).eps)) / math.log(2.0))
            saturated_searches = sum(step >= max(1, line_search_cap - 1) for step in line_search_steps)
            hard_subproblem = (
                res.get('iterations', 0) >= max_subiter - 1
                and saturated_searches >= max(1, len(line_search_steps) // 2)
                and self.beta / max(self.rho, torch.finfo(torch.float64).eps) < 0.01
            )
            hard_subproblem_streak = hard_subproblem_streak + 1 if hard_subproblem else 0
            recovery_triggered = bool(
                recovery_mode and (hard_subproblem or res.get('bad_subproblem_flag', 0) != 0)
            )
            if recovery_triggered:
                recovery_active = True
                recovery_stable_count = 0
            if (not auto_floor_active and auto_beta_rho_floor > 0
                    and hard_subproblem_streak >= auto_floor_trigger):
                auto_floor_active = True
                enforce_beta_rho_floor()
                if verbose:
                    print(
                        f"Auto beta/rho floor activated at outer iteration {i}: "
                        f"beta/rho={self.beta / self.rho:.3e}, "
                        f"floor={auto_beta_rho_floor:.3e}"
                    )

            # ----------------------------------------
            # Update ALM penalty parameters (rho and beta)
            # need to be tuned and note that beta / rho should not be too small to avoid ill-conditioning
            # ----------------------------------------
            
            if res['bad_subproblem_flag'] and not fixed_penalty_schedule:
                bad_flag_val = res['bad_subproblem_flag']
                if verbose:
                    print(f"Bad subproblem detected (flag {bad_flag_val}).")
                
                # Logic for flag 2 (Explosion)
                if bad_flag_val == 2:
                    if verbose: 
                        print("Flag 2: Explosion/Divergence. Reverting and adjusting params aggressively.")
                    self.rho = max(self.rho / 5.0, 1/25 * rho0)
                    adaptive_native_beta = min(adaptive_native_beta * 5.0, 25 * beta0)
                    self.beta = adaptive_native_beta
                    enforce_beta_rho_floor()
                    self.rho_arr.append(self.rho)
                    self.beta_arr.append(self.beta)
                        
                    # Appending history to keep alignment
                    if self.store:
                        current_duration = time.time() - t_start
                        self.train_losses.append(self.train_losses[-1])
                        self.train_acc_array.append(self.train_acc_array[-1])
                        self.time_array.append(current_duration)               
                    if self.test_objective is not None:
                        self.test_losses.append(self.test_losses[-1])
                        self.test_acc_array.append(self.test_acc_array[-1])
                        
                    if len(self.primal_fea1_history) > 0:
                        self.primal_fea1_history.append(self.primal_fea1_history[-1])
                        self.primal_fea2_history.append(self.primal_fea2_history[-1])
                        self.dual_fea1_history.append(self.dual_fea1_history[-1])
                        self.dual_fea2_history.append(self.dual_fea2_history[-1])
                        self.dual_fea3_history.append(self.dual_fea3_history[-1])

                    if trace:
                        self.alm_iteration_trace.append({
                            'outer_index': int(i),
                            'rho_before': float(rho_before),
                            'beta_before': float(beta_before),
                            'rho_after_subproblem': float(self.rho),
                            'beta_after_subproblem': float(self.beta),
                            'rho_after_update': float(self.rho),
                            'beta_after_update': float(self.beta),
                            'max_subiter': int(max_subiter),
                            'hard_subproblem': bool(hard_subproblem),
                            'beta_rho_ratio_before': float(beta_before / max(rho_before, torch.finfo(torch.float64).eps)),
                            'beta_rho_ratio_after': float(self.beta / max(self.rho, torch.finfo(torch.float64).eps)),
                            'auto_beta_rho_floor_active': bool(auto_floor_active),
                            'recovery_mode': bool(recovery_mode),
                            'recovery_active': bool(recovery_active),
                            'recovery_triggered': bool(recovery_triggered),
                            'recovery_stable_count': int(recovery_stable_count),
                            'hard_subproblem_streak': int(hard_subproblem_streak),
                            'adaptive_beta_rho_target': float(adaptive_ratio_target),
                            'adaptive_hard_signal': bool(adaptive_hard_signal),
                            'adaptive_easy_signal': bool(adaptive_easy_signal),
                            'adaptive_hard_streak': int(adaptive_hard_streak),
                            'adaptive_easy_streak': int(adaptive_easy_streak),
                            'ssn_iterations': int(res.get('iterations', 0)),
                            'line_search_count': int(linesearch_count),
                            'bad_subproblem_flag': int(res.get('bad_subproblem_flag', 0)),
                            'pava_total_seconds': float(self.PAVA_total_time),
                            'equation_total_seconds': float(self.equation_total_time),
                            'findstep_total_seconds': float(self.findstep_total_time),
                            'solve_inv_seconds': float(self.solve_inv_time),
                            'inner_trace': res.get('iteration_trace', []),
                            'solve_ok_history': res.get('solve_ok_history', []),
                            'linsolver_history': res.get('linsolver_history', []),
                            'active_set_history': res.get('active_set_history', []),
                            'Iset_size_history': res.get('Iset_size_history', []),
                            'recovery_max_subiter': int(recovery_max_subiter),
                        })
                    
                    continue
                
                # Logic for flag 1 (Hard but usable)
                elif bad_flag_val == 1:
                    if verbose: 
                        print("Flag 1: Hard/Stagnation. Using result but adjusting params.")
                     
                    # Adjust params
                    self.rho = max(self.rho / 2, 1/25 * rho0)
                    adaptive_native_beta = min(adaptive_native_beta * 2, 25 * beta0)
                    self.beta = adaptive_native_beta
                     
                    bad_subproblem_count += 1
                    if self.loss == "hinge":
                        if bad_subproblem_count >= 1:
                            if self.weight_function == "superquantile":
                                max_subiter = min(max_subiter + 5, 30)
                            else:
                                max_subiter = min(max_subiter + 5, 50)
                            bad_subproblem_count = 0

                    else:
                        if bad_subproblem_count >= 1:
                            if self.weight_function == "superquantile":
                                max_subiter = min(max_subiter + 5, 20)
                            else:
                                max_subiter = min(max_subiter + 5, recovery_max_subiter if recovery_mode else 30)

            enforce_beta_rho_floor()
            rho_after_subproblem = self.rho
            beta_after_subproblem = self.beta

            # ----------------------------------------
            # Compute xi1 and xi2
            # ----------------------------------------
            u = res['u']
            DTu = self.D.t() @ u
            xi1 = res['xi1']
            xi2 = res['xi2']
                
            # ----------------------------------------
            # Update dual variables z and w
            # ----------------------------------------
            z = res['z']
            w = res['w']
            x = x + self.rho * res['gradphi']
           
            # ----------------------------------------
            # Convergence check
            # ----------------------------------------
            primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3 = self.fea_compute(w, u, z, xi1, xi2, DTu)
            
            self.primal_fea1_history.append(primal_fea1)
            self.primal_fea2_history.append(primal_fea2)
            self.dual_fea1_history.append(dual_fea1)
            self.dual_fea2_history.append(dual_fea2)
            self.dual_fea3_history.append(dual_fea3)
            
            primal_fea = max(primal_fea1, primal_fea2)
            dual_fea = max(dual_fea1, dual_fea2, dual_fea3)

            # A capped SSN solve is common in this problem class.  Raise the
            # temporary beta/rho protection only when that cap is accompanied
            # by poor outer progress; otherwise leave the native updates free
            # to choose their own ratio.  A bad subproblem remains an
            # immediate hard signal because it is already an explicit solver
            # failure/stagnation diagnosis.
            previous_primal = max(
                self.primal_fea1_history[-2], self.primal_fea2_history[-2]
            ) if len(self.primal_fea1_history) >= 2 else None
            previous_dual = max(
                self.dual_fea1_history[-2], self.dual_fea2_history[-2],
                self.dual_fea3_history[-2]
            ) if len(self.dual_fea1_history) >= 2 else None
            previous_kkt = (
                max(previous_primal, previous_dual)
                if previous_primal is not None and previous_dual is not None
                else None
            )
            current_kkt = max(primal_fea, dual_fea)
            # Use the outer KKT trend rather than requiring an unusually easy
            # SSN solve.  Hard instances can keep a large inner iteration
            # count while still making valid progress and should be allowed to
            # release the temporary beta protection in that situation.
            residual_improving = (
                previous_kkt is not None and current_kkt <= previous_kkt * 0.98
            )
            residual_stable = (
                previous_kkt is not None and current_kkt <= previous_kkt * 1.02
            )
            capped_and_expensive = (
                res.get('iterations', 0) >= max_subiter - 1
                and linesearch_count >= max(20, 4 * max(1, res.get('iterations', 0)))
            )
            adaptive_hard_signal = bool(
                adaptive_beta_rho
                and (
                    res.get('bad_subproblem_flag', 0) != 0
                    or (capped_and_expensive and not residual_improving)
                )
            )
            adaptive_easy_signal = bool(
                adaptive_beta_rho
                and res.get('bad_subproblem_flag', 0) == 0
                and residual_stable
            )
            if adaptive_beta_rho:
                if adaptive_hard_signal:
                    adaptive_hard_streak += 1
                    adaptive_easy_streak = 0
                    hard_flag = res.get('bad_subproblem_flag', 0) != 0
                    if hard_flag or adaptive_hard_streak >= 2:
                        adaptive_ratio_target = min(
                            adaptive_ratio_max,
                            max(adaptive_ratio_target, adaptive_ratio_base) * adaptive_ratio_up,
                        )
                        adaptive_hard_streak = 0
                elif adaptive_easy_signal:
                    adaptive_hard_streak = 0
                    adaptive_easy_streak += 1
                    if adaptive_easy_streak >= adaptive_ratio_stable_steps:
                        adaptive_ratio_target = max(
                            adaptive_ratio_min,
                            adaptive_ratio_target / adaptive_ratio_down,
                        )
                        # The beta increase caused by a transient hard
                        # subproblem is a protection layer, not a permanent
                        # replacement for the solver's native beta schedule.
                        # Release it gradually once the outer residuals are
                        # stable, and restore the original SSN work budget.
                        adaptive_native_beta = max(
                            beta0, adaptive_native_beta / adaptive_ratio_down
                        )
                        max_subiter = max(
                            initial_max_subiter, max_subiter - 5
                        )
                        self.beta = max(
                            adaptive_native_beta,
                            adaptive_ratio_target * self.rho,
                        )
                        adaptive_easy_streak = 0
                else:
                    adaptive_easy_streak = 0
                enforce_beta_rho_floor()

            if recovery_mode and recovery_active:
                residual_progress = (
                    previous_recovery_primal is None
                    or primal_fea <= previous_recovery_primal * 0.98
                    or dual_fea <= previous_recovery_dual * 0.98
                )
                inner_not_at_cap = res.get('iterations', 0) < max_subiter - 1
                gradient_stable = res.get('final_grad_norm', float('inf')) < 1.0
                if (
                    res.get('bad_subproblem_flag', 0) == 0
                    and residual_progress and inner_not_at_cap and gradient_stable
                ):
                    recovery_stable_count += 1
                else:
                    recovery_stable_count = 0
                if recovery_stable_count >= recovery_stable_steps:
                    recovery_active = False
                    recovery_stable_count = 0
                    max_subiter = max(15, max_subiter - 5)
                    if verbose:
                        print(
                            f"ALM recovery exited at outer iteration {i}; "
                            f"max_subiter={max_subiter}"
                        )
            previous_recovery_primal = primal_fea
            previous_recovery_dual = dual_fea

            if (i + 1) % scale_count == 0 and (
                    fixed_penalty_schedule or res['bad_subproblem_flag'] == 0):
                if fixed_penalty_schedule:
                    # beta_k is fixed and rho_k follows the declared geometric
                    # schedule.  maxrho is only a numerical overflow guard.
                    self.beta = beta0
                    self.rho = min(self.rho * rho_scale, self.maxrho)
                elif primal_fea > 10 * tol and dual_fea > 10 * tol:
                    self.rho = min(self.rho * rho_scale, self.maxrho)
                elif primal_fea < 10 * tol and dual_fea > 10 * tol:
                    adaptive_native_beta = beta_reference_scale * max(
                        (adaptive_native_beta / beta_reference_scale) ** 0.5, 5)
                    self.beta = adaptive_native_beta
                elif primal_fea > 10 * tol and dual_fea < 10 * tol:
                    self.rho = min(self.rho * (rho_scale ** 0.5), self.maxrho)
                else:
                    self.rho = min(self.rho * (rho_scale ** 0.1), self.maxrho)


                enforce_beta_rho_floor()

                self.rho_arr.append(self.rho)
                self.beta_arr.append(self.beta)
                self.adaptive_beta_rho_target_arr.append(adaptive_ratio_target)

            if trace:
                self.alm_iteration_trace.append({
                    'outer_index': int(i),
                    'rho_before': float(rho_before),
                    'beta_before': float(beta_before),
                    'rho_after_subproblem': float(rho_after_subproblem),
                    'beta_after_subproblem': float(beta_after_subproblem),
                    'rho_after_update': float(self.rho),
                    'beta_after_update': float(self.beta),
                    'max_subiter': int(max_subiter),
                    'hard_subproblem': bool(hard_subproblem),
                    'beta_rho_ratio_before': float(beta_before / max(rho_before, torch.finfo(torch.float64).eps)),
                    'beta_rho_ratio_after': float(self.beta / max(self.rho, torch.finfo(torch.float64).eps)),
                    'auto_beta_rho_floor_active': bool(auto_floor_active),
                    'recovery_mode': bool(recovery_mode),
                    'recovery_active': bool(recovery_active),
                    'recovery_triggered': bool(recovery_triggered),
                    'recovery_stable_count': int(recovery_stable_count),
                    'recovery_max_subiter': int(recovery_max_subiter),
                    'hard_subproblem_streak': int(hard_subproblem_streak),
                    'adaptive_beta_rho_target': float(adaptive_ratio_target),
                    'adaptive_hard_signal': bool(adaptive_hard_signal),
                    'adaptive_easy_signal': bool(adaptive_easy_signal),
                    'adaptive_hard_streak': int(adaptive_hard_streak),
                    'adaptive_easy_streak': int(adaptive_easy_streak),
                    'ssn_iterations': int(res.get('iterations', 0)),
                    'line_search_count': int(linesearch_count),
                    'bad_subproblem_flag': int(res.get('bad_subproblem_flag', 0)),
                    'pava_total_seconds': float(self.PAVA_total_time),
                    'equation_total_seconds': float(self.equation_total_time),
                    'findstep_total_seconds': float(self.findstep_total_time),
                    'solve_inv_seconds': float(self.solve_inv_time),
                    'inner_trace': res.get('iteration_trace', []),
                    'solve_ok_history': res.get('solve_ok_history', []),
                    'linsolver_history': res.get('linsolver_history', []),
                    'active_set_history': res.get('active_set_history', []),
                    'Iset_size_history': res.get('Iset_size_history', []),
                    'primal_fea1': float(primal_fea1),
                    'primal_fea2': float(primal_fea2),
                    'dual_fea1': float(dual_fea1),
                    'dual_fea2': float(dual_fea2),
                    'dual_fea3': float(dual_fea3),
                    'primal_fea': float(primal_fea),
                    'dual_fea': float(dual_fea),
                    'final_grad_norm': float(res.get('final_grad_norm', float('nan'))),
                })

            stop_primal, stop_dual = primal_fea, dual_fea
            if convergence_monitor is not None:
                monitored = convergence_monitor(w, u, z, xi1, xi2, DTu)
                stop_primal, stop_dual = max(monitored[:2]), max(monitored[2:])
                self.convergence_monitor_history.append({
                    'iteration': i + 1, 'residuals': [float(value) for value in monitored],
                    'native_primal': float(primal_fea), 'native_dual': float(dual_fea),
                })

            previous_loss = train_losses[-1]
            current_loss = self.objective.get_arrogate_loss(w)
            objective_gap = abs(current_loss - previous_loss) / (
                1.0 / self.num_row + abs(previous_loss))
            train_losses.append(current_loss)

            if (stop_primal < tol and stop_dual < tol) or (i >= 10 and objective_gap < objtol and stop_primal < 1e1 * tol and stop_dual < 1e1 * tol):
                self.stop_reason = ("kkt_converged" if max(stop_primal, stop_dual) < tol
                                    else "objtol_converged")
                current_train_accuracy = calculate_accuracy(
                    w, self.objective.X, self.objective.y, loss=self.loss)
                if self.store:
                    self.train_acc_array.append(current_train_accuracy)
                    if self.test_objective is not None:
                        test_accuracy = calculate_accuracy(
                            w, self.test_objective.X, self.test_objective.y, loss=self.loss)
                        self.test_acc_array.append(test_accuracy)
                        test_loss = self.test_objective.get_arrogate_loss(w)
                        self.test_losses.append(test_loss)
                    self.time_array.append(time.time() - t_start)
                reported = monitored if convergence_monitor is not None else (
                    primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3)
                print(f"ALM stopped after {i + 1} iterations: {self.stop_reason}; "
                      f"reported KKT residuals: {[float(v) for v in reported]}")
                print(f"Final loss: {current_loss:.6e}, "
                      f"train accuracy: {current_train_accuracy:.4f}")
                break

            # ----------------------------------------
            # Print intermediate results if verbose=True
            # ----------------------------------------
            if verbose:
                current_train_accuracy = calculate_accuracy(
                    w, self.objective.X, self.objective.y, loss=self.loss)
                current_duration = time.time() - t_start
                print(f"Iteration = {i:3d} | "
                    f"loss = {current_loss:.6e} | "
                    f"train acc = {current_train_accuracy:.4f} | "
                    f"beta = {self.beta:.4e} |  rho = {self.rho:.4e} | \n "
                    f"primal fea1 = {primal_fea1:.4e} | "
                    f"primal fea2 = {primal_fea2:.4e} | "
                    f"dual fea1 = {dual_fea1:.4e} | "
                    f"dual fea2 = {dual_fea2:.4e} | "
                    f"dual fea3 = {dual_fea3:.4e} | \n"
                    f"total line search iters = {self.line_search_iterations} | "
                    f"this ALM iter ssn iters = {self.ssn_num_history[-1]:3d} | "
                    f"time = {current_duration:.2f} seconds | ")
                print("=" * 50)
            
            

            if self.store:
                if not verbose:
                    current_train_accuracy = calculate_accuracy(
                        w, self.objective.X, self.objective.y, loss=self.loss)
                self.train_acc_array.append(current_train_accuracy)
                if self.test_objective is not None:
                    test_accuracy = calculate_accuracy(
                        w, self.test_objective.X, self.test_objective.y, loss=self.loss)
                    self.test_acc_array.append(test_accuracy)
                    test_loss = self.test_objective.get_arrogate_loss(w)
                    self.test_losses.append(test_loss)
                self.time_array.append(time.time() - t_start)
                    
        # ----------------------------------------
        # Final results
        if i == max_iter - 1:
            print("ALM reached the maximum number of iterations.")
        else:
            print("ALM converged. "
                  f"Total time: {self.time_array[-1]:.2f} seconds. \n"
                  f"PAVA total time: {self.PAVA_total_time:.2f} seconds, {100 * self.PAVA_total_time / (time.time() - t_start):.2f}% of total time. \n"
                  f"Equation solving total time: {self.equation_total_time:.2f} seconds, {100 * self.equation_total_time / (time.time() - t_start):.2f}% of total time. \n"
                  f"Findstep total time: {self.findstep_total_time:.2f} seconds. \n"
                  f"Inverse computations total time: {self.solve_inv_time:.2f} seconds, {100 * self.solve_inv_time / (time.time() - t_start):.2f}% of total time. \n"
                  f"w nnz: {(w != 0).sum().item()} / {w.numel()} ({100 * (w != 0).sum().item() / max(w.numel(), 1):.2f}%)")
        self.u = u
        self.z = z
        self.w = w
        self.x = x
        self.xi1, self.xi2, self.DTu = xi1, xi2, DTu
        return w

    def ADMM_loop(self, max_iter=100, tol=1e-4, objtol=1e-6, rho=1, verbose=True,
                  convergence_monitor=None):

        if convergence_monitor is None and self.objective_multiplier != 1.0:
            convergence_monitor = self.normalized_residuals
        if convergence_monitor is not None and not callable(convergence_monitor):
            raise ValueError("convergence_monitor must be callable or None")
        self.convergence_monitor_history = []
        self.stop_reason = "iteration_cap"

        # ----------------------------------------
        # Initialization
        u = torch.zeros(self.num_row, dtype=self.D.dtype, device=self.D.device)
        xi1 = torch.zeros(self.num_feature, dtype=self.D.dtype, device=self.D.device)
        xi2 = torch.zeros(self.num_row, dtype=self.D.dtype, device=self.D.device)
        L = torch.linalg.cholesky(self.D @ self.D.t() + self.In)
        w = self.D.t() @ u
        
        z = u
        self.rho = rho
        rho0 = rho
        DTu = self.D.t() @ u
        
        initial_loss = self.objective.get_arrogate_loss(w)
        train_losses = [initial_loss]
        previous_loss = initial_loss
        train_acc_array = []
        time_array = [0]
        test_losses = []
        test_acc_array = []
        if self.test_objective is not None:
            test_losses = [self.test_objective.get_arrogate_loss(w)]
        
        # ----------------------------------------
        # Store initial values
        self.rho_arr = [self.rho]
        
        primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3 = self.fea_compute(w, u, z, xi1, xi2, w)

        primal_fea1_history = [primal_fea1]
        primal_fea2_history = [primal_fea2]
        dual_fea1_history = [dual_fea1]
        dual_fea2_history = [dual_fea2]
        dual_fea3_history = [dual_fea3]

        # Keep the initial objective in the history.  The objective-based
        # ADMM stopping check is evaluated after iteration 500 and needs two
        # finite consecutive entries even when KKT convergence has not yet
        # occurred.
        
        def update_rho_ADMM(primal_fea, dual_fea):
            ka = primal_fea / (dual_fea + 1e-16)
            temp = max(ka, 1/ka)
            if temp <= 50:
                a = 1.8
            elif temp > 500:
                a = 2.5
            else:
                a = 1.7
            if ka > 8.9:
                self.rho = min(self.rho * a, 1e6)
            elif ka < 1/8.9:
                self.rho = max(self.rho / a, rho0)
            return self.rho
    
        t_start = time.time()
        
        for i in range(max_iter):
            
            # ----------------------------------------
            # primal update
            
            wrhoDTu = w/self.rho - DTu
            xi1 = self.proj_inf(wrhoDTu, self.reg)
            uzrho = u + z/self.rho
            xi2 = uzrho - 1/self.rho * self.prox_f(uzrho * self.rho)
            rhs = self.D @ (w/self.rho - xi1) - z/self.rho + xi2
            u = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            DTu = self.D.t() @ u
            
            # ----------------------------------------
            # dual update
            w = w - 1.618 * self.rho * (DTu + xi1)
            z = z + 1.618 * self.rho * (u - xi2)
            
            # ----------------------------------------
            # convergence check
            if i % 44 == 0:
                primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3 = self.fea_compute(w, u, z, xi1, xi2, DTu)
                
                primal_fea1_history.append(primal_fea1)
                primal_fea2_history.append(primal_fea2)
                dual_fea1_history.append(dual_fea1)
                dual_fea2_history.append(dual_fea2)
                dual_fea3_history.append(dual_fea3)
                
                primal_fea = max(primal_fea1, primal_fea2)
                dual_fea = max(dual_fea1, dual_fea2, dual_fea3)
                stop_primal, stop_dual = primal_fea, dual_fea
                if convergence_monitor is not None:
                    monitored = convergence_monitor(w, u, z, xi1, xi2, DTu)
                    stop_primal, stop_dual = max(monitored[:2]), max(monitored[2:])
                    self.convergence_monitor_history.append({
                        'iteration': i + 1, 'residuals': [float(value) for value in monitored],
                        'native_primal': float(primal_fea), 'native_dual': float(dual_fea),
                    })

            current_loss = self.objective.get_arrogate_loss(w)
            objective_gap = abs(current_loss - previous_loss) / (
                1.0 / self.num_row + abs(previous_loss))
            previous_loss = current_loss
            if self.store:
                train_losses.append(current_loss)

            if i % 44 == 0:
                if stop_primal < tol and stop_dual < tol or (i >= 500 and objective_gap < objtol and stop_primal < 1e1 * tol and stop_dual < 1e1 * tol):
                    self.stop_reason = ("kkt_converged" if max(stop_primal, stop_dual) < tol
                                        else "objtol_converged")
                    current_train_accuracy = calculate_accuracy(
                        w, self.objective.X, self.objective.y, loss=self.loss)
                    if not self.store:
                        train_losses.append(current_loss)
                    train_acc_array.append(current_train_accuracy)
                    if self.test_objective is not None:
                        test_acc_array.append(calculate_accuracy(
                            w, self.test_objective.X, self.test_objective.y, loss=self.loss))
                        test_losses.append(self.test_objective.get_arrogate_loss(w))
                    current_duration = time.time() - t_start
                    time_array.append(current_duration)
                    reported = monitored if convergence_monitor is not None else (
                        primal_fea1, primal_fea2, dual_fea1, dual_fea2, dual_fea3)
                    print(f"ADMM stopped after {i + 1} iterations: {self.stop_reason}; "
                          f"reported KKT residuals: {[float(v) for v in reported]}")
                    print(f"Final loss: {current_loss:.6e} \n"
                        f"train accuracy: {current_train_accuracy:.4f} \n"
                        f"w nnz: {(abs(w) > 1e-6).sum().item()} / {w.numel()} ({100 * (abs(w) > 1e-6).sum().item() / w.numel():.2f}%)")
                    break


            # ----------------------------------------
            # print intermediate results
            if verbose and i % 10 == 0:
                current_train_accuracy = calculate_accuracy(
                    w, self.objective.X, self.objective.y, loss=self.loss)
                current_duration = time.time() - t_start
                print(f"Iteration = {i:3d} | rho = {self.rho:.4e} | "
                      f"loss = {current_loss:.6e} | "
                    f"train acc = {current_train_accuracy:.4f} | "
                    f"duration = {current_duration:.4f} | ")

            # ----------------------------------------
            # update penalty parameter rho
            if i % 44 == 0:
                self.rho = update_rho_ADMM(primal_fea, dual_fea)
            
            if verbose and i % 44 == 0:
                print(f"Iteration = {i:3d} | rho = {self.rho:.4e} | "
                    f"primal fea1 = {primal_fea1:.4e} | "
                    f"primal fea2 = {primal_fea2:.4e} | "
                    f"dual fea1 = {dual_fea1:.4e} | "
                    f"dual fea2 = {dual_fea2:.4e} | "
                    f"dual fea3 = {dual_fea3:.4e} |")
                
            # ----------------------------------------
            # store training progress
            if self.store:
                if not verbose or i % 10 != 0:
                    current_train_accuracy = calculate_accuracy(
                        w, self.objective.X, self.objective.y, loss=self.loss)
                train_acc_array.append(current_train_accuracy)
                if self.test_objective is not None:
                    test_acc_array.append(calculate_accuracy(
                        w, self.test_objective.X, self.test_objective.y, loss=self.loss))
                    test_loss = self.test_objective.get_arrogate_loss(w)
                    test_losses.append(test_loss)
                time_array.append(time.time() - t_start)
                    
        self.u, self.z, self.w = u, z, w
        self.xi1, self.xi2, self.DTu = xi1, xi2, DTu
        self.ADMM_iterations = i + 1
        return u, z, w, train_losses, train_acc_array, time_array, test_losses, test_acc_array, \
            primal_fea1_history, primal_fea2_history, dual_fea1_history, dual_fea2_history, dual_fea3_history
