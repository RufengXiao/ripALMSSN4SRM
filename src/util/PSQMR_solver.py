# -*- coding: utf-8 -*-
"""
Created on Tue Oct 24 16:47:54 2023

@author: XRF
"""

import math
import torch

def psqmr(Amatvec, b, x0=None, stagnate_check_psqmr=100, minitpsqmr=5, tol=None, maxit=None, M_inv_diag=None, debug=False):
    N = len(b)
    device = b.device
    dtype = b.dtype # 保持与输入一致

    if maxit is None:
        maxit = max(50, int(math.ceil(math.sqrt(N)))) 
    if tol is None:
        # 使用相对残差准则
        tol = 1e-6 * torch.norm(b)

    # 初始 Guess
    x = x0.clone() if x0 is not None else torch.zeros_like(b)

    # 初始残差
    r = b - Amatvec(x) if x0 is not None else b.clone()
    
    err = torch.norm(r)
    resnrm = [err.item()]
    
    # 预处理
    q = M_inv_diag * r if M_inv_diag is not None else r.clone()
    
    tau_old = torch.norm(q)
    rho_old = torch.dot(r, q)
    theta_old = 0.0
    d = torch.zeros_like(b)
    res = r.clone() # 这里的 res 是用于 QMR 准则相容的残差估计
    Ad = torch.zeros_like(b)

    tiny = 1e-30 # 根据 float64/float32 调整
    
    for i in range(1, maxit + 1):
        Aq = Amatvec(q)
        sigma = torch.dot(q, Aq)
        
        if abs(sigma) < tiny:
            solve_ok = 2 # Breakdown (e.g. sigma=0 inside PCG logic)
            break
        
        alpha = rho_old / sigma
        r = r - alpha * Aq
        
        u = M_inv_diag * r if M_inv_diag is not None else r.clone()

        # QMR Smoothing parameters
        theta = torch.norm(u) / (tau_old + tiny) # avoid div by zero
        c = 1.0 / math.sqrt(1.0 + theta.item()**2)
        
        tau = tau_old * theta * c
        gam = (c**2) * (theta_old**2)
        eta = (c**2) * alpha

        # Update QMR direction d and solution x
        # d = gam * d + eta * q
        d.mul_(gam).add_(q, alpha=eta.item()) # In-place update for efficiency
        x.add_(d)                            # In-place update

        # Update residual estimate (without recomputing Ax)
        # Ad = gam * Ad + eta * Aq
        Ad.mul_(gam).add_(Aq, alpha=eta.item()) # In-place update
        res.sub_(Ad)                            # In-place update
        
        err = torch.norm(res)
        resnrm.append(err.item())

        # 检查收敛
        if err < tol and i > minitpsqmr:
            solve_ok = 1
            break

        # 停滞检查优化：避免在 GPU 上创建过多小 Tensor
        if i > stagnate_check_psqmr and i > 11:
            if abs(resnrm[-1] - resnrm[-10]) / (resnrm[-10] + tiny) < 1e-4:
                solve_ok = -1
                break

        rho = torch.dot(r, u)
        if abs(rho) < tiny:
            solve_ok = 2
            break

        beta = rho / rho_old
        q = u + beta * q

        rho_old = rho
        tau_old = tau
        theta_old = theta
    else:
        solve_ok = -2 # 达到最大迭代次数

    return x, resnrm, solve_ok