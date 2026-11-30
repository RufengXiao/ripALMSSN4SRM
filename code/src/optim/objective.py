# -*- coding: utf-8 -*-
"""
Created on Fri Aug 18 08:59:28 2023

@author: XRF
"""
import torch
import torch.nn.functional as F
import math

def get_erm_weights(n):
    return torch.ones(n, dtype=torch.float64) / n

def get_extremile_weights(n, r):
    return (
        (torch.arange(n, dtype=torch.float64) + 1) ** r
        - torch.arange(n, dtype=torch.float64) ** r
    ) / (n**r)

def get_superquantile_weights(n, q):
    weights = torch.zeros(n, dtype=torch.float64)
    idx = math.floor(n * q)
    frac = 1 - (n - idx - 1) / (n * (1 - q))
    if frac > 1e-12:
        weights[idx] = frac
        weights[(idx + 1) :] = 1 / (n * (1 - q))
    else:
        weights[idx:] = 1 / (n - idx)
    return weights

def get_esrm_weights(n, rho):
    upper = torch.exp(rho * ((torch.arange(n, dtype=torch.float64) + 1) / n))
    lower = torch.exp(rho * (torch.arange(n, dtype=torch.float64) / n))
    return math.exp(-rho) * (upper - lower) / (1 - math.exp(-rho))

def get_weights(name, weight_function_arg=None):
    if name == "erm":
        return get_erm_weights
    elif name == "extremile":
        return lambda n: get_extremile_weights(n, weight_function_arg)
    elif name == "superquantile":
        return lambda n: get_superquantile_weights(n, weight_function_arg)
    elif name == "esrm":
        return lambda n: get_esrm_weights(n, weight_function_arg)
    else:
        raise ValueError(
            f"Unrecognized framework '{name}'! Options: ['erm','extremile','superquantile','esrm']"
        )
    
def binary_cross_entropy_loss(w, X, y):
    logits = torch.matmul(X, w)
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, y.double(), reduction="none"
    )

def binary_cross_entropy_gradient(w, X, y):
    logits = torch.matmul(X, w)
    p = 1. / (1. + torch.exp(-logits))
    return (p - y)[:, None] * X

def hinge_loss(w, X, y):
    return torch.maximum(1 - y * torch.matmul(X, w), torch.zeros(y.shape,dtype=torch.float64))

def smoothed_hinge_loss(w, X, y):
    margin = 1 - y * torch.matmul(X, w)
    loss = torch.where(
        margin <= 0,
        torch.zeros_like(margin, dtype=torch.float64),
        torch.where(
            margin < 1,
            0.5 * margin ** 2,
            margin - 0.5
        )
    )
    return loss

def smoothed_hinge_gradient(w, X, y):
    y = y.double()
    margin = 1 - y * torch.matmul(X, w)  # shape: (N,)
    grad = torch.zeros_like(X, dtype=torch.float64)  # shape: (N, d)
    
    mask1 = (margin > 0) & (margin < 1)  # shape: (N,)
    mask2 = margin >= 1                   # shape: (N,)
    
    mask1 = mask1[:, None]               # shape: (N, 1)
    mask2 = mask2[:, None]               # shape: (N, 1)
    
    grad += torch.where(mask1, -y[:, None] * margin[:, None] * X, torch.zeros_like(X, dtype=torch.float64))
    grad += torch.where(mask2, -y[:, None] * X, torch.zeros_like(X, dtype=torch.float64))
    
    return grad    

def hinge_loss_gradient(w, X, y):
    y = y.double()
    margin = 1 - y * torch.matmul(X, w)  # shape: (N,)
    mask = margin > 0                   # shape: (N,)
    mask = mask[:, None]               # shape: (N, 1)
    grad = torch.where(mask, -y[:, None] * X, torch.zeros_like(X, dtype=torch.float64))
    return grad

def multinomial_cross_entropy_loss(w, X, y, n_class):
    W = w.view(-1, n_class)
    logits = torch.matmul(X, W)
    return torch.nn.functional.cross_entropy(logits, y, reduction="none")

def get_loss(name, n_class=None):
    if name == "binary_cross_entropy":
        return binary_cross_entropy_loss
    elif name == "multinomial_cross_entropy":
        return lambda w, X, y: multinomial_cross_entropy_loss(w, X, y, n_class)
    elif name == "hinge":
        return hinge_loss
    elif name == "smoothed_hinge":
        return smoothed_hinge_loss
    else:
        raise ValueError(
            f"Unrecognized loss '{name}'! Options: ['binary_cross_entropy', 'multinomial_cross_entropy', 'hinge']"
        )

def get_grad_batch(name, n_class=None):
    if name == "hinge":
        return hinge_loss_gradient
    elif name == "binary_cross_entropy":
        return binary_cross_entropy_gradient
    elif name == "smoothed_hinge":
        pass
    else:
        raise NotImplementedError

class ORMObjective:
    def __init__(
        self, X, y, weight_function="extremile", weight_function_arg=None, loss="squared_error", l1_reg=None, n_class=None
    ):
        self.X = X.clone()
        self.y = y.clone()
        if loss == "binary_cross_entropy":
            self.y[self.y == -1] = 0  # Convert -1 labels to 0 for binary cross-entropy
        self.n, self.d = X.shape
        self.weight_function = get_weights(weight_function, weight_function_arg)
        self.loss = get_loss(loss, n_class=n_class)
        self.n_class = n_class
        self.l1_reg = l1_reg
        self.sigmas = self.weight_function(self.n)
        self.grad_batch = get_grad_batch(loss, n_class=n_class)

    def get_batch_loss(self, w, include_reg=True):
        with torch.no_grad():
            losses = self.loss(w, self.X, self.y)
            sorted_losses = torch.sort(losses.reshape(-1), stable=True)[0]
            risk = torch.dot(self.sigmas.reshape(-1), sorted_losses)
            if self.l1_reg and include_reg:
                risk += self.l1_reg * torch.norm(w,p=1,dim=0).item()
            return risk

    def get_batch_subgrad(self, w, idx=None, include_reg=True):
        if idx is not None:
            X, y = self.X[idx], self.y[idx]
            sigmas = self.weight_function(len(X))
        else:
            X, y = self.X, self.y
            sigmas = self.sigmas
        sorted_losses, perm = torch.sort(self.loss(w, X, y), stable=True)
        g = torch.matmul(sigmas, self.grad_batch(w, X, y)[perm])
        if self.l1_reg and include_reg:
            res = torch.zeros(w.shape)
            res[w > 0] = 1
            res[w < 0] = -1
            res[w == 0] = 0 # torch.rand(1) * 2 - 1
            g += res * self.l1_reg
        return g
    
    def get_indiv_loss(self, w, with_grad=False):
        if with_grad:
            return self.loss(w, self.X, self.y)
        else:
            with torch.no_grad():
                return self.loss(w, self.X, self.y)
    
    def get_indiv_loss_idx(self, w, idx=None):
        if not (idx is None):
            return self.loss(w, self.X[idx], self.y[idx])
        else:
            with torch.no_grad():
                return self.loss(w, self.X, self.y)

    @torch.no_grad()
    def get_indiv_grad(self, w, X=None, y=None):
        if not (X is None):
            return self.grad_batch(w, X, y)
        else:
            return self.grad_batch(w, self.X, self.y)
    
    def get_indiv_grad_idx(self, w, idx=None):
        if not (idx is None):
            return self.grad_batch(w, self.X[idx], self.y[idx])
        else:
            return self.grad_batch(w, self.X, self.y)
        
    def get_batch_subgrad(self, w, idx=None, include_reg=True):
        return self.get_batch_subgrad_oracle(w, idx=idx, include_reg=include_reg)
    
    @torch.no_grad()
    def get_batch_subgrad_oracle(self, w, idx=None, include_reg=True):
        if idx is not None:
            X, y = self.X[idx], self.y[idx]
            sigmas = self.weight_function(len(X))
        else:
            X, y = self.X, self.y
            sigmas = self.sigmas
        sorted_losses, perm = torch.sort(self.loss(w, X, y), stable=True)
        q = sigmas
        g = torch.matmul(q, self.grad_batch(w, X, y)[perm])
        if self.l1_reg and include_reg:
            res = torch.zeros(w.shape)
            res[w > 0] = 1
            res[w < 0] = -1
            res[w == 0] = 0 # torch.rand(1) * 2 - 1
            g += res * self.l1_reg
        return g
    
class rankbasedObjective:
    def __init__(
        self, X, y, weight_function="erm", \
        weight_function_arg=None, \
        loss="binary_cross_entropy",l1_reg=None, \
        n_class=None
    ):
        self.X = X.clone()
        self.y = y.clone()
        if loss == "binary_cross_entropy":
            self.y[self.y == -1] = 0  # Convert -1 labels to 0 for binary cross-entropy
        self.n, self.d = X.shape
        weight_function = get_weights(weight_function, weight_function_arg)
        self.weight_function = weight_function
        # The manuscript objective uses spectral weights that sum to one.
        # Keep the solver on that same mean-loss scale; lambda is therefore
        # the manuscript-scale coefficient, not an implicit n*lambda value.
        self.sigmas = self.weight_function(self.n)
        self.loss = get_loss(loss, n_class=n_class)
        self.n_class = n_class
        self.l1_reg = l1_reg
        
    def get_arrogate_loss(self, w, include_reg=True):
        with torch.no_grad():
            losses = self.loss(w, self.X, self.y)
            sort_losses = torch.sort(losses, stable=False)[0]
            sigmas = self.sigmas
            risk = torch.dot(sigmas, sort_losses)
            risk = risk.item()
            if include_reg:
                risk += self.l1_reg * torch.norm(w,p=1,dim=0).item()
            return risk

    def get_indiv_loss(self, w, with_grad=False):
        if with_grad:
            return self.loss(w, self.X, self.y)
        else:
            with torch.no_grad():
                return self.loss(w, self.X, self.y)
