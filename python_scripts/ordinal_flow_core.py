from __future__ import annotations

import os
# Prevent OpenMP runtime crashes and thread contention
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import math
from typing import Dict, Optional, Tuple, Any, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from nflows.transforms.splines.rational_quadratic import (
    unconstrained_rational_quadratic_spline as uRQS,
)
from nflows.transforms.autoregressive import (
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform,
)
from nflows.distributions.normal import StandardNormal
from nflows.flows import Flow
from statsmodels.miscmodels.ordinal_model import OrderedModel

import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning

torch.set_default_dtype(torch.float64)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SQRT2 = math.sqrt(2.0)
LOG_HALF = math.log(0.5)

# ----------------------------------------------------------------------
# Numerical & Statistical Helpers
# ----------------------------------------------------------------------

def softplus_inv(y: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    y = torch.clamp(y, min=eps)
    return torch.log(torch.expm1(y))

def log_ndtr(z: torch.Tensor) -> torch.Tensor:
    return LOG_HALF + torch.log(torch.special.erfc(-z / SQRT2) + 1e-12)

def log_surv_ndtr(z: torch.Tensor) -> torch.Tensor:
    return LOG_HALF + torch.log(torch.special.erfc(z / SQRT2) + 1e-12)

def log_diff_normal_cdfs(zl: torch.Tensor, zu: torch.Tensor) -> torch.Tensor:
    assert zl.shape == zu.shape
    left_mask = (zu <= 0) & (zl <= 0)
    right_mask = (zu >= 0) & (zl >= 0)
    mid_mask = ~(left_mask | right_mask)
    out = torch.empty_like(zu)

    if left_mask.any():
        a = log_ndtr(zu[left_mask])
        b = log_ndtr(zl[left_mask])
        out[left_mask] = a + torch.log1p(-torch.exp(b - a) + 1e-12)

    if right_mask.any():
        a = log_surv_ndtr(zl[right_mask])
        b = log_surv_ndtr(zu[right_mask])
        out[right_mask] = a + torch.log1p(-torch.exp(b - a) + 1e-12)

    if mid_mask.any():
        phi_u = Normal(0.0, 1.0).cdf(zu[mid_mask])
        phi_l = Normal(0.0, 1.0).cdf(zl[mid_mask])
        diff = torch.clamp(phi_u - phi_l, min=1e-12)
        out[mid_mask] = torch.log(diff)
    return out

def normalize_probs(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0)
    return p / p.sum(axis=1, keepdims=True)

# ----------------------------------------------------------------------
# Probability Estimands
# ----------------------------------------------------------------------

def category_effect_from_probs(p1: np.ndarray, p0: np.ndarray) -> np.ndarray:
    return np.mean(normalize_probs(p1) - normalize_probs(p0), axis=0)

def cumulative_ge_from_probs(p: np.ndarray) -> np.ndarray:
    p = normalize_probs(p)
    return np.cumsum(p[:, ::-1], axis=1)[:, ::-1]

def cumulative_ge_effect_from_probs(p1: np.ndarray, p0: np.ndarray) -> np.ndarray:
    return np.mean(cumulative_ge_from_probs(p1) - cumulative_ge_from_probs(p0), axis=0)[1:]

def wasserstein_unit_from_probs(p1: np.ndarray, p0: np.ndarray) -> float:
    p1_bar = normalize_probs(p1).mean(axis=0)
    p0_bar = normalize_probs(p0).mean(axis=0)
    cdf1 = np.cumsum(p1_bar)
    cdf0 = np.cumsum(p0_bar)
    return float(np.sum(np.abs(cdf1[:-1] - cdf0[:-1])))

def effects_from_counterfactual_probs(p1: np.ndarray, p0: np.ndarray) -> Dict[str, object]:
    p1, p0 = normalize_probs(p1), normalize_probs(p0)
    return {
        "category_effect": category_effect_from_probs(p1, p0),
        "cum_ge_effect": cumulative_ge_effect_from_probs(p1, p0),
        "wasserstein_unit": wasserstein_unit_from_probs(p1, p0),
    }

# ----------------------------------------------------------------------
# Core Neural Network Modules
# ----------------------------------------------------------------------

class GlobalRQS1D(nn.Module):
    def __init__(self, K=16, bounds=8.0, min_bin_width=1e-3, min_bin_height=1e-3, min_derivative=1e-3):
        super().__init__()
        self.K = K
        self.bound = float(bounds)
        self.min_bin_width, self.min_bin_height, self.min_derivative = min_bin_width, min_bin_height, min_derivative
        self.unnorm_widths = nn.Parameter(torch.zeros(K))
        self.unnorm_heights = nn.Parameter(torch.zeros(K))
        self.unnorm_derivs = nn.Parameter(torch.full((K + 1,), softplus_inv(torch.tensor(1.0))))

    def _expand_params(self, batch_size):
        return (
            self.unnorm_widths.view(1, 1, -1).expand(batch_size, 1, self.K),
            self.unnorm_heights.view(1, 1, -1).expand(batch_size, 1, self.K),
            self.unnorm_derivs.view(1, 1, -1).expand(batch_size, 1, self.K + 1)
        )

    def inverse(self, e):
        e_in = e.unsqueeze(-1) if e.dim() == 1 else e
        w, h, d = self._expand_params(e_in.shape[0])
        z, _ = uRQS(
            inputs=e_in, unnormalized_widths=w, unnormalized_heights=h, unnormalized_derivatives=d,
            inverse=True, tails='linear', tail_bound=self.bound,
            min_bin_width=self.min_bin_width, min_bin_height=self.min_bin_height, min_derivative=self.min_derivative,
        )
        return z.squeeze(-1)


class OrderedFlowModel(nn.Module):
    def __init__(self, p, J, q=0, flow_bins=16, bounds=8.0, min_gap=1e-4):
        super().__init__()
        self.p, self.q, self.J, self.min_gap = p, q, J, min_gap
        
        self.theta = nn.Parameter(torch.ones(p))
        
        self.alpha1_intercept = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        self.alpha1_gamma = nn.Parameter(torch.zeros(q)) if q > 0 else None

        if self.J > 2:
            self.gap_intercepts_raw = nn.Parameter(torch.full((self.J - 2,), softplus_inv(torch.tensor(0.5))))
            self.gap_gammas = nn.Parameter(torch.zeros(self.J - 2, q)) if q > 0 else None
        else:
            self.register_parameter('gap_intercepts_raw', None)
            self.register_parameter('gap_gammas', None)

        self.a_raw = nn.Parameter(softplus_inv(torch.tensor(1.0)), requires_grad=True)
        self.b = nn.Parameter(torch.tensor(0.0), requires_grad=True)
        self.flow = GlobalRQS1D(K=flow_bins, bounds=bounds)

    @property
    def beta(self) -> torch.Tensor:
        # Analytically guarantee unit L2 norm during training
        eps = 1e-12
        norm = torch.norm(self.theta, p=2)
        return self.theta / torch.clamp(norm, min=eps)

    def alphas_obs(self, Z=None):
        n = 1 if Z is None else Z.shape[0]
        alpha1 = self.alpha1_intercept.expand(n) if self.q == 0 or Z is None else self.alpha1_intercept + Z.matmul(self.alpha1_gamma)
        if self.J == 2: return alpha1.unsqueeze(1)

        alphas = torch.empty(n, self.J - 1, dtype=alpha1.dtype, device=alpha1.device)
        alphas[:, 0] = alpha1
        
        gaps_raw = self.gap_intercepts_raw.unsqueeze(0) if self.q == 0 or Z is None else self.gap_intercepts_raw.unsqueeze(0) + Z.matmul(self.gap_gammas.T)
        gaps = torch.nn.functional.softplus(gaps_raw) + self.min_gap
        
        for k in range(1, self.J - 1):
            alphas[:, k] = alphas[:, k-1] + gaps[:, k-1] if gaps.dim() > 1 else alphas[:, k-1] + gaps[k-1]
        return alphas

    def _get_z_bounds(self, X, Z=None):
        eta = X.matmul(self.beta)
        alphas = self.alphas_obs(Z)
        B = torch.empty(X.shape[0], self.J + 1, dtype=X.dtype, device=X.device)
        B[:, 0], B[:, -1] = -torch.inf, torch.inf
        B[:, 1:-1] = alphas
        
        E = B - eta.unsqueeze(1)
        E_flat = E.reshape(-1)
        Z_flat = torch.empty_like(E_flat)
        Z_flat[E_flat == -torch.inf] = -torch.inf
        Z_flat[E_flat == torch.inf] = torch.inf
        
        finite_mask = torch.isfinite(E_flat)
        if finite_mask.any():
            # Apply learnable location (b) and scale (a) to the threshold difference
            a = torch.nn.functional.softplus(self.a_raw)
            Z_flat[finite_mask] = self.flow.inverse((E_flat[finite_mask] - self.b) / a)
            
        return Z_flat.reshape(X.shape[0], self.J + 1)

    def predict_proba(self, X, Z=None):
        z = self._get_z_bounds(X, Z)
        cdf_u = torch.full_like(z, torch.nan)
        cdf_u[torch.isneginf(z)], cdf_u[torch.isposinf(z)] = 0.0, 1.0
        finite_z = torch.isfinite(z)
        if finite_z.any():
            cdf_u[finite_z] = Normal(0.0, 1.0).cdf(z[finite_z])
        probs = cdf_u[:, 1:] - cdf_u[:, :-1]
        return torch.clamp(probs, min=1e-12, max=1.0)

    def neg_loglik(self, X, y, Z=None):
        z = self._get_z_bounds(X, Z)
        y_idx = (y.long() - 1).view(-1, 1)
        zl = z.gather(1, y_idx).squeeze(1)
        zu = z.gather(1, y_idx + 1).squeeze(1)
        return -torch.mean(log_diff_normal_cdfs(zl, zu))


class ModelFreeConditionalFlowModel(nn.Module):
    def __init__(self, p, J, flow_bins=16, bounds=8.0, min_gap=1e-4, hidden_features=32, penalty=0.0):
        super().__init__()
        self.p, self.J, self.min_gap, self.penalty = p, J, min_gap, float(penalty)
        
        transform = MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
            features=1, hidden_features=hidden_features, context_features=p,
            num_bins=flow_bins, tail_bound=bounds, tails='linear'
        )
        self.flow = Flow(transform=transform, distribution=StandardNormal(shape=[1]))
        self.alpha1_intercept = nn.Parameter(torch.tensor(0.0))
        self.gap_intercepts_raw = nn.Parameter(torch.full((self.J - 2,), softplus_inv(torch.tensor(0.5)))) if J > 2 else None
        # Context inputs are standardized with fixed buffers 
        self.register_buffer("x_mean", torch.zeros(p))
        self.register_buffer("x_sd", torch.ones(p))

    def set_scaler(self, X):
        sd = X.std(0)
        self.x_mean.copy_(X.mean(0))
        self.x_sd.copy_(torch.where(sd > 1e-8, sd, torch.ones_like(sd)))

    def _get_z_bounds(self, X):
        n = X.shape[0]
        alpha1 = self.alpha1_intercept.expand(n)
        B = torch.empty(n, self.J + 1, dtype=X.dtype, device=X.device)
        B[:, 0], B[:, -1] = -torch.inf, torch.inf
        B[:, 1] = alpha1
        
        if self.J > 2:
            gaps = torch.nn.functional.softplus(self.gap_intercepts_raw) + self.min_gap
            for k in range(2, self.J):
                B[:, k] = B[:, k-1] + gaps[k-2]

        B_flat = B.reshape(-1, 1)
        Xs = (X - self.x_mean) / self.x_sd
        X_expanded = Xs.unsqueeze(1).expand(-1, self.J + 1, -1).reshape(-1, self.p)
        
        z_flat = torch.full_like(B_flat, torch.nan)
        z_flat[B_flat == -torch.inf] = -torch.inf
        z_flat[B_flat == torch.inf] = torch.inf
        
        finite_mask = torch.isfinite(B_flat).squeeze(1)
        if finite_mask.any():
            z_finite, _ = self.flow._transform.forward(B_flat[finite_mask], context=X_expanded[finite_mask])
            z_flat[finite_mask, :] = z_finite
            
        return z_flat.reshape(n, self.J + 1)

    def predict_proba(self, X):
        z = self._get_z_bounds(X)
        cdf_u = torch.full_like(z, torch.nan)
        cdf_u[torch.isneginf(z)], cdf_u[torch.isposinf(z)] = 0.0, 1.0
        finite_z = torch.isfinite(z)
        if finite_z.any():
            cdf_u[finite_z] = Normal(0.0, 1.0).cdf(z[finite_z])
        probs = cdf_u[:, 1:] - cdf_u[:, :-1]
        return torch.clamp(probs, min=1e-12, max=1.0)

    def data_nll(self, X, y):
        z = self._get_z_bounds(X)
        y_idx = (y.long() - 1).view(-1, 1)
        zl = z.gather(1, y_idx).squeeze(1)
        zu = z.gather(1, y_idx + 1).squeeze(1)
        return -torch.mean(log_diff_normal_cdfs(zl, zu))

    def neg_loglik(self, X, y):
        nll = self.data_nll(X, y)
        if self.penalty > 0:  # ridge on the context network (training objective only)
            nll = nll + self.penalty * sum((w ** 2).sum() for n, w in self.flow.named_parameters() if "weight" in n)
        return nll


# ----------------------------------------------------------------------
# Standardized Training Routine
# ----------------------------------------------------------------------

def train_flow_model(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, Z: Optional[torch.Tensor] = None,
    epochs: int = 300, lr: float = 5e-3, use_lbfgs: bool = True,
    patience: int = 15, delta_eps: float = 1e-4, verbose: bool = False
) -> Dict[str, Any]:
    
    # Warm start
    for name, param in model.named_parameters():
        if "flow" in name: param.requires_grad = False

    def _nll():
        return model.neg_loglik(X, y, Z) if Z is not None else model.neg_loglik(X, y)

    def _snapshot():
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Best-iterate tracking
    best_nll = float('inf')
    best_state = None
    patience_ref = float('inf')
    neg_streak = 0
    history = {'train_nll': []}

    opt_adam = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    
    for ep in range(1, epochs + 1):
        if ep == 21:
            for name, param in model.named_parameters():
                if "flow" in name: param.requires_grad = True
            
            flow_params = [p for n, p in model.named_parameters() if "flow" in n]
            non_flow_params = [p for n, p in model.named_parameters() if "flow" not in n and p.requires_grad]
            
            opt_adam = optim.Adam([
                {"params": flow_params, "lr": lr * 0.1},
                {"params": non_flow_params, "lr": lr}
            ])
        
        opt_adam.zero_grad()
        loss = _nll()
        if torch.isnan(loss): break
        cur_nll = float(loss.detach())
        history['train_nll'].append(cur_nll)

        # loss belongs to the current 
        if cur_nll < best_nll:
            best_nll = cur_nll
            best_state = _snapshot()
        # early-stopping patience uses a minimum-improvement threshold
        if cur_nll < patience_ref - delta_eps:
            patience_ref = cur_nll
            neg_streak = 0
        else:
            neg_streak += 1

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt_adam.step()

        if ep > 30 and neg_streak >= patience:
            if verbose: print(f"Adam early stopping at epoch {ep}")
            break

    # the parameters after the final Adam step have not been evaluated yet
    with torch.no_grad():
        final_nll = float(_nll())
    if np.isfinite(final_nll) and final_nll < best_nll:
        best_nll, best_state = final_nll, _snapshot()
    if best_state is not None:
        model.load_state_dict(best_state)

    if use_lbfgs:
        opt_lbfgs = optim.LBFGS(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=0.5, max_iter=20, history_size=20, line_search_fn="strong_wolfe"
        )
        def closure():
            opt_lbfgs.zero_grad()
            loss = model.neg_loglik(X, y, Z) if Z is not None else model.neg_loglik(X, y)
            if torch.isnan(loss): return loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            return loss

        for _ in range(15):
            try:
                opt_lbfgs.step(closure)
                # LBFGS
                with torch.no_grad():
                    cur_nll = float(_nll())
                if not np.isfinite(cur_nll): break
                history['train_nll'].append(cur_nll)
                if cur_nll < best_nll:
                    best_nll = cur_nll
                    best_state = _snapshot()
            except Exception:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history['best_nll'] = best_nll
    return history

# ----------------------------------------------------------------------
# Estimator API / Wrappers
# ----------------------------------------------------------------------

class BaseOrdinalFlowEstimator:
    def __init__(self, **kwargs):
        self.model = None
        self.history = None
        self.config = kwargs

    def _prepare_data(self, X, y=None, Z=None):
        X_t = torch.as_tensor(X, dtype=torch.float64, device=device)
        y_t = torch.as_tensor(y, dtype=torch.float64, device=device) if y is not None else None
        Z_t = torch.as_tensor(Z, dtype=torch.float64, device=device) if Z is not None else None
        return X_t, y_t, Z_t

    def predict_proba(self, X, Z=None) -> np.ndarray:
        self.model.eval()
        X_t, _, Z_t = self._prepare_data(X, Z=Z)
        with torch.no_grad():
            probs = self.model.predict_proba(X_t, Z_t) if Z_t is not None else self.model.predict_proba(X_t)
        return probs.cpu().numpy()

    def counterfactual_probs(self, X, treatment_idx: int, Z=None, zero_idx=None, z_treatment_idx=None,
                             z_zero_idx=None):
        """zero_idx: columns set to 0 in both counterfactuals (other arms of a multi-arm
        treatment), so the contrast is treatment arm vs. reference arm for every unit.
        z_treatment_idx / z_zero_idx: the same for the threshold covariates Z, when the treatment
        (and other arms) also enter the thresholds (treatment-dependent thresholds)."""
        X_t, _, Z_t = self._prepare_data(X, Z=Z)
        X1, X0 = X_t.clone(), X_t.clone()
        X1[:, treatment_idx] = 1.0
        X0[:, treatment_idx] = 0.0
        if zero_idx is not None and len(zero_idx) > 0:
            X1[:, list(zero_idx)] = 0.0
            X0[:, list(zero_idx)] = 0.0
        Z1 = Z0 = Z_t
        if Z_t is not None and (z_treatment_idx is not None or z_zero_idx):
            Z1, Z0 = Z_t.clone(), Z_t.clone()
            if z_treatment_idx is not None:
                Z1[:, z_treatment_idx] = 1.0
                Z0[:, z_treatment_idx] = 0.0
            if z_zero_idx:
                Z1[:, list(z_zero_idx)] = 0.0
                Z0[:, list(z_zero_idx)] = 0.0

        self.model.eval()
        with torch.no_grad():
            p1 = self.model.predict_proba(X1, Z1) if Z1 is not None else self.model.predict_proba(X1)
            p0 = self.model.predict_proba(X0, Z0) if Z0 is not None else self.model.predict_proba(X0)
        return p1.cpu().numpy(), p0.cpu().numpy()

    def compute_effects(self, X, treatment_idx: int, Z=None, zero_idx=None, z_treatment_idx=None,
                        z_zero_idx=None) -> Dict[str, object]:
        p1, p0 = self.counterfactual_probs(X, treatment_idx, Z, zero_idx=zero_idx, z_treatment_idx=z_treatment_idx,
                                           z_zero_idx=z_zero_idx)
        return effects_from_counterfactual_probs(p1, p0)

    def bootstrap_effects(self, X, y, treatment_idx: int, Z=None, B: int = 100) -> pd.DataFrame:
        if self.model is None:
            raise ValueError("Model must be fit on full data before bootstrapping.")
        
        X_t, y_t, Z_t = self._prepare_data(X, y, Z)
        n = len(X_t)
        results = []

        print(f"Starting {B} bootstrap iterations for effects...")
        for b in range(B):
            # stratify by treatment arm 
            idx = torch.empty(n, dtype=torch.long, device=device)
            arm = X_t[:, treatment_idx]
            for c in torch.unique(arm):
                c_mask = (arm == c)
                c_indices = torch.where(c_mask)[0]
                idx[c_mask] = c_indices[torch.randint(0, len(c_indices), (len(c_indices),), device=device)]
                
            Xb, yb = X_t[idx], y_t[idx]
            Zb = Z_t[idx] if Z_t is not None else None
            
            estimator = self.__class__(**self.config)
            
            estimator.model = self._build_model(X_t.shape[1])
            
            estimator.model.load_state_dict(self.model.state_dict())
            
            train_flow_model(estimator.model, Xb, yb, Z=Zb, epochs=30, lr=1e-3, use_lbfgs=True, verbose=False)
            
            eff = estimator.compute_effects(X_t, treatment_idx, Z=Z_t)
            
            flat_eff = {"wasserstein_unit": eff["wasserstein_unit"]}
            for i, val in enumerate(eff["category_effect"]): flat_eff[f"AME_cat_{i+1}"] = val
            for i, val in enumerate(eff["cum_ge_effect"]): flat_eff[f"CGE_cat_{i+2}"] = val
            results.append(flat_eff)
            
        return pd.DataFrame(results).std()


class StructuredOrdinalFlow(BaseOrdinalFlowEstimator):
    def __init__(self, J: int, q: int = 0, flow_bins: int = 16, bounds: float = 10.0, min_gap: float = 1e-4):
        super().__init__(J=J, q=q, flow_bins=flow_bins, bounds=bounds, min_gap=min_gap)
        self.J, self.q, self.flow_bins, self.bounds, self.min_gap = J, q, flow_bins, bounds, min_gap

    def _build_model(self, p):
        return OrderedFlowModel(p=p, J=self.J, q=self.q, flow_bins=self.flow_bins, bounds=self.bounds, min_gap=self.min_gap).to(device)

    def fit(self, X, y, Z=None, epochs=300, lr=5e-3, use_lbfgs=True, verbose=False):
        X_t, y_t, Z_t = self._prepare_data(X, y, Z)
        self.model = self._build_model(X_t.shape[1])
        
        try:
            dfX = pd.DataFrame(X_t.cpu().numpy(), columns=[f"x{k}" for k in range(X_t.shape[1])])
            y0 = y_t.cpu().numpy().astype(int) - 1
            mod = OrderedModel(y0, dfX, distr='probit')
            
            # suppress statsmodels warnings during warm-start
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                warnings.simplefilter("ignore", category=HessianInversionWarning)
                res = mod.fit(method='bfgs', disp=False)
            
            probit_beta = res.params.values[:X_t.shape[1]]
            thr_vals = np.asarray(res.model.transform_threshold_params(res.params))[1:-1]
            
            # Compute exact norm scale 's'
            s = np.linalg.norm(probit_beta, ord=2)
            s = max(s, 1e-8)
            
            self.model.theta.data = torch.tensor(probit_beta, dtype=torch.float64, device=device)
            self.model.a_raw.data = softplus_inv(torch.tensor(1.0 / s, dtype=torch.float64, device=device))
            self.model.b.data = torch.tensor(-thr_vals[0] / s, dtype=torch.float64, device=device)
            
            if self.J > 2:
                gaps = np.diff(thr_vals) / s
                gaps = np.maximum(gaps, self.min_gap * 10)
                self.model.gap_intercepts_raw.data = softplus_inv(torch.tensor(gaps - self.min_gap, dtype=torch.float64, device=device))
        except Exception as e:
            if verbose: print(f"Probit init skipped: {e}")

        self.history = train_flow_model(self.model, X_t, y_t, Z=Z_t, epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose)
        return self

class ModelFreeOrdinalFlow(BaseOrdinalFlowEstimator):
    def __init__(self, J: int, flow_bins: Optional[int] = None, bounds: float = 10.0, hidden_features: int = 32,
                 penalty: float = 0.0):
        flow_bins = J if flow_bins is None else flow_bins  # default bins = J (see capacity note; was 16)
        super().__init__(J=J, flow_bins=flow_bins, bounds=bounds, hidden_features=hidden_features, penalty=penalty)
        self.J, self.flow_bins, self.bounds, self.hidden_features, self.penalty = J, flow_bins, bounds, hidden_features, penalty

    def _build_model(self, p):
        return ModelFreeConditionalFlowModel(p=p, J=self.J, flow_bins=self.flow_bins, bounds=self.bounds,
                                             hidden_features=self.hidden_features, penalty=self.penalty).to(device)

    def fit(self, X, y, epochs=500, lr=1e-2, use_lbfgs=True, verbose=False):
        X_t, y_t, _ = self._prepare_data(X, y)
        self.model = self._build_model(X_t.shape[1])
        self.model.set_scaler(X_t)
        self.history = train_flow_model(self.model, X_t, y_t, Z=None, epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose)
        return self

# ----------------------------------------------------------------------
# Standard Statsmodels Baseline Fits
# ----------------------------------------------------------------------

def fit_ordered_sm_baseline(X, y, treatment_idx: int = 0, link: str = "probit", zero_idx=None):
    y0 = np.asarray(y, dtype=int) - 1
    X_np = np.asarray(X, dtype=float)
    cols = [f"x{k}" for k in range(X_np.shape[1])]
    dfX = pd.DataFrame(X_np, columns=cols)
    
    mod = OrderedModel(y0, dfX, distr=link)
    
    # Cleanly suppress non-fatal statsmodels warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=HessianInversionWarning)
        res = mod.fit(method="bfgs", disp=False)

    def predict_probs(X_in):
        probs = np.asarray(res.model.predict(res.params, exog=pd.DataFrame(X_in, columns=cols)))
        return normalize_probs(probs)

    X1, X0 = X_np.copy(), X_np.copy()
    X1[:, treatment_idx] = 1.0
    X0[:, treatment_idx] = 0.0
    if zero_idx is not None and len(zero_idx) > 0:
        X1[:, list(zero_idx)] = 0.0
        X0[:, list(zero_idx)] = 0.0
    
    p1, p0 = predict_probs(X1), predict_probs(X0)
    effects = effects_from_counterfactual_probs(p1, p0)
    
    return effects, res


# ----------------------------------------------------------------------
# Shrinkage toward the ordered model + K-fold CV / cross-fitting
# ----------------------------------------------------------------------

class ShrinkOrdinalModel(nn.Module):
    def __init__(self, p, J, link="logit", hidden=16, depth=1, lam=1.0, min_gap=1e-4, free_idx=None):
        super().__init__()
        self.p, self.J, self.link, self.min_gap = p, J, link, min_gap
        self.free_idx = free_idx
        self.delta = (nn.Parameter(torch.zeros(J - 2, dtype=torch.float64))
                      if free_idx is not None and J > 2 else None)
        self.lam = float(lam)
        self.theta = nn.Parameter(torch.zeros(p, dtype=torch.float64))
        self.alpha1 = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.gap_raw = nn.Parameter(torch.full((max(J - 2, 0),), float(softplus_inv(torch.tensor(1.0))),
                                               dtype=torch.float64))
        self.register_buffer("x_mean", torch.zeros(p, dtype=torch.float64))
        self.register_buffer("x_sd", torch.ones(p, dtype=torch.float64))
        layers, d_in = [], p
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.Tanh()]
            d_in = hidden
        last = nn.Linear(d_in, J - 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        # the ordered part settles first, then the deviation is released.
        self.flow_net = nn.Sequential(*layers, last).double()

    def set_scaler(self, X):
        sd = X.std(0)
        self.x_mean.copy_(X.mean(0))
        self.x_sd.copy_(torch.where(sd > 1e-8, sd, torch.ones_like(sd)))

    def deviation(self, X):
        if not math.isfinite(self.lam):
            return torch.zeros(X.shape[0], self.J - 1, dtype=X.dtype, device=X.device)
        return self.flow_net((X - self.x_mean) / self.x_sd)

    def cuts(self, X):
        g = self.deviation(X)
        c = [self.alpha1 - X @ self.theta + g[:, 0]]
        for k in range(1, self.J - 1):
            r = self.gap_raw[k - 1] + g[:, k]
            if self.delta is not None:
                r = r + X[:, self.free_idx] * self.delta[k - 1]
            c.append(c[-1] + torch.nn.functional.softplus(r) + self.min_gap)
        return torch.stack(c, 1), g

    def _cdf(self, c):
        return torch.sigmoid(c) if self.link == "logit" else Normal(0.0, 1.0).cdf(c)

    def predict_proba(self, X):
        c, _ = self.cuts(X)
        n = X.shape[0]
        F = torch.cat([torch.zeros(n, 1, dtype=X.dtype, device=X.device), self._cdf(c),
                       torch.ones(n, 1, dtype=X.dtype, device=X.device)], 1)
        return torch.clamp(F[:, 1:] - F[:, :-1], min=1e-12, max=1.0)

    def _nll_and_pen(self, X, y):
        c, g = self.cuts(X)
        n = X.shape[0]
        inf = torch.full((n, 1), float("inf"), dtype=X.dtype, device=X.device)
        z = torch.cat([-inf, c, inf], 1)
        yi = (y.long() - 1).view(-1, 1)
        zl, zu = z.gather(1, yi).squeeze(1), z.gather(1, yi + 1).squeeze(1)
        if self.link == "logit":
            Fu = torch.where(torch.isinf(zu), torch.ones_like(zu), torch.sigmoid(zu))
            Fl = torch.where(torch.isinf(zl), torch.zeros_like(zl), torch.sigmoid(zl))
            ll = torch.log(torch.clamp(Fu - Fl, min=1e-300))
        else:
            ll = log_diff_normal_cdfs(zl, zu)
        pen = (g ** 2).sum(1).mean() if math.isfinite(self.lam) and self.lam > 0 else torch.zeros((), dtype=X.dtype)
        return -ll.mean(), pen

    def data_nll(self, X, y):
        return self._nll_and_pen(X, y)[0]

    def neg_loglik(self, X, y):
        nll, pen = self._nll_and_pen(X, y)
        return nll + (self.lam * pen if math.isfinite(self.lam) else 0.0)


class ShrinkOrdinalFlow(BaseOrdinalFlowEstimator):
    def __init__(self, J: int, link: str = "logit", hidden: int = 16, depth: int = 1, lam: float = 1.0,
                 free_idx=None):
        super().__init__(J=J, link=link, hidden=hidden, depth=depth, lam=lam, free_idx=free_idx)
        self.J, self.link, self.hidden, self.depth, self.lam = J, link, hidden, depth, lam
        self.free_idx = free_idx

    def _build_model(self, p):
        return ShrinkOrdinalModel(p, self.J, link=self.link, hidden=self.hidden, depth=self.depth,
                                  lam=self.lam, free_idx=self.free_idx).to(device)

    def fit(self, X, y, epochs=300, lr=1e-2, use_lbfgs=True, verbose=False):
        X_t, y_t, _ = self._prepare_data(X, y)
        self.model = self._build_model(X_t.shape[1])
        self.model.set_scaler(X_t)
        try:  # exact ordered-model start
            dfX = pd.DataFrame(X_t.cpu().numpy(), columns=[f"x{k}" for k in range(X_t.shape[1])])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = OrderedModel(y_t.cpu().numpy().astype(int) - 1, dfX, distr=self.link).fit(
                    method="bfgs", disp=False, maxiter=500)
            pr = np.asarray(res.params)
            thr = np.asarray(res.model.transform_threshold_params(res.params))[1:-1]
            self.model.theta.data = torch.tensor(pr[:X_t.shape[1]], dtype=torch.float64, device=device)
            self.model.alpha1.data = torch.tensor(thr[0], dtype=torch.float64, device=device)
            if self.J > 2:
                gaps = np.maximum(np.diff(thr) - self.model.min_gap, 1e-3)
                self.model.gap_raw.data = softplus_inv(torch.tensor(gaps, dtype=torch.float64, device=device))
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(f"ordered init skipped: {e}")
        self.history = train_flow_model(self.model, X_t, y_t, Z=None, epochs=epochs, lr=lr,
                                        use_lbfgs=use_lbfgs, verbose=verbose)
        return self


def make_folds(n: int, K: int = 5, seed: int = 0, strata=None, groups=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(n, dtype=int)
    if groups is not None:
        g = np.asarray(groups)
        ug = rng.permutation(np.unique(g))
        gf = {u: i % K for i, u in enumerate(ug)}
        return np.array([gf[v] for v in g])
    st = np.zeros(n, dtype=int) if strata is None else np.unique(np.asarray(strata), return_inverse=True)[1]
    for s_ in np.unique(st):
        idx = rng.permutation(np.where(st == s_)[0])
        fold[idx] = (np.arange(len(idx)) + rng.integers(K)) % K
    return fold


def cv_select(make_estimator, X, y, grid, K: int = 5, seed: int = 0, strata=None, groups=None,
              fit_kwargs=None, one_se: bool = False, verbose: bool = False):
    fit_kwargs = fit_kwargs or {}
    X, y = np.asarray(X, float), np.asarray(y, float)
    fold = make_folds(len(y), K, seed, strata, groups)
    rows = []
    for v in grid:
        losses, ns = [], []
        for k in range(K):
            tr, te = fold != k, fold == k
            est = make_estimator(v).fit(X[tr], y[tr], **fit_kwargs)
            Xte, yte, _ = est._prepare_data(X[te], y[te])
            est.model.eval()
            with torch.no_grad():
                losses.append(float(est.model.data_nll(Xte, yte)))
            ns.append(int(te.sum()))
        losses = np.array(losses)
        w = np.array(ns) / sum(ns)
        m = float((w * losses).sum())
        se = float(losses.std(ddof=1) / np.sqrt(K))
        rows.append({"value": v, "cv_nll": m, "se": se, "fold_nll": losses.tolist()})
        if verbose:
            print(f"  cv value={v}: held-out NLL {m:.4f} (se {se:.4f})")
    tab = pd.DataFrame(rows)
    i_min = int(tab.cv_nll.idxmin())
    best = tab.value[i_min]
    if one_se:
        thr = tab.cv_nll[i_min] + tab.se[i_min]
        best = tab.value[tab.index[tab.cv_nll <= thr].max()]
    return {"best": best, "table": tab}


def crossfit_effects(make_estimator, X, y, treatment_idx: int, K: int = 5, seed: int = 0, strata=None,
                     groups=None, fit_kwargs=None, zero_idx=None) -> Dict[str, object]:
    fit_kwargs = fit_kwargs or {}
    X, y = np.asarray(X, float), np.asarray(y, float)
    fold = make_folds(len(y), K, seed, strata, groups)
    P1, P0 = None, None
    for k in range(K):
        tr, te = fold != k, fold == k
        est = make_estimator().fit(X[tr], y[tr], **fit_kwargs)
        p1, p0 = est.counterfactual_probs(X[te], treatment_idx, zero_idx=zero_idx)
        if P1 is None:
            P1, P0 = np.zeros((len(y), p1.shape[1])), np.zeros((len(y), p1.shape[1]))
        P1[te], P0[te] = p1, p0
    return effects_from_counterfactual_probs(P1, P0)


# ----------------------------------------------------------------------
# Single-index flow
# ----------------------------------------------------------------------

class SingleIndexFlowModel(nn.Module):
    def __init__(self, p, J, K=4, bound=4.0, min_gap=1e-6, thr_idx=None):
        super().__init__()
        self.p, self.J, self.K, self.bound, self.min_gap = p, J, K, float(bound), min_gap
        self.thr_idx = list(thr_idx) if thr_idx else []
        self.delta = nn.Parameter(torch.zeros(len(self.thr_idx), max(J - 2, 0)))
        # fixed input scaling of the index
        self.register_buffer("x_mu", torch.zeros(p))
        self.register_buffer("x_sd", torch.ones(p))
        self.beta = nn.Parameter(torch.zeros(p))
        self.alpha1 = nn.Parameter(torch.tensor(0.0))
        self.gap_raw = nn.Parameter(torch.zeros(max(J - 2, 0)))
        self.w = nn.Parameter(torch.zeros(K))
        self.h = nn.Parameter(torch.zeros(K))
        self.d0 = float(softplus_inv(torch.tensor(1.0 - 1e-3))) 
        self.d = nn.Parameter(torch.full((max(K - 1, 0),), self.d0))

    def cuts(self, X=None):
        if not self.thr_idx or X is None:
            c = [self.alpha1]
            for k in range(self.J - 2):
                c.append(c[-1] + torch.nn.functional.softplus(self.gap_raw[k]) + self.min_gap)
            return torch.stack(c)
        g = self.gap_raw.unsqueeze(0) + X[:, self.thr_idx] @ self.delta          # n x (J-2)
        c = [self.alpha1.expand(X.shape[0])]
        for k in range(self.J - 2):
            c.append(c[-1] + torch.nn.functional.softplus(g[:, k]) + self.min_gap)
        return torch.stack(c, 1)

    def T(self, t):
        if self.K <= 1:
            return t
        flat = t.reshape(-1, 1)
        n = flat.shape[0]
        out, _ = uRQS(inputs=flat, unnormalized_widths=self.w.view(1, 1, -1).expand(n, 1, self.K),
                      unnormalized_heights=self.h.view(1, 1, -1).expand(n, 1, self.K),
                      unnormalized_derivatives=self.d.view(1, 1, -1).expand(n, 1, self.K - 1),
                      inverse=False, tails="linear", tail_bound=self.bound)
        return out.reshape(t.shape)

    def cdf(self, X):
        c = self.cuts(X)
        t = (c.unsqueeze(0) if c.dim() == 1 else c) - (((X - self.x_mu) / self.x_sd) @ self.beta).unsqueeze(1)
        return torch.sigmoid(self.T(t))

    def predict_proba(self, X):
        F = self.cdf(X)
        n = F.shape[0]
        F = torch.cat([torch.zeros(n, 1, dtype=F.dtype), F, torch.ones(n, 1, dtype=F.dtype)], 1)
        return torch.clamp(F[:, 1:] - F[:, :-1], min=1e-300)

    def neg_loglik(self, X, y):
        p = self.predict_proba(X)
        return -torch.log(p.gather(1, (y.long() - 1).view(-1, 1))).mean()

    def spline_dev(self):
        return (self.w ** 2).sum() + (self.h ** 2).sum() + ((self.d - self.d0) ** 2).sum()

    def n_params(self):
        return self.p + (self.J - 1) + 3 * max(self.K - 1, 0) + len(self.thr_idx) * max(self.J - 2, 0)


class SingleIndexFlow(BaseOrdinalFlowEstimator):
    def __init__(self, J: int, K: int = 4, bound: Optional[float] = None, n_starts: int = 3, pen_c: float = 1.0,
                 gtol: float = 1e-7, max_outer: int = 30, seed: int = 0, thr_idx=None):
        super().__init__(J=J, K=K, bound=bound, n_starts=n_starts, pen_c=pen_c, gtol=gtol, max_outer=max_outer,
                         seed=seed, thr_idx=thr_idx)
        self.J, self.K, self.bound, self.n_starts, self.pen_c = J, K, bound, n_starts, pen_c
        self.thr_idx = list(thr_idx) if thr_idx else []
        self.gtol, self.max_outer, self.seed = gtol, max_outer, seed

    def _ologit_init(self, X, y):
        y0 = np.asarray(y, dtype=int) - 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = OrderedModel(y0, np.asarray(X, float), distr="logit").fit(method="bfgs", disp=False, maxiter=5000)
        p = X.shape[1]
        beta = np.asarray(res.params)[:p]
        cuts = np.asarray(res.model.transform_threshold_params(res.params))[1:-1]
        return beta, cuts

    def _objective(self, m, X_t, y_t, n):
        return m.neg_loglik(X_t, y_t) + (self.pen_c / n) * m.spline_dev()

    def _lbfgs(self, m, X_t, y_t):
        n = X_t.shape[0]
        opt = optim.LBFGS(m.parameters(), lr=1.0, max_iter=200, history_size=50, line_search_fn="strong_wolfe",
                          tolerance_grad=self.gtol, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            loss = self._objective(m, X_t, y_t, n)
            loss.backward()
            return loss

        def grad_norm():
            m.zero_grad()
            loss = self._objective(m, X_t, y_t, n)
            loss.backward()
            g = float(torch.sqrt(sum((q.grad ** 2).sum() for q in m.parameters() if q.grad is not None)))
            return float(loss.detach()), g

        prev = np.inf
        for _ in range(self.max_outer):
            opt.step(closure)
            cur, g = grad_norm()
            if not np.isfinite(cur) or g < self.gtol or prev - cur < 1e-12 * max(1.0, abs(cur)):
                break
            prev = cur
        return grad_norm()

    def fit(self, X, y, init: Optional[dict] = None, verbose: bool = False):
        X_t, y_t, _ = self._prepare_data(X, y)
        p = X_t.shape[1]
        if init is None:
            beta, cuts = self._ologit_init(X, y)
            if self.bound is None:
                t = cuts[None, :] - np.asarray(X, float) @ beta[:, None]
                self.bound = float(max(1.0, 1.05 * np.quantile(np.abs(t), 0.995)))
        Xn = np.asarray(X, float)
        mu, sd = Xn.mean(0), Xn.std(0)
        sd = np.where(sd > 0, sd, 1.0)
        gen = torch.Generator().manual_seed(self.seed)
        best = None
        for s in range(1 if init is not None else self.n_starts):
            m = SingleIndexFlowModel(p, self.J, K=self.K, bound=self.bound, thr_idx=self.thr_idx).to(device)
            with torch.no_grad():
                if init is not None:
                    m.load_state_dict(init)
                else:
                    m.x_mu.copy_(torch.as_tensor(mu)); m.x_sd.copy_(torch.as_tensor(sd))
                    cs = cuts - float(beta @ mu)
                    m.beta.copy_(torch.as_tensor(beta * sd))
                    m.alpha1.copy_(torch.tensor(cs[0]))
                    if self.J > 2:
                        m.gap_raw.copy_(softplus_inv(torch.as_tensor(np.maximum(np.diff(cs) - m.min_gap, 1e-8))))
                    if s > 0 and self.K > 1:
                        m.w.add_(0.5 * torch.randn(self.K, generator=gen))
                        m.h.add_(0.5 * torch.randn(self.K, generator=gen))
                        m.d.add_(0.5 * torch.randn(self.K - 1, generator=gen))
            obj, gnorm = self._lbfgs(m, X_t, y_t)
            if verbose:
                print(f"  start {s}: objective {obj:.6f}, |grad| {gnorm:.1e}")
            if best is None or obj < best[0]:
                best = (obj, gnorm, m)
        self.model = best[2]
        with torch.no_grad():
            nll = float(self.model.neg_loglik(X_t, y_t))
        self.history = {"best_nll": nll, "objective": best[0], "grad_norm": best[1], "bound": self.bound,
                        "bic": 2 * len(y) * nll + self.model.n_params() * np.log(len(y))}
        return self


def select_K(X, y, J, grid=(1, 2, 3, 4, 6, 8), **kw):
    rows = []
    for K in grid:
        f = SingleIndexFlow(J, K=K, **kw).fit(X, y)
        rows.append(dict(K=K, nll=f.history["best_nll"], n_params=f.model.n_params(), bic=f.history["bic"],
                         grad_norm=f.history["grad_norm"], bound=f.history["bound"]))
    tab = pd.DataFrame(rows)
    return int(tab.loc[tab.bic.idxmin(), "K"]), tab
