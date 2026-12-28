# ========================= run_mc.py =========================
"""
Example
-------
python run_mc.py --setting skewed_lognormal --N 1000000 --R 100 --sample-sizes 500,1000
python run_mc.py --all-settings --N 500000 --R 50 --sample-sizes 500,1000
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

# Import the new Estimator API from the revised core script
from ordinal_flow_core import (
    device,
    StructuredOrdinalFlow,
    ModelFreeOrdinalFlow,
    ShrinkOrdinalFlow,
    cv_select,
    fit_ordered_sm_baseline,
    SingleIndexFlow,
    select_K,
)
import statsmodels.api as sm
import zlib

SHRINK_LAMS = [0.01, 0.1, 1.0, float("inf")]  # 5-fold CV grid for the shrinkage flow
MF_HIDDEN = 8  # model-free flow context network width (capacity cut, 2026-11-30)

torch.set_default_dtype(torch.float64)

def configure_runtime(torch_threads: int) -> None:
    if torch_threads > 0:
        torch.set_num_threads(torch_threads)
        torch.set_num_interop_threads(1)

    print("Runtime:")
    print(f"  torch device: {device}")
    print(f"  cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  cuda device: {torch.cuda.get_device_name(0)}")
    print(f"  torch threads: {torch.get_num_threads()}")

DEFAULT_SETTINGS = [
    "normal_linear",
    "logistic_linear",
    "skewed_lognormal",
    "polarized_mixture",
    "heteroskedastic",
    "nonlinear_moderates",
    "high_dimensional",
    # treatment-dependent thresholds (thr_delta in generate_pop.py)
    "threshold_polarize",
    "threshold_top",
    "threshold_shift_concentrate",
    "prognostic_normal",
]
ALL_MODELS = ("empirical,ordered_probit,ordered_logit,structured_flow,structured_flow_dz,"
              "model_free_flow,shrink_cv_d,ancova,threshold_flow,threshold_flow_K1")
# Paper estimators (rewrite 2026-12-27): the threshold flow replaces the structured / model-free flows.
PAPER_MODELS = "empirical,ancova,ordered_probit,ordered_logit,threshold_flow,threshold_flow_K1"


def rep_seed(setting: str, n: int, rep: int) -> int:
    """Deterministic per-replication seed, so any (setting, n, rep) task can be re-run alone."""
    return zlib.crc32(f"{setting}|{n}|{rep}".encode()) % (2 ** 31)

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def parse_sample_sizes(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def x_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if c.startswith("x") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))

def load_metadata(path: Optional[str]) -> Dict:
    if path is None or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def truth_from_metadata(meta: Dict) -> Dict[str, object]:
    if not meta or "truth" not in meta:
        raise ValueError("Metadata JSON with a 'truth' field is required.")

    truth = meta["truth"]
    J = int(meta.get("J", len(truth["category_effect"])))
    
    # Align Cumulative GE length (Drop P(Y>=1) which is always 0.0)
    cum_ge_eff = np.asarray(truth["cum_ge_effect"], dtype=float)
    if len(cum_ge_eff) == J:
        cum_ge_eff = cum_ge_eff[1:]

    return {
        "J": J,
        "p0": np.asarray(truth["p0"], dtype=float),
        "p1": np.asarray(truth["p1"], dtype=float),
        "category_effect": np.asarray(truth["category_effect"], dtype=float),
        "cum_ge_effect": cum_ge_eff,
        "wasserstein_unit": float(truth["wasserstein_unit"]),
    }

def safe_array(x, length: Optional[int] = None) -> np.ndarray:
    if x is None:
        return np.full(length, np.nan) if length is not None else np.array([np.nan])
    arr = np.asarray(x, dtype=float)
    if length is not None and arr.shape[0] != length:
        out = np.full(length, np.nan)
        m = min(length, arr.shape[0])
        out[:m] = arr[:m]
        return out
    return arr

def add_vector_records(records, setting, n, rep, model, metric, estimate, truth, start_idx=1):
    estimate = np.asarray(estimate, dtype=float)
    truth = np.asarray(truth, dtype=float)
    for j in range(len(truth)):
        records.append({
            "setting": setting,
            "n": n,
            "rep": rep,
            "model": model,
            "metric": metric,
            "index": start_idx + j,
            "estimate": float(estimate[j]),
            "truth": float(truth[j]),
        })

def add_scalar_record(records, setting, n, rep, model, metric, estimate, truth):
    records.append({
        "setting": setting, "n": n, "rep": rep, "model": model, 
        "metric": metric, "index": 1, "estimate": float(estimate), "truth": float(truth),
    })

def add_beta_records(records, setting, n, rep, model, beta):
    if beta is None: return
    for k, val in enumerate(np.asarray(beta, dtype=float)):
        records.append({
            "setting": setting, "n": n, "rep": rep, "model": model,
            "metric": "latent_beta", "index": k, "estimate": float(val), "truth": np.nan,
        })

def model_failure_row(setting: str, n: int, rep: int, model: str, err: Exception) -> Dict:
    return {
        "setting": setting, "n": n, "rep": rep, "model": model,
        "error": repr(err), "traceback": traceback.format_exc(limit=3),
    }

# ---------------------------------------------------------------------
# Estimator Wrappers for One Replication
# ---------------------------------------------------------------------

def evaluate_empirical(y: np.ndarray, d: np.ndarray, J: int) -> Dict[str, object]:
    p = {}
    for val in [0, 1]:
        mask = (d == val)
        p[val] = np.array([(y[mask] == j).mean() for j in range(1, J + 1)], dtype=float) if np.any(mask) else np.full(J, np.nan)
    
    cat_eff = p[1] - p[0]
    cge_eff = (np.cumsum(p[1][::-1])[::-1] - np.cumsum(p[0][::-1])[::-1])[1:] # Drop P(Y>=1)
    wass = np.sum(np.abs(np.cumsum(p[1])[:-1] - np.cumsum(p[0])[:-1]))
    
    return {
        "category_effect": safe_array(cat_eff, J),
        "cum_ge_effect": safe_array(cge_eff, J - 1),
        "wasserstein_unit": float(wass),
        "beta": None,
    }

def evaluate_ordered_model(*, y: np.ndarray, X: np.ndarray, link: str, treatment_idx: int, J: int) -> Dict[str, object]:
    effects, res = fit_ordered_sm_baseline(X, y, treatment_idx=treatment_idx, link=link)
    
    p = X.shape[1]
    beta = res.params.values[:p]
    thresholds = res.params.values[p:]
    
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": safe_array(beta, p),
        "thresholds": safe_array(thresholds),
    }

def evaluate_structured_flow(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int, flow_bins: int, flow_bounds: float, epochs: int, lr: float, use_lbfgs: bool, verbose: bool) -> Dict[str, object]:
    model = StructuredOrdinalFlow(J=J, q=0, flow_bins=flow_bins, bounds=flow_bounds)
    model.fit(X, y, epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose)
    
    effects = model.compute_effects(X, treatment_idx=treatment_idx)
    beta = model.model.beta.detach().cpu().numpy()
    
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": safe_array(beta, X.shape[1]),
    }

def evaluate_model_free_flow(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int, flow_bins: int, flow_bounds: float, epochs: int, lr: float, use_lbfgs: bool, verbose: bool) -> Dict[str, object]:
    # bins = J (identified content; --flow-bins applies to the structured flows only), small context network
    model = ModelFreeOrdinalFlow(J=J, flow_bins=J, bounds=flow_bounds, hidden_features=MF_HIDDEN)
    model.fit(X, y, epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose)
    
    effects = model.compute_effects(X, treatment_idx=treatment_idx)
    
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": None,
    }

def evaluate_structured_flow_dz(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int, flow_bins: int, flow_bounds: float, epochs: int, lr: float, use_lbfgs: bool, verbose: bool) -> Dict[str, object]:
    """Structured flow whose thresholds depend on the treatment (Z = d): relaxes the single index in d."""
    Z = X[:, [treatment_idx]]
    model = StructuredOrdinalFlow(J=J, q=1, flow_bins=flow_bins, bounds=flow_bounds)
    model.fit(X, y, Z=Z, epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose)
    effects = model.compute_effects(X, treatment_idx=treatment_idx, Z=Z, z_treatment_idx=0)
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": None,
    }

def evaluate_shrink_cv_d(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int, seed: int, verbose: bool) -> Dict[str, object]:
    """Ordered logit + penalized neural covariate deviation of the cutpoints, with unpenalized
    treatment-specific gaps (free_idx); lambda by 5-fold CV (folds stratified by arm x outcome)."""
    fk = dict(epochs=300)
    cv = cv_select(lambda v: ShrinkOrdinalFlow(J, lam=v, free_idx=treatment_idx), X, y, SHRINK_LAMS, K=5,
                   seed=seed, strata=X[:, treatment_idx] * 100 + y, fit_kwargs=fk)
    lam = float(cv["best"])
    torch.manual_seed(seed)
    model = ShrinkOrdinalFlow(J, lam=lam, free_idx=treatment_idx).fit(X, y, **fk)
    effects = model.compute_effects(X, treatment_idx=treatment_idx)
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": None,
        "cv_lambda": lam,
    }

def evaluate_ancova(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int) -> Dict[str, object]:
    """OLS of 1{Y=k} and 1{Y>=k} on [1, d, centered X]: coefficient on d (Lin-type regression adjustment)."""
    d = X[:, treatment_idx]
    Xc = np.delete(X, treatment_idx, axis=1)
    W = np.column_stack([np.ones(len(y)), d, Xc - Xc.mean(0)])
    coef = lambda v: float(np.linalg.lstsq(W, v.astype(float), rcond=None)[0][1])
    cat = np.array([coef(y == k) for k in range(1, J + 1)])
    cge = np.array([coef(y >= k) for k in range(2, J + 1)])
    return {"category_effect": cat, "cum_ge_effect": cge, "wasserstein_unit": float(np.sum(np.abs(cge))), "beta": None}

def evaluate_threshold_flow(*, y: np.ndarray, X: np.ndarray, treatment_idx: int, J: int, K: Optional[int] = None) -> Dict[str, object]:
    """Threshold flow (SingleIndexFlow): linear index, treatment-dependent threshold gaps (thr_idx = [d]),
    global monotone RQS link; K by BIC over {1, 2, 3} unless K is given. Same estimator as the applications."""
    if K is None:
        K, _ = select_K(X, y, J, grid=(1, 2, 3), thr_idx=[treatment_idx])
    model = SingleIndexFlow(J, K=K, thr_idx=[treatment_idx]).fit(X, y)
    effects = model.compute_effects(X, treatment_idx=treatment_idx)
    return {
        "category_effect": safe_array(effects["category_effect"], J),
        "cum_ge_effect": safe_array(effects["cum_ge_effect"], J - 1),
        "wasserstein_unit": float(effects["wasserstein_unit"]),
        "beta": None,
        "K": K,
    }

# ---------------------------------------------------------------------
# Monte Carlo loop
# ---------------------------------------------------------------------
def run_mc_for_n(
    *, df_pop: pd.DataFrame, df_idx: pd.DataFrame, truth: Dict[str, object], setting: str,
    n: int, R: int, J: int, treatment_idx: int, flow_bins: int, flow_bounds: float,
    epochs: int, lr: float, use_lbfgs: bool, rep_start: int, rep_end: int,
    models_to_run: set[str], verbose: bool,
) -> Tuple[List[Dict], List[Dict]]:

    cols = x_columns(df_pop)
    true_cat = np.asarray(truth["category_effect"], dtype=float)
    true_cum = np.asarray(truth["cum_ge_effect"], dtype=float)
    true_wass = float(truth["wasserstein_unit"])

    records, failures = [], []
    df_n = df_idx[df_idx["n"] == n].copy()

    for r in range(rep_start, rep_end):
        df_r = df_n[df_n["rep"] == r]
        if df_r.empty:
            failures.append(model_failure_row(setting, n, r, "index", Exception("Missing replication indices.")))
            continue

        idx = df_r["idx"].to_numpy(dtype=int)
        sample = df_pop.iloc[idx]

        y_np = sample["y"].to_numpy(dtype=int)
        X_np = sample[cols].to_numpy(dtype=float)
        d_np = X_np[:, treatment_idx].astype(int)

        def store(model_name: str, out: Dict[str, object]):
            add_vector_records(records, setting, n, r, model_name, "category_effect", out["category_effect"], true_cat, start_idx=1)
            # CGE starts from P(Y >= 2), hence start_idx=2
            add_vector_records(records, setting, n, r, model_name, "cumulative_ge_effect", out["cum_ge_effect"], true_cum, start_idx=2)
            add_scalar_record(records, setting, n, r, model_name, "wasserstein_unit", out["wasserstein_unit"], true_wass)
            add_beta_records(records, setting, n, r, model_name, out.get("beta"))
            if out.get("K") is not None:
                add_scalar_record(records, setting, n, r, model_name, "K", out["K"], np.nan)
            if out.get("cv_lambda") is not None:
                add_scalar_record(records, setting, n, r, model_name, "cv_lambda", out["cv_lambda"], np.nan)

        seed = rep_seed(setting, n, r)

        def reseed():
            torch.manual_seed(seed)
            np.random.seed(seed)

        if "empirical" in models_to_run:
            try: store("empirical", evaluate_empirical(y_np, d_np, J))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "empirical", err))

        if "ordered_probit" in models_to_run:
            try: store("ordered_probit", evaluate_ordered_model(y=y_np, X=X_np, link="probit", treatment_idx=treatment_idx, J=J))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "ordered_probit", err))

        if "ordered_logit" in models_to_run:
            try: store("ordered_logit", evaluate_ordered_model(y=y_np, X=X_np, link="logit", treatment_idx=treatment_idx, J=J))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "ordered_logit", err))

        if "structured_flow" in models_to_run:
            reseed()
            try: store("structured_flow", evaluate_structured_flow(
                y=y_np, X=X_np, treatment_idx=treatment_idx, J=J, flow_bins=flow_bins, flow_bounds=flow_bounds,
                epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "structured_flow", err))

        if "structured_flow_dz" in models_to_run:
            reseed()
            try: store("structured_flow_dz", evaluate_structured_flow_dz(
                y=y_np, X=X_np, treatment_idx=treatment_idx, J=J, flow_bins=flow_bins, flow_bounds=flow_bounds,
                epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "structured_flow_dz", err))

        if "model_free_flow" in models_to_run:
            reseed()
            try: store("model_free_flow", evaluate_model_free_flow(
                y=y_np, X=X_np, treatment_idx=treatment_idx, J=J, flow_bins=flow_bins, flow_bounds=flow_bounds,
                epochs=epochs, lr=lr, use_lbfgs=use_lbfgs, verbose=verbose))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "model_free_flow", err))

        if "shrink_cv_d" in models_to_run:
            reseed()
            try: store("shrink_cv_d", evaluate_shrink_cv_d(y=y_np, X=X_np, treatment_idx=treatment_idx, J=J,
                                                           seed=seed, verbose=verbose))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "shrink_cv_d", err))

        if "ancova" in models_to_run:
            try: store("ancova", evaluate_ancova(y=y_np, X=X_np, treatment_idx=treatment_idx, J=J))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "ancova", err))

        if "threshold_flow" in models_to_run:
            reseed()
            try: store("threshold_flow", evaluate_threshold_flow(y=y_np, X=X_np, treatment_idx=treatment_idx, J=J))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "threshold_flow", err))

        if "threshold_flow_K1" in models_to_run:
            reseed()
            try: store("threshold_flow_K1", evaluate_threshold_flow(y=y_np, X=X_np, treatment_idx=treatment_idx, J=J, K=1))
            except Exception as err: failures.append(model_failure_row(setting, n, r, "threshold_flow_K1", err))

        print(f"  setting={setting}, n={n}: replication {r} completed")

    return records, failures

# ---------------------------------------------------------------------
# File loading and main
# ---------------------------------------------------------------------

def paths_for_setting(args: argparse.Namespace, setting: str) -> Tuple[str, str, Optional[str]]:
    pop_csv = os.path.join(args.data_dir, f"population_{setting}_N{args.N}.csv")
    idx_csv = os.path.join(args.data_dir, f"indices_{setting}_N{args.N}.csv")
    meta_json = os.path.join(args.data_dir, f"metadata_{setting}_N{args.N}.json")
    return pop_csv, idx_csv, meta_json if os.path.exists(meta_json) else None

def run_one_setting(args: argparse.Namespace, setting: str) -> None:
    pop_csv, idx_csv, meta_json = paths_for_setting(args, setting)

    if not os.path.exists(pop_csv): raise FileNotFoundError(f"Population file not found: {pop_csv}")
    if not os.path.exists(idx_csv): raise FileNotFoundError(f"Index file not found: {idx_csv}")

    df_pop = pd.read_csv(pop_csv)
    df_idx = pd.read_csv(idx_csv)
    meta = load_metadata(meta_json)
    truth = truth_from_metadata(meta)

    J = int(args.J if args.J is not None else truth["J"])
    sample_sizes = parse_sample_sizes(args.sample_sizes)
    rep_start = int(args.rep_start)
    rep_end = int(args.rep_end if args.rep_end is not None else args.R)
    models_to_run = {m.strip() for m in args.models.split(",") if m.strip()}

    print(f"Monte Carlo setting={setting}")
    print(f"  population: {pop_csv} | N={len(df_pop)}, J={J}, sample sizes={sample_sizes}, R={args.R}")

    all_records, all_failures = [], []

    for n in sample_sizes:
        records, failures = run_mc_for_n(
            df_pop=df_pop, df_idx=df_idx, truth=truth, setting=setting, n=n, R=args.R, J=J,
            treatment_idx=args.treatment_idx, flow_bins=args.flow_bins, flow_bounds=args.flow_bounds,
            epochs=args.epochs, lr=args.lr, use_lbfgs=not args.no_lbfgs,
            rep_start=rep_start, rep_end=rep_end, models_to_run=models_to_run, verbose=args.verbose,
        )
        all_records.extend(records)
        all_failures.extend(failures)

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = args.output_suffix or f"rep{rep_start}_{rep_end}"
    
    df_res = pd.DataFrame(all_records)
    out_csv = os.path.join(args.out_dir, f"mc_results_{setting}_{suffix}_N{args.N}.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"Saved results: {out_csv}")

    if all_failures:
        df_fail = pd.DataFrame(all_failures)
        fail_csv = os.path.join(args.out_dir, f"mc_failures_{setting}_{suffix}_N{args.N}.csv")
        df_fail.to_csv(fail_csv, index=False)
        print(f"Saved failures: {fail_csv}")

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Monte Carlo simulations for ordinal response estimators.")
    parser.add_argument("--setting", default="skewed_lognormal")
    parser.add_argument("--all-settings", action="store_true")
    parser.add_argument("--N", type=int, default=1_000_000)
    parser.add_argument("--R", type=int, default=100)
    parser.add_argument("--sample-sizes", default="500,1000")
    parser.add_argument("--J", type=int, default=None)
    parser.add_argument("--treatment-idx", type=int, default=0)

    parser.add_argument("--data-dir", default="../sim_data")
    parser.add_argument("--out-dir", default="../mc_results")

    parser.add_argument("--flow-bins", type=int, default=12)
    parser.add_argument("--flow-bounds", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--no-lbfgs", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--rep-start", type=int, default=0)
    parser.add_argument("--rep-end", type=int, default=None)
    parser.add_argument("--models", default=ALL_MODELS)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--output-suffix", default="")

    args = parser.parse_args()
    configure_runtime(args.torch_threads)

    settings = DEFAULT_SETTINGS if args.all_settings else [args.setting]
    for setting in settings:
        run_one_setting(args, setting)

if __name__ == "__main__":
    main()
