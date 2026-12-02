import os
# Prevent OpenMP runtime crashes and thread contention
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"  # Crucial for parallel bootstrapping

import numpy as np
import pandas as pd
import torch
from concurrent.futures import ProcessPoolExecutor

from ordinal_flow_core import (
    device,
    StructuredOrdinalFlow,
    ModelFreeOrdinalFlow,
    fit_ordered_sm_baseline,
)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# ============================================================
# Load & Prepare Data
# ============================================================
df = pd.read_csv("../replication_data/Mattingly2023a.csv", low_memory=False)

# Follow the authors' primary specification (6. primary_analysis.R):
#   lm_robust(political_model ~ treatment + country + gender + age + education
#             + national_pride + leftright, data = clean)
# i.e. the full `clean` data with the 4-arm treatment factor (Control = reference),
# per-outcome listwise deletion (N = 5,952), and the contrast China vs Control.
COVS = ["age", "education", "national_pride", "leftright"]
df = df.dropna(subset=["political_model", "treatment", "country", "gender"] + COVS).copy()
df["country"] = df["country"].astype(int)
df["gender"] = df["gender"].astype(int)

y = df["political_model"].astype(int).to_numpy()          # 1..6, higher = prefer China's model
ARMS = ["China", "USA", "Competition"]                      # reference arm: Control
T_pd = pd.DataFrame({f"treatment_{a}": (df["treatment"] == a).astype(float) for a in ARMS}, index=df.index)
C_pd = pd.get_dummies(df["country"], prefix="country", dtype=float).drop(columns="country_3")
G_pd = (df["gender"] == 1).astype(float).rename("gender_1")

X_pd = pd.concat([df[COVS].astype(float), T_pd, C_pd, G_pd], axis=1)
Z_pd = pd.concat([df[COVS].astype(float), C_pd, G_pd], axis=1)   # threshold covariates: no treatment

X = X_pd.to_numpy(dtype=float)
Z = Z_pd.to_numpy(dtype=float)
J = len(np.unique(y))

primary_treatment_col = "treatment_China"
treatment_idx = X_pd.columns.get_loc(primary_treatment_col)
# Other arms are set to 0 in both counterfactuals -> China vs Control for every respondent
zero_idx = [X_pd.columns.get_loc(f"treatment_{a}") for a in ARMS if a != "China"]
arm = df["treatment"].astype(str).to_numpy()               # bootstrap strata
in_contrast = np.isin(arm, ["China", "Control"])           # for the empirical benchmark

print(f"Data Loaded: N={X.shape[0]}, J={J}")
print(f"Evaluating treatment effect for: '{primary_treatment_col}' vs Control (Index: {treatment_idx}; zeroed: {zero_idx})")

# ============================================================
# Helper: Empirical Estimator
# ============================================================
def get_empirical_effects(y_arr, d_arr, num_classes):
    """d_arr: 1 = China arm, 0 = Control arm (callers pass only units in those two arms)."""
    p = {}
    for val in [0, 1]:
        mask = (d_arr == val)
        p[val] = np.array([(y_arr[mask] == j).mean() for j in range(1, num_classes + 1)], dtype=float)

    cat_eff = p[1] - p[0]
    cge_eff = (np.cumsum(p[1][::-1])[::-1] - np.cumsum(p[0][::-1])[::-1])[1:]  # Drop P(Y >= 1)
    wass = np.sum(np.abs(np.cumsum(p[1])[:-1] - np.cumsum(p[0])[:-1]))

    return {
        "wasserstein_unit": wass,
        "category_effect": cat_eff,
        "cum_ge_effect": cge_eff,
    }

# ============================================================
# Single Parallel Bootstrap Task
# ============================================================
def run_one_bootstrap(rep_id, seed):
    """Runs a single arm-stratified bootstrap replication across all models."""
    rng = np.random.default_rng(seed)
    n = len(y)
    torch.set_num_threads(1)

    
    # stratified by treatment arm (design-based resampling)
    idx = np.empty(n, dtype=int)
    for a in np.unique(arm):
        a_indices = np.where(arm == a)[0]
        idx[arm == a] = rng.choice(a_indices, size=len(a_indices), replace=True)
        
    Xb, yb, Zb = X[idx], y[idx], Z[idx]
    cb = in_contrast[idx]
    
    emp_b = get_empirical_effects(yb[cb], Xb[cb, treatment_idx].astype(int), J)
    op_b, _ = fit_ordered_sm_baseline(Xb, yb, treatment_idx=treatment_idx, link="probit", zero_idx=zero_idx)
    ol_b, _ = fit_ordered_sm_baseline(Xb, yb, treatment_idx=treatment_idx, link="logit", zero_idx=zero_idx)
    
    sf_model = StructuredOrdinalFlow(J=J, q=Zb.shape[1], flow_bins=16, bounds=10.0)
    sf_model.fit(Xb, yb, Z=Zb, epochs=30, lr=5e-3, use_lbfgs=True, verbose=False)
    sf_b = sf_model.compute_effects(Xb, treatment_idx=treatment_idx, Z=Zb, zero_idx=zero_idx)
    
    mf_model = ModelFreeOrdinalFlow(J=J, flow_bins=J, bounds=10.0)
    mf_model.fit(Xb, yb, epochs=30, lr=1e-2, use_lbfgs=True, verbose=False)
    mf_b = mf_model.compute_effects(Xb, treatment_idx=treatment_idx, zero_idx=zero_idx)
    
    return emp_b, op_b, ol_b, sf_b, mf_b

# ============================================================
# Main Execution Block
# ============================================================
if __name__ == "__main__":
    # 1. Compute Main Estimates
    print("\nComputing main point estimates...")
    empirical_est = get_empirical_effects(y[in_contrast], X[in_contrast, treatment_idx].astype(int), J)
    oprobit_est, _ = fit_ordered_sm_baseline(X, y, treatment_idx=treatment_idx, link="probit", zero_idx=zero_idx)
    ologit_est, _ = fit_ordered_sm_baseline(X, y, treatment_idx=treatment_idx, link="logit", zero_idx=zero_idx)
    
    sf_model = StructuredOrdinalFlow(J=J, q=Z.shape[1], flow_bins=16, bounds=10.0)
    sf_model.fit(X, y, Z=Z, epochs=200, lr=5e-3, use_lbfgs=True, verbose=False)
    structured_est = sf_model.compute_effects(X, treatment_idx=treatment_idx, Z=Z, zero_idx=zero_idx)
    
    mf_model = ModelFreeOrdinalFlow(J=J, flow_bins=J, bounds=10.0)
    mf_model.fit(X, y, epochs=200, lr=1e-2, use_lbfgs=True, verbose=False)
    model_free_est = mf_model.compute_effects(X, treatment_idx=treatment_idx, zero_idx=zero_idx)

    # 2. Parallel Bootstrap Loop
    B = 100  # Number of Bootstrap replications
    print(f"\nRunning B={B} arm-stratified bootstraps in parallel...")

    max_workers = int(os.environ.get("LSB_DJOB_NUMPROC", 
                     os.environ.get("SLURM_CPUS_PER_TASK", 
                     os.cpu_count() or 4)))
    
    max_workers = min(max_workers, 32)
    
    print(f"Allocating work across {max_workers} CPU cores.")
    
    seeds = np.random.SeedSequence(12345).generate_state(B)
    
    boot_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(run_one_bootstrap, b, seed) for b, seed in enumerate(seeds)]
        for b, fut in enumerate(futures):
            boot_results.append(fut.result())
            if (b + 1) % 10 == 0:
                print(f"  Completed {b + 1}/{B} replications")

    # 3. Process Bootstrap standard errors
    model_names = ["empirical", "oprobit", "ologit", "structured flow", "model_free flow"]
    estimates = [empirical_est, oprobit_est, ologit_est, structured_est, model_free_est]
    
    boot_draws = {name: {"category_effect": [], "cum_ge_effect": [], "wasserstein_unit": []} for name in model_names}
    for rep in boot_results:
        for m_idx, name in enumerate(model_names):
            boot_draws[name]["category_effect"].append(rep[m_idx]["category_effect"])
            boot_draws[name]["cum_ge_effect"].append(rep[m_idx]["cum_ge_effect"])
            boot_draws[name]["wasserstein_unit"].append(rep[m_idx]["wasserstein_unit"])

    ses = {}
    for name in model_names:
        ses[name] = {
            "category_effect": np.std(boot_draws[name]["category_effect"], axis=0, ddof=1),
            "cum_ge_effect": np.std(boot_draws[name]["cum_ge_effect"], axis=0, ddof=1),
            "wasserstein_unit": np.std(boot_draws[name]["wasserstein_unit"], axis=0, ddof=1),
        }

    # 4. Save results to a clean CSV for R
    rows = []
    for m_idx, name in enumerate(model_names):
        est_obj = estimates[m_idx]
        se_obj = ses[name]
        
        # Wasserstein Scalar
        rows.append({
            "model": name, "metric": "wasserstein_unit", "index": 1,
            "estimate": est_obj["wasserstein_unit"], "se": se_obj["wasserstein_unit"]
        })
        
        # Category Effects Vector
        for j in range(J):
            rows.append({
                "model": name, "metric": "category_effect", "index": j + 1,
                "estimate": est_obj["category_effect"][j], "se": se_obj["category_effect"][j]
            })
            
        # Cumulative GE Effects Vector (index starts at 2)
        for j in range(J - 1):
            rows.append({
                "model": name, "metric": "cum_ge_effect", "index": j + 2,
                "estimate": est_obj["cum_ge_effect"][j], "se": se_obj["cum_ge_effect"][j]
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv("../replication_results/mattingly_results.csv", index=False)
    print("\nSaved standard errors and estimates to: mattingly_results.csv")
