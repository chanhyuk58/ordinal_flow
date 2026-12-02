# ========================= Tomz2020.py =========================

import os
# Prevent OpenMP runtime crashes and thread contention
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"  # Crucial for parallel bootstrapping

import numpy as np
import pandas as pd
import torch
from concurrent.futures import ProcessPoolExecutor

import sys
import time

from app_estimators import MODEL_NAMES, diff_in_proportions, fit_all, results_table, select_lambda

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# ============================================================
# Load & Prepare Data
# ============================================================
tomz = pd.read_stata("../replication_data/2012-10-01-Main-prepped.dta")
tomz["f_strike5"] = pd.factorize(tomz["strike5"], sort=True)[0] + 1

y = tomz["f_strike5"].to_numpy(dtype=int)
X = tomz[["hrts", "democ", "h1", "i1", "p1", "e1", "r1", "male", "white", "age", "ed4"]].to_numpy(dtype=float)
Z = tomz[["h1", "i1", "p1", "e1", "r1", "male", "white", "age", "ed4"]].to_numpy(dtype=float)
treat = X[:, 0].astype(int)

J = len(np.unique(y))
treatment_idx = 0
# bootstrap strata: the randomized 2x2 assignment (human rights x democracy)
arm = (tomz["hrts"].astype(int).astype(str) + "_" + tomz["democ"].astype(int).astype(str)).to_numpy()

# ============================================================
# Estimators (shared with Muzzling2025.py; see app_estimators.py)
#   treatment = hrts (human-rights violation), democ and controls in X; Z = controls (no treatment)
# ============================================================
EPOCHS = 200  # point fits AND bootstrap refits (bootstrap used 30 before 2026-11-30)
B = int(os.environ.get("TOMZ_B", 200))


def run_fit(Xa, ya, Za, lam, seed):
    return fit_all(Xa, ya, Za, J, empirical=lambda: diff_in_proportions(ya, Xa[:, 0].astype(int), J), lam=lam,
                   treatment_idx=treatment_idx, epochs=EPOCHS, seed=seed)


def run_one_bootstrap(args):
    """One bootstrap replication, stratified by the randomized assignment cell (hrts x democ)."""
    seed, lam = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    idx = np.empty(len(y), dtype=int)
    for c in np.unique(arm):
        c_idx = np.where(arm == c)[0]
        idx[arm == c] = rng.choice(c_idx, size=len(c_idx), replace=True)
    try:
        return run_fit(X[idx], y[idx], Z[idx], lam, int(seed) % (2 ** 31))
    except Exception as e:  # noqa: BLE001
        print(f"  bootstrap failed: {e}", flush=True)
        return None


if __name__ == "__main__":
    t0 = time.time()
    lam, cvtab = select_lambda(X, y, J, treatment_idx=treatment_idx)
    print(f"Shrinkage flow: CV-selected lambda = {lam}\n{cvtab.round(4).to_string(index=False)}", flush=True)
    point = run_fit(X, y, Z, lam, 0)
    print(f"Point estimates done ({time.time() - t0:.0f}s). NLL per obs: {point['_nll']}", flush=True)
    if point["_nll"]["structured flow"] > point["_nll"]["oprobit"] + 1e-4:
        print("WARNING: structured flow NLL exceeds the ordered probit NLL it starts from", flush=True)

    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    print(f"Running B={B} arm-stratified bootstraps on {workers} workers...", flush=True)
    seeds = np.random.SeedSequence(12345).generate_state(B)
    boots = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for b, r in enumerate(ex.map(run_one_bootstrap, [(int(s), lam) for s in seeds])):
            boots.append(r)
            if (b + 1) % 10 == 0:
                print(f"  {b + 1}/{B} ({time.time() - t0:.0f}s)", flush=True)

    df_out = results_table(point, boots, J).assign(cv_lambda=lam)
    df_out.to_csv("../replication_results/tomz_results.csv", index=False)
    cvtab.to_csv("../replication_results/tomz_shrink_cv.csv", index=False)
    print(df_out[df_out.metric == "cum_ge_effect"].pivot(index="index", columns="model", values="estimate")[MODEL_NAMES]
          .round(3).to_string())
    print(f"Saved ../replication_results/tomz_results.csv ({time.time() - t0:.0f}s)")
