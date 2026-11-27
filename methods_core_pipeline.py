# -*- coding: utf-8 -*-
"""
Methodological Reference Implementation (Code-Only, Data-Free)
==============================================================
Implements the core modeling and leakage-free validation workflow described in:
  "Spatiotemporal evolution, residual hotspots, and environmental-modeling limits of
   soil-transmitted helminth infections in Jiangxi Province, China (1989–2025):
   implications for One Health surveillance"

Contents:
1. Arcsine square-root prevalence transformation & domain-clipped back-transformation.
2. Z-score standardization fitted strictly on training folds (leakage-free).
3. Gaussian Geographically and Temporally Weighted Regression (GTWR) with joint
   spatial–temporal bandwidth selection by corrected AIC (AICc).
4. Township (PAC)-grouped K-fold validation with unsupported-stratum grid sensitivity
   and wave-isolated leave-one-year-out (LOYO) validation.
5. Time-only parsimonious benchmark models for out-of-sample comparison.

IMPORTANT: This file contains NO real survey data, NO participant records, and NO
empirical administrative identifiers. Use `--demo` to run on synthetic random data.
"""

import argparse
import math
import numpy as np


def arcsine_sqrt_transform(prop):
    """Transform prevalence proportion p in [0, 1] to arcsine(sqrt(p))."""
    clipped = np.clip(prop, 0.0, 1.0)
    return np.arcsin(np.sqrt(clipped))


def inverse_arcsine_sqrt_pct(y_pred):
    """Clip raw linear predictions to [0, pi/2] and back-transform to percentage points."""
    clipped = np.clip(y_pred, 0.0, math.pi / 2.0)
    return (np.sin(clipped) ** 2) * 100.0


def predictive_r2(y_true, y_pred):
    """Compute predictive R^2 on transformed scale; returns NaN if target variance is zero."""
    tss = np.sum((y_true - np.mean(y_true)) ** 2)
    if tss <= 1e-12:
        return float("nan")
    rss = np.sum((y_true - y_pred) ** 2)
    return 1.0 - rss / tss


def rmse_pp(pct_true, pct_pred):
    """Compute root mean square error in percentage points."""
    return float(np.sqrt(np.mean((pct_true - pct_pred) ** 2)))


def fit_ols_ridge(X_train, y_train, ridge=1e-8):
    """Closed-form OLS with tiny ridge stabilizer for ill-conditioned local subsets."""
    XtX = X_train.T @ X_train + ridge * np.eye(X_train.shape[1])
    Xty = X_train.T @ y_train
    return np.linalg.solve(XtX, Xty)


def predict_ols(X_test, beta):
    return X_test @ beta


def gtwr_weights(coords_tr, time_tr, coord_q, time_q, bw_s, bw_t, lam=1.0):
    """Gaussian spatiotemporal kernel weights for a target observation."""
    d_s2 = np.sum((coords_tr - coord_q) ** 2, axis=1) / (bw_s ** 2 + 1e-12)
    d_t2 = ((time_tr - time_q) ** 2) / (bw_t ** 2 + 1e-12)
    return np.exp(-0.5 * (d_s2 + lam * d_t2))


def gtwr_aicc(X_tr, y_tr, coords_tr, time_tr, bw_s, bw_t, ridge=1e-6):
    """Compute in-sample AICc for Gaussian GTWR over training observations."""
    n, p = X_tr.shape
    y_hat = np.zeros(n)
    tr_S = 0.0
    for i in range(n):
        w = gtwr_weights(coords_tr, time_tr, coords_tr[i], time_tr[i], bw_s, bw_t)
        W_sqrt = np.sqrt(w)[:, None]
        Xw = X_tr * W_sqrt
        yw = y_tr * np.sqrt(w)
        XtWX = Xw.T @ Xw + ridge * np.eye(p)
        inv_XtWX = np.linalg.inv(XtWX)
        hat_row = X_tr[i] @ inv_XtWX @ (X_tr.T * w)
        y_hat[i] = float(hat_row @ y_tr)
        tr_S += float(hat_row[i])
    rss = float(np.sum((y_tr - y_hat) ** 2))
    sigma2 = max(rss / n, 1e-12)
    denom = n - tr_S - 2.0
    if denom <= 1.0:
        return float("inf")
    return n * math.log(sigma2) + n * math.log(2.0 * math.pi) + n * (n + tr_S) / denom


def select_gtwr_bandwidth(X_tr, y_tr, coords_tr, time_tr, spatial_grid, temporal_grid):
    """Grid search for joint spatial and temporal bandwidth minimizing training AICc."""
    best_aicc = float("inf")
    best_bw = (spatial_grid[0], temporal_grid[0])
    for bs in spatial_grid:
        for bt in temporal_grid:
            score = gtwr_aicc(X_tr, y_tr, coords_tr, time_tr, bs, bt)
            if score < best_aicc:
                best_aicc = score
                best_bw = (bs, bt)
    return best_bw[0], best_bw[1], best_aicc


def predict_gtwr(X_tr, y_tr, coords_tr, time_tr, X_te, coords_te, time_te, bw_s, bw_t, ridge=1e-6):
    """Predict out-of-sample responses using training-only GTWR bandwidths."""
    m, p = X_te.shape
    preds = np.zeros(m)
    for j in range(m):
        w = gtwr_weights(coords_tr, time_tr, coords_te[j], time_te[j], bw_s, bw_t)
        W_sqrt = np.sqrt(w)[:, None]
        Xw = X_tr * W_sqrt
        yw = y_tr * np.sqrt(w)
        beta_j = np.linalg.solve(Xw.T @ Xw + ridge * np.eye(p), Xw.T @ yw)
        preds[j] = float(X_te[j] @ beta_j)
    return preds


def generate_synthetic_dataset(n_units=120, seed=42):
    """Generate synthetic, privacy-free multi-wave dataset solely for pipeline demonstration."""
    rng = np.random.default_rng(seed)
    waves = np.array([1989, 2002, 2014, 2025])
    wave_ids = rng.choice(waves, size=n_units, replace=True)
    pac_ids = rng.integers(1, 80, size=n_units)
    coords = rng.uniform(0.0, 400.0, size=(n_units, 2))
    decades = (wave_ids - 1989.0) / 10.0

    X_env = rng.normal(size=(n_units, 4))
    # True signal dominated by secular temporal decline + weak environmental gradient
    true_latent = 0.85 - 0.22 * decades - 0.04 * X_env[:, 0] + rng.normal(0.0, 0.08, size=n_units)
    pct_obs = inverse_arcsine_sqrt_pct(true_latent)
    return {
        "pac": pac_ids,
        "wave": wave_ids,
        "decades": decades,
        "coords": coords,
        "X_env": X_env,
        "pct": pct_obs,
        "y_trans": arcsine_sqrt_transform(pct_obs / 100.0),
    }


def run_demo():
    """Execute synthetic grouped CV and wave-isolated LOYO comparison."""
    data = generate_synthetic_dataset(n_units=140, seed=2026)
    pacs = np.unique(data["pac"])
    rng = np.random.default_rng(7)
    rng.shuffle(pacs)
    fold_map = {p: i % 5 for i, p in enumerate(pacs)}
    folds = np.array([fold_map[p] for p in data["pac"]])

    waves = sorted(np.unique(data["wave"]))
    bw_s_grid = [120.0, 250.0, 600.0]
    bw_t_grid = [0.8, 1.5, 3.0]

    # 1. PAC-grouped 5-fold validation (Time-only vs OLS vs GTWR)
    preds_time, preds_ols, preds_gtwr = np.zeros_like(data["y_trans"]), np.zeros_like(data["y_trans"]), np.zeros_like(data["y_trans"])
    for f in range(5):
        tr = folds != f
        te = folds == f

        # Training-only scaling
        mu = data["X_env"][tr].mean(axis=0)
        sd = np.where(data["X_env"][tr].std(axis=0) > 1e-8, data["X_env"][tr].std(axis=0), 1.0)
        X_env_tr = (data["X_env"][tr] - mu) / sd
        X_env_te = (data["X_env"][te] - mu) / sd

        # Categorical wave dummies (excluding 1989 baseline)
        W_tr = np.column_stack([(data["wave"][tr] == w).astype(float) for w in waves[1:]])
        W_te = np.column_stack([(data["wave"][te] == w).astype(float) for w in waves[1:]])

        X_time_tr = np.column_stack([np.ones(tr.sum()), W_tr])
        X_time_te = np.column_stack([np.ones(te.sum()), W_te])
        preds_time[te] = predict_ols(X_time_te, fit_ols_ridge(X_time_tr, data["y_trans"][tr]))

        X_full_tr = np.column_stack([np.ones(tr.sum()), W_tr, X_env_tr])
        X_full_te = np.column_stack([np.ones(te.sum()), W_te, X_env_te])
        preds_ols[te] = predict_ols(X_full_te, fit_ols_ridge(X_full_tr, data["y_trans"][tr]))

        bs, bt, _ = select_gtwr_bandwidth(
            X_full_tr, data["y_trans"][tr], data["coords"][tr], data["decades"][tr], bw_s_grid, bw_t_grid
        )
        preds_gtwr[te] = predict_gtwr(
            X_full_tr, data["y_trans"][tr], data["coords"][tr], data["decades"][tr],
            X_full_te, data["coords"][te], data["decades"][te], bs, bt
        )

    print("=== Synthetic Demo: PAC-Grouped 5-Fold Validation ===")
    for label, yhat in [("Time-only", preds_time), ("OLS", preds_ols), ("GTWR", preds_gtwr)]:
        err = rmse_pp(data["pct"], inverse_arcsine_sqrt_pct(yhat))
        r2 = predictive_r2(data["y_trans"], yhat)
        print(f"  {label:10s} | RMSE = {err:6.3f} pp | Predictive R^2 = {r2:6.3f}")

    # 2. Wave-isolated LOYO validation (continuous decade time term)
    loyo_ols, loyo_gtwr = np.zeros_like(data["y_trans"]), np.zeros_like(data["y_trans"])
    for w in waves:
        tr = data["wave"] != w
        te = data["wave"] == w
        mu = data["X_env"][tr].mean(axis=0)
        sd = np.where(data["X_env"][tr].std(axis=0) > 1e-8, data["X_env"][tr].std(axis=0), 1.0)
        X_tr = np.column_stack([np.ones(tr.sum()), data["decades"][tr], (data["X_env"][tr] - mu) / sd])
        X_te = np.column_stack([np.ones(te.sum()), data["decades"][te], (data["X_env"][te] - mu) / sd])
        loyo_ols[te] = predict_ols(X_te, fit_ols_ridge(X_tr, data["y_trans"][tr]))
        bs, bt, _ = select_gtwr_bandwidth(
            X_tr, data["y_trans"][tr], data["coords"][tr], data["decades"][tr], bw_s_grid, bw_t_grid
        )
        loyo_gtwr[te] = predict_gtwr(
            X_tr, data["y_trans"][tr], data["coords"][tr], data["decades"][tr],
            X_te, data["coords"][te], data["decades"][te], bs, bt
        )

    print("\n=== Synthetic Demo: Wave-Isolated LOYO Validation ===")
    for label, yhat in [("OLS", loyo_ols), ("GTWR", loyo_gtwr)]:
        err = rmse_pp(data["pct"], inverse_arcsine_sqrt_pct(yhat))
        r2 = predictive_r2(data["y_trans"], yhat)
        print(f"  {label:10s} | Pooled RMSE = {err:6.3f} pp | Pooled R^2 = {r2:6.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Method-only STH spatial validation pipeline.")
    parser.add_argument("--demo", action="store_true", help="Run pipeline on synthetic random data.")
    args = parser.parse_args()
    if args.demo:
        run_demo()
    else:
        parser.print_help()
