#!/usr/bin/env python3
"""compute_pretreatment_sepsis_benchmark.py

Computes patient-clustered bootstrap confidence intervals (B=1000) comparing:
  1. Canonical Sepsis-3 (H=6h) on full surveillance risk set (R)
  2. Suspicion-Censored Set (delta=0h, R0) using T_SUSPICION_H_ICU
  3. Suspicion-Censored Buffered Set (delta=2h, R2) using T_SUSPICION_H_ICU
  4. Uniform Pre-Antimicrobial Set (delta=0h, R0_Rx) using T_RX_ANTIMICROBIAL_H_ICU
     (Section S1.5 24-class antimicrobial prescriptions without T_SUSPICION fallback)

Uses pre-sorted tie-preserving cumulative counts verified to <=1e-12 against sklearn.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.prediction_loader import MODEL_NAME_MAP, load_harmonized_benchmark_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _fast_roc_pr_multi(
    y_ord: np.ndarray,
    tie_ends: np.ndarray,
    masks_ord: np.ndarray,
    w_ord: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact tie-preserving AUROC and step-function AUPRC for multiple masks in one pass."""
    # masks_ord: shape (N, K) bool; w_ord: shape (N,) float64; y_ord: shape (N,) float64
    w_eff = masks_ord * w_ord[:, None]
    w_pos = w_eff * y_ord[:, None]
    w_neg = w_eff * (1.0 - y_ord)[:, None]

    tp_cum = np.cumsum(w_pos, axis=0)[tie_ends]
    fp_cum = np.cumsum(w_neg, axis=0)[tie_ends]

    tp_tot = tp_cum[-1]
    fp_tot = fp_cum[-1]
    n_tasks = masks_ord.shape[1]

    aurocs = np.full(n_tasks, np.nan, dtype=np.float64)
    auprcs = np.full(n_tasks, np.nan, dtype=np.float64)

    dtp = np.empty_like(tp_cum)
    dtp[0] = tp_cum[0]
    dtp[1:] = tp_cum[1:] - tp_cum[:-1]
    dfp = np.empty_like(fp_cum)
    dfp[0] = fp_cum[0]
    dfp[1:] = fp_cum[1:] - fp_cum[:-1]

    for k in range(n_tasks):
        if tp_tot[k] <= 0 or fp_tot[k] <= 0:
            continue
        tpr = np.empty(len(tie_ends) + 1, dtype=np.float64)
        fpr = np.empty(len(tie_ends) + 1, dtype=np.float64)
        tpr[0] = 0.0
        fpr[0] = 0.0
        tpr[1:] = tp_cum[:, k] / tp_tot[k]
        fpr[1:] = fp_cum[:, k] / fp_tot[k]
        aurocs[k] = float(np.trapz(tpr, fpr))

        nz = (dtp[:, k] + dfp[:, k]) > 0
        tp_k = tp_cum[nz, k]
        fp_k = fp_cum[nz, k]
        prec = tp_k / (tp_k + fp_k)
        drec = dtp[nz, k] / tp_tot[k]
        auprcs[k] = float(np.sum(drec * prec))

    return aurocs, auprcs


def run_pretreatment_sepsis_bootstrap(
    df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(seed)

    models = [
        "Proposed Champion (Ensemble+T-Smooth)",
        "BiMamba_SSM",
        "Transformer_FairMasked",
        "Random Forest",
        "Tabular GBDT (XGBoost)",
        "Tabular GBDT (LightGBM)",
        "Logistic Regression (L2)",
        "Clinical Transformer",
    ]
    models_present = [m for m in models if m in df.columns]

    stays = df["ICUSTAY_ID"].unique()
    n_stays = len(stays)
    stay_to_idx_map = {s: i for i, s in enumerate(stays)}
    row_stay_int = df["ICUSTAY_ID"].map(stay_to_idx_map).to_numpy(dtype=np.int32)

    susp_col = "T_SUSPICION_H_ICU" if "T_SUSPICION_H_ICU" in df.columns else "T_TREATMENT_H_ICU"
    has_rx_col = "T_RX_ANTIMICROBIAL_H_ICU" in df.columns
    if susp_col == "T_SUSPICION_H_ICU" and "T_TREATMENT_H_ICU" in df.columns:
        max_susp_diff = (df["T_SUSPICION_H_ICU"].fillna(-99999.0) - df["T_TREATMENT_H_ICU"].fillna(-99999.0)).abs().max()
        logger.info("Clock check: using %s for R0/R2 (max |diff| vs T_TREATMENT_H_ICU = %.2e)", susp_col, max_susp_diff)

    w_end = df["ABS_END_H"].to_numpy(dtype=np.float64)
    t_s = df["T_SEPSIS3_H_ICU"].to_numpy(dtype=np.float64)
    t_susp = df[susp_col].to_numpy(dtype=np.float64)
    is_s = df["T_SEPSIS3_H_ICU"].notna().to_numpy(dtype=bool)
    has_susp = df[susp_col].notna().to_numpy(dtype=bool)

    y_s3 = (is_s & (w_end <= t_s) & (w_end >= t_s - 6.0)).astype(np.float64)
    valid_s3 = (~is_s) | (is_s & (w_end <= t_s))
    r0_mask = (~has_susp) | (has_susp & (w_end <= t_susp))
    r2_mask = (~has_susp) | (has_susp & (w_end <= t_susp - 2.0))

    mask_cols = [valid_s3, r0_mask, r2_mask]
    if has_rx_col:
        t_rx = df["T_RX_ANTIMICROBIAL_H_ICU"].to_numpy(dtype=np.float64)
        has_rx = df["T_RX_ANTIMICROBIAL_H_ICU"].notna().to_numpy(dtype=bool)
        rx_mask = valid_s3 & ((~has_rx) | (has_rx & (w_end <= t_rx)))
        mask_cols.append(rx_mask)
        n_rx_stays = int(df.loc[rx_mask, "ICUSTAY_ID"].nunique())
        n_rx_cov_sepsis = int(df.loc[rx_mask & (y_s3 == 1), "ICUSTAY_ID"].nunique())
        n_rx_windows = int(rx_mask.sum())
        n_rx_pos = int(y_s3[rx_mask].sum())
        prev_rx_pct = (n_rx_pos / n_rx_windows * 100.0) if n_rx_windows else 0.0
        logger.info(
            "R0_Rx stratum summary: %d active stays (%d horizon-positive sepsis stays), %d windows, %d positives (%.3f%% prevalence)",
            n_rx_stays, n_rx_cov_sepsis, n_rx_windows, n_rx_pos, prev_rx_pct,
        )

    masks_all = np.column_stack(mask_cols)
    n_tasks = masks_all.shape[1]

    # Pre-sort predictions once per model and verify point estimates against sklearn
    pre_sorted = []
    ones_w = np.ones(len(df), dtype=np.float64)
    pt_estimates = {}
    y_int = y_s3.astype(int)

    for m in models_present:
        preds = df[m].to_numpy(dtype=np.float64)
        order = np.argsort(-preds, kind="mergesort")
        p_ord = preds[order]
        tie_ends = np.append(np.nonzero(np.diff(p_ord) != 0)[0], len(p_ord) - 1)
        y_ord = y_s3[order]
        m_ord = masks_all[order]
        pre_sorted.append((order, tie_ends, y_ord, m_ord))

        rocs_pt, prcs_pt = _fast_roc_pr_multi(y_ord, tie_ends, m_ord, ones_w)
        # Verify exact numerical equivalence against sklearn on held-out stream
        for t_idx in range(n_tasks):
            msk = masks_all[:, t_idx]
            sk_roc = roc_auc_score(y_int[msk], preds[msk])
            sk_prc = average_precision_score(y_int[msk], preds[msk])
            assert abs(rocs_pt[t_idx] - sk_roc) < 1e-12, (m, t_idx, rocs_pt[t_idx], sk_roc)
            assert abs(prcs_pt[t_idx] - sk_prc) < 1e-12, (m, t_idx, prcs_pt[t_idx], sk_prc)

        entry = {
            0: (rocs_pt[0], prcs_pt[0] * 100.0),
            1: (rocs_pt[1], prcs_pt[1] * 100.0),
            2: (rocs_pt[2], prcs_pt[2] * 100.0),
            "delta": rocs_pt[1] - rocs_pt[0],
        }
        if has_rx_col:
            entry[3] = (rocs_pt[3], prcs_pt[3] * 100.0)
            entry["delta_rx"] = rocs_pt[3] - rocs_pt[0]
        pt_estimates[m] = entry

    auroc_boot = np.zeros((n_boot, len(models_present), n_tasks))
    auprc_boot = np.zeros((n_boot, len(models_present), n_tasks))
    delta_auroc_boot = np.zeros((n_boot, len(models_present)))
    delta_rx_auroc_boot = np.zeros((n_boot, len(models_present))) if has_rx_col else None

    logger.info("Running %d patient-clustered bootstrap iterations on %d stays (tasks=%d)...", n_boot, n_stays, n_tasks)
    t0 = time.time()

    # Maintain exact PRNG call sequence: np.random.choice(stays, size=n_stays, replace=True)
    for b in range(n_boot):
        if (b + 1) % 250 == 0 or b == 0:
            logger.info("Bootstrap iteration %d / %d (elapsed: %.1fs)", b + 1, n_boot, time.time() - t0)

        sampled_stays = np.random.choice(stays, size=n_stays, replace=True)
        sampled_int = np.fromiter((stay_to_idx_map[s] for s in sampled_stays), dtype=np.int32, count=n_stays)
        stay_mult = np.bincount(sampled_int, minlength=n_stays).astype(np.float64)
        row_w = stay_mult[row_stay_int]

        for m_idx, (order, tie_ends, y_ord, m_ord) in enumerate(pre_sorted):
            rocs_b, prcs_b = _fast_roc_pr_multi(y_ord, tie_ends, m_ord, row_w[order])
            auroc_boot[b, m_idx, :] = rocs_b
            auprc_boot[b, m_idx, :] = prcs_b
            delta_auroc_boot[b, m_idx] = rocs_b[1] - rocs_b[0]
            if has_rx_col:
                delta_rx_auroc_boot[b, m_idx] = rocs_b[3] - rocs_b[0]

    logger.info("Completed %d bootstrap iterations in %.1fs", n_boot, time.time() - t0)

    table2_rows = []
    task_names = [
        "Canonical Sepsis-3 (Full Risk Set)",
        "Pretreatment Sepsis (Risk Set R0, delta=0h)",
        "Pretreatment Sepsis (Risk Set R2, delta=2h)",
    ]

    r0_rx_rows = []
    for m_idx, m in enumerate(models_present):
        disp_name = MODEL_NAME_MAP.get(m, m).replace("★ ", "")
        if disp_name == "Proposed Champion (Ensemble)":
            disp_name = "Multi-Model Stacking Ensemble"
        row = {"Model Architecture": disp_name}
        for t_idx, t_name in enumerate(task_names):
            rocs = auroc_boot[:, m_idx, t_idx]
            prcs = auprc_boot[:, m_idx, t_idx] * 100.0
            r_pt, p_pt = pt_estimates[m][t_idx]
            r_lo, r_hi = np.percentile(rocs, [2.5, 97.5])
            p_lo, p_hi = np.percentile(prcs, [2.5, 97.5])
            row[f"{t_name} AUROC [95% CI]"] = f"{r_pt:.4f} ({r_lo:.4f}–{r_hi:.4f})"
            row[f"{t_name} AUPRC % [95% CI]"] = f"{p_pt:.3f}% ({p_lo:.3f}%–{p_hi:.3f}%)"

        deltas = delta_auroc_boot[:, m_idx]
        d_pt = pt_estimates[m]["delta"]
        d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
        row["Paired Delta AUROC (R0 - Canonical) [95% CI]"] = f"{d_pt:+.4f} ({d_lo:+.4f} to {d_hi:+.4f})"
        table2_rows.append(row)

        if has_rx_col:
            rocs_rx = auroc_boot[:, m_idx, 3]
            prcs_rx = auprc_boot[:, m_idx, 3] * 100.0
            drx = delta_rx_auroc_boot[:, m_idx]
            r3_pt, p3_pt = pt_estimates[m][3]
            d3_pt = pt_estimates[m]["delta_rx"]
            r3_lo, r3_hi = np.nanpercentile(rocs_rx, [2.5, 97.5])
            p3_lo, p3_hi = np.nanpercentile(prcs_rx, [2.5, 97.5])
            d3_lo, d3_hi = np.nanpercentile(drx, [2.5, 97.5])
            r0_rx_rows.append({
                "Model Architecture": disp_name,
                "Active Stays (N)": n_rx_stays,
                "Horizon-Pos Sepsis Stays": n_rx_cov_sepsis,
                "Evaluated Windows": n_rx_windows,
                "Positive Windows": n_rx_pos,
                "Prevalence %": f"{prev_rx_pct:.3f}%",
                "R0_Rx AUROC [95% CI]": f"{r3_pt:.4f} ({r3_lo:.4f}–{r3_hi:.4f})",
                "R0_Rx AUPRC % [95% CI]": f"{p3_pt:.3f}% ({p3_lo:.3f}%–{p3_hi:.3f}%)",
                "Paired Delta AUROC (R0_Rx - Canonical) [95% CI]": f"{d3_pt:+.4f} ({d3_lo:+.4f} to {d3_hi:+.4f})",
            })

    return pd.DataFrame(table2_rows), pd.DataFrame(r0_rx_rows)


def main():
    parser = argparse.ArgumentParser(description="Compute Table 2 and R0_Rx pre-antimicrobial benchmark CIs")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or (args.project_root / "reports" / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = args.parquet_path or (args.project_root / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet")
    df = load_harmonized_benchmark_dataset(parquet_path)

    df_t2, df_r0_rx = run_pretreatment_sepsis_bootstrap(df, n_boot=args.n_boot, seed=args.seed)
    t2_path = out_dir / "Table2_Pretreatment_Sepsis_Benchmark_CI.csv"
    df_t2.to_csv(t2_path, index=False)
    logger.info("Saved Table 2 to %s", t2_path)
    print("\n=== TABLE 2 (R, R0, R2) ===")
    print(df_t2.to_string(index=False))

    if not df_r0_rx.empty:
        rx_path = out_dir / "Table2B_PreAntimicrobial_R0_Rx_Benchmark_CI.csv"
        df_r0_rx.to_csv(rx_path, index=False)
        logger.info("Saved R0_Rx benchmark results to %s", rx_path)
        print("\n=== UNIFORM PRE-ANTIMICROBIAL STRATUM R0_Rx ===")
        print(df_r0_rx.to_string(index=False))


if __name__ == "__main__":
    main()
