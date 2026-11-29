#!/usr/bin/env python3
"""compute_alert_budget_and_refractory.py

Evaluates operational early warning alert budgets under an explicit chronological
hourly 12-hour refractory suppression simulation (Procedure B empirical burden-matched
bootstrap + dynamic denominators computed directly from the data).

Compares the explicit hourly 12-hour lockout simulator against:
  1. The legacy per-stay max-score top-K shortcut, and
  2. Scalar-threshold-only thresholding (without deterministic tie-breaking) to expose
     quantization inflation in tree ensembles.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EVAL_MODELS = {
    "BiMamba_SSM": "BiMamba SSM (Proposed)",
    "Proposed Champion (Ensemble+T-Smooth)": "Multi-Model Stacking Ensemble",
    "Tabular GBDT (LightGBM)": "Tabular GBDT (LightGBM)",
    "Tabular GBDT (XGBoost)": "Tabular GBDT (XGBoost)",
    "Random Forest": "Random Forest",
    "Transformer_FairMasked": "Mask-Aware Clinical Transformer",
    "Clinical Transformer": "Clinical Transformer (Baseline Unmasked)",
    "Logistic Regression (L2)": "Logistic Regression (L2)",
}

BUDGET_RATES = [
    (5.0, "5.0 episodes / 100 pt-days"),
    (10.0, "10.0 episodes / 100 pt-days"),
    (20.0, "20.0 episodes / 100 pt-days"),
]


def extract_stay_data(df: pd.DataFrame, model_col: str) -> list[dict]:
    """Pre-extracts chronologically sorted per-stay arrays and dynamic cohort flags."""
    stays_list = []
    for sid, grp in df.groupby("ICUSTAY_ID", sort=False):
        grp_sorted = grp.sort_values("ABS_END_H")
        times = grp_sorted["ABS_END_H"].to_numpy(dtype=float)
        scores = grp_sorted[model_col].to_numpy(dtype=float)
        is_sep = bool(grp_sorted["SEPSIS_LABEL"].iloc[0] == 1)
        t_s3 = float(grp_sorted["T_SEPSIS3_H_ICU"].iloc[0]) if is_sep else np.nan
        t_tr = float(grp_sorted["T_TREATMENT_H_ICU"].iloc[0]) if is_sep else np.nan
        is_cov = bool(is_sep and np.any((t_s3 - times > 0.0) & (t_s3 - times <= 6.0)))
        stays_list.append({
            "sid": sid,
            "times": times,
            "scores": scores,
            "max_s": float(scores.max()),
            "is_sep": is_sep,
            "is_cov": is_cov,
            "t_s3": t_s3,
            "t_tr": t_tr,
            "h_i": float(len(times)),
        })
    return stays_list


def simulate_stay_refractory_lockout(
    times: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    allow_equal_at_tie: bool = True,
    refractory_hours: float = 12.0,
) -> tuple[int, float | None]:
    """Simulate chronological hourly alerts with explicit refractory lockout period."""
    last_alert_t: float | None = None
    first_alert_t: float | None = None
    n_episodes = 0
    for t, s in zip(times, scores):
        triggered = (s > threshold) or (allow_equal_at_tie and (s == threshold))
        if not triggered:
            continue
        if last_alert_t is None or (t - last_alert_t >= refractory_hours):
            n_episodes += 1
            if first_alert_t is None:
                first_alert_t = float(t)
            last_alert_t = float(t)
    return n_episodes, first_alert_t


def _run_explicit_lockout_cohort(
    stay_records: list[dict],
    sample_idx_array: np.ndarray,
    sample_max_s: np.ndarray,
    threshold: float,
    selected_positions: np.ndarray | None,
    refractory_hours: float = 12.0,
) -> tuple[int, int, int, int]:
    """Execute explicit hourly 12h lockout loop across every active stay/hour in sample_idx_array."""
    emitted_episodes = 0
    tp_detections = 0
    tp_pretr_0h = 0
    tp_pretr_2h = 0

    # Stays below threshold (or excluded at tie boundary) emit zero episodes in the hourly scan.
    if selected_positions is not None:
        active_positions = selected_positions
    else:
        active_positions = np.nonzero(sample_max_s >= threshold)[0]

    for sample_pos in active_positions:
        orig_idx = int(sample_idx_array[int(sample_pos)])
        rec = stay_records[orig_idx]
        n_ep, t_first = simulate_stay_refractory_lockout(
            rec["times"],
            rec["scores"],
            threshold=threshold,
            allow_equal_at_tie=True,
            refractory_hours=refractory_hours,
        )
        emitted_episodes += n_ep
        if n_ep > 0 and rec["is_sep"] and t_first is not None:
            if 0.0 < (rec["t_s3"] - t_first) <= 6.0:
                tp_detections += 1
                if t_first <= rec["t_tr"]:
                    tp_pretr_0h += 1
                if t_first + 2.0 <= rec["t_tr"]:
                    tp_pretr_2h += 1
    return emitted_episodes, tp_detections, tp_pretr_0h, tp_pretr_2h


def _compute_legacy_shortcut_point(
    stay_records: list[dict],
    top_k_indices: np.ndarray,
    cutoff_tau: float,
) -> tuple[int, int]:
    """Reference comparison matching legacy top-K stay_max_s shortcut."""
    tp_legacy = 0
    for idx in top_k_indices:
        rec = stay_records[int(idx)]
        if not rec["is_sep"]:
            continue
        w_mask = rec["scores"] >= cutoff_tau
        if np.any(w_mask):
            t_first = float(rec["times"][w_mask][0])
            if 0.0 < (rec["t_s3"] - t_first) <= 6.0:
                tp_legacy += 1
    return len(top_k_indices), tp_legacy


def evaluate_model_at_budget(
    stay_records: list[dict],
    rate_target: float,
    budget_label: str,
    model_name: str,
    refractory_hours: float = 12.0,
    B: int = 1000,
    seed: int = 42,
) -> tuple[dict, dict]:
    n_stays = len(stay_records)
    sids = np.array([r["sid"] for r in stay_records])
    stay_max_s = np.array([r["max_s"] for r in stay_records], dtype=float)
    stay_is_sep = np.array([r["is_sep"] for r in stay_records], dtype=bool)
    stay_is_cov = np.array([r["is_cov"] for r in stay_records], dtype=bool)
    stay_hi = np.array([r["h_i"] for r in stay_records], dtype=float)

    # Dynamic cohort counts and exposure (zero hardcoded 151, 408, 4070.83, or K)
    total_pt_days = float(stay_hi.sum() / 24.0)
    n_cov_total = int(stay_is_cov.sum())
    n_sep_total = int(stay_is_sep.sum())
    nominal_k = int(np.round(rate_target * total_pt_days / 100.0))

    sort_order = np.lexsort((sids, -stay_max_s))
    top_k = sort_order[:nominal_k]
    cutoff_tau = float(stay_max_s[top_k[-1]])

    # Boundary tie analysis
    tied_total = int((stay_max_s == cutoff_tau).sum())
    strictly_above = int((stay_max_s > cutoff_tau).sum())
    selected_from_tied = nominal_k - strictly_above

    # 1a. Explicit hourly 12h refractory lockout simulation (deterministic tie-aware)
    all_idx = np.arange(n_stays)
    emitted_pt, tp_pt, tp_pretr_pt, tp_pretr_2h_pt = _run_explicit_lockout_cohort(
        stay_records,
        all_idx,
        stay_max_s,
        threshold=cutoff_tau,
        selected_positions=top_k,
        refractory_hours=refractory_hours,
    )

    # 1b. Compare against legacy stay_max_s shortcut AND scalar-threshold-only (no tie break)
    legacy_ep, legacy_tp = _compute_legacy_shortcut_point(stay_records, top_k, cutoff_tau)
    nothr_ep, nothr_tp, _, _ = _run_explicit_lockout_cohort(
        stay_records,
        all_idx,
        stay_max_s,
        threshold=cutoff_tau,
        selected_positions=None,
        refractory_hours=refractory_hours,
    )

    ppv_pt = tp_pt / emitted_pt * 100.0 if emitted_pt > 0 else 0.0
    sens_cov_pt = tp_pt / n_cov_total * 100.0 if n_cov_total > 0 else 0.0
    yield_all_pt = tp_pt / n_sep_total * 100.0 if n_sep_total > 0 else 0.0
    nne_pt = 100.0 / ppv_pt if ppv_pt > 0 else np.nan

    # 2. Stay/patient-clustered bootstrap using explicit hourly lockout simulation
    np.random.seed(seed)
    ppv_boots = []
    sens_cov_boots = []
    yield_all_boots = []
    zero_cnt = 0

    for _ in range(B):
        b_idx = np.random.choice(n_stays, size=n_stays, replace=True)
        b_max_s = stay_max_s[b_idx]
        b_hi = stay_hi[b_idx]
        b_sids = sids[b_idx]
        b_is_sep = stay_is_sep[b_idx]
        b_is_cov = stay_is_cov[b_idx]

        E_b = float(b_hi.sum() / 24.0)
        K_b = int(np.round(rate_target * E_b / 100.0))

        sort_b = np.lexsort((np.arange(n_stays), b_sids, -b_max_s))
        top_b = sort_b[:K_b]
        tau_b = float(b_max_s[top_b[-1]])

        em_b, d_b, _, _ = _run_explicit_lockout_cohort(
            stay_records,
            b_idx,
            b_max_s,
            threshold=tau_b,
            selected_positions=top_b,
            refractory_hours=refractory_hours,
        )
        if d_b == 0:
            zero_cnt += 1

        n_cov_b = int(b_is_cov.sum())
        n_sep_b = int(b_is_sep.sum())
        ppv_boots.append((d_b / em_b * 100.0) if em_b > 0 else 0.0)
        sens_cov_boots.append((d_b / n_cov_b * 100.0) if n_cov_b > 0 else 0.0)
        yield_all_boots.append((d_b / n_sep_b * 100.0) if n_sep_b > 0 else 0.0)

    f_0 = zero_cnt / B
    p_lo, p_hi = np.percentile(ppv_boots, [2.5, 97.5])
    sc_lo, sc_hi = np.percentile(sens_cov_boots, [2.5, 97.5])
    ya_lo, ya_hi = np.percentile(yield_all_boots, [2.5, 97.5])

    if tp_pt == 0:
        ppv_str = "0.00 (0.00–0.00)%*"
        sc_str = "0.00 (0.00–0.00)%*"
        ya_str = "0.00 (0.00–0.00)%*"
        nne_str = "Undefined (+inf)"
    else:
        ppv_str = f"{ppv_pt:.2f} ({p_lo:.2f}–{p_hi:.2f})%"
        sc_str = f"{sens_cov_pt:.2f} ({sc_lo:.2f}–{sc_hi:.2f})%"
        ya_str = f"{yield_all_pt:.2f} ({ya_lo:.2f}–{ya_hi:.2f})%"
        nne_low = 100.0 / p_hi if p_hi > 0 else np.nan
        if p_lo > 0:
            nne_high = 100.0 / p_lo
            nne_str = f"{nne_pt:.1f} ({nne_low:.1f}–{nne_high:.1f})"
        else:
            nne_str = f"{nne_pt:.1f} ({nne_low:.1f}–+inf)"

    row = {
        "Prespecified Alert Budget": budget_label,
        "Model Architecture": model_name,
        "Operating Threshold (tau)": f"{cutoff_tau:.4f}",
        "Emitted Alert Episodes": emitted_pt,
        "Emitted Rate (/100 pt-days)": f"{emitted_pt / total_pt_days * 100.0:.2f}",
        "Episode PPV % [95% CI]": ppv_str,
        "True Positive Sepsis Detections": tp_pt,
        "Pretreatment Detections (delta=0h)": tp_pretr_pt,
        "Pretreatment Detections (delta=2h)": tp_pretr_2h_pt,
        "Detection Sensitivity in Covered % [95% CI]": sc_str,
        "Overall Sepsis Detection Yield % [95% CI]": ya_str,
        "NNE per Detected Patient [95% CI]": nne_str,
        "Zero-Detection Replicate Fraction (f_0)": f"{f_0:.3f}",
    }
    audit = {
        "Budget": budget_label,
        "Model": model_name,
        "tau": f"{cutoff_tau:.6f}",
        "Tied_Total": tied_total,
        "Strictly_Above": strictly_above,
        "Selected_From_Tied": selected_from_tied,
        "Explicit_Lockout_Ep": emitted_pt,
        "Explicit_Lockout_TP": tp_pt,
        "Legacy_MaxS_Ep": legacy_ep,
        "Legacy_MaxS_TP": legacy_tp,
        "Diff_vs_Legacy": (emitted_pt - legacy_ep) != 0 or (tp_pt - legacy_tp) != 0,
        "ThresholdOnly_NoTieBreak_Ep": nothr_ep,
        "ThresholdOnly_NoTieBreak_TP": nothr_tp,
    }
    return row, audit


def main():
    parser = argparse.ArgumentParser(description="Evaluate alert budgets under explicit 12h refractory lockout")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--refractory-hours", type=float, default=12.0)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    parquet_path = args.parquet_path or (
        args.project_root / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet"
    )
    out_csv = args.out_csv or (args.project_root / "reports" / "tables" / "Table3_Alert_Budget_Refractory_Workload.csv")

    df = pd.read_parquet(parquet_path)
    total_hours = float(len(df))
    logger.info(
        "Loaded dataset: %d stays, %d windows (%.2f patient-days), %d sepsis stays",
        df["ICUSTAY_ID"].nunique(), len(df), total_hours / 24.0,
        df[df["SEPSIS_LABEL"] == 1]["ICUSTAY_ID"].nunique(),
    )

    all_rows = []
    audit_rows = []
    for rate_target, b_label in BUDGET_RATES:
        logger.info("Evaluating budget: %s ...", b_label)
        for mcol, mname in EVAL_MODELS.items():
            stay_records = extract_stay_data(df, mcol)
            row, audit = evaluate_model_at_budget(
                stay_records=stay_records,
                rate_target=rate_target,
                budget_label=b_label,
                model_name=mname,
                refractory_hours=args.refractory_hours,
                B=args.n_boot,
                seed=args.seed,
            )
            all_rows.append(row)
            audit_rows.append(audit)

    df_table3 = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_table3.to_csv(out_csv, index=False)
    logger.info("Saved Table 3 to %s", out_csv)

    df_audit = pd.DataFrame(audit_rows)
    n_diff = int(df_audit["Diff_vs_Legacy"].sum())
    logger.info("Parity check (Explicit 12h Lockout vs. Legacy stay_max_s Shortcut): %d/%d rows differ", n_diff, len(df_audit))
    print("\n=== EXPLICIT 12H LOCKOUT VS. LEGACY & THRESHOLD-ONLY AUDIT ===")
    print(df_audit[df_audit["Diff_vs_Legacy"] | (df_audit["Tied_Total"] > 1)].to_string(index=False))


if __name__ == "__main__":
    main()
