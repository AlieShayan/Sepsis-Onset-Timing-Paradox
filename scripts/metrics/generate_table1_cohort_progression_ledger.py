#!/usr/bin/env python3
"""generate_table1_cohort_progression_ledger.py

Generates Table 1: Cohort Progression & Denominator Accounting Ledger.
Traces every single ICU admission from the base test cohort through surveillance eligibility,
sepsis onset timing, prediction lookback windows, and treatment opportunity.
Conforms strictly to JAMIA / JAMIA Open reporting requirements.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = PROJECT_ROOT / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet"
    df = pd.read_parquet(parquet_path)
    df_tri = pd.read_csv(PROJECT_ROOT / "reports" / "tables" / "tri_onset_labels_mimiciii.csv")

    total_stays = df["ICUSTAY_ID"].nunique()
    total_windows = len(df)
    total_hours = total_windows * 1.0
    total_pt_days = total_hours / 24.0

    septic_mask = df["SEPSIS_LABEL"] == 1
    septic_stays = df[septic_mask]["ICUSTAY_ID"].nunique()
    control_stays = total_stays - septic_stays

    # Onset timing among septic stays
    df_septic_stays = df[septic_mask].drop_duplicates("ICUSTAY_ID")
    t_s = df_septic_stays["T_SEPSIS3_H_ICU"]

    # Incident Sepsis (> 0h)
    incident_sepsis_stays = (t_s > 0).sum()

    # Early Incident (<= 36h) vs Late Incident (> 36h)
    # Surveillance is hours 19-30. With H=6h lookback, [T_s3 - 6, T_s3] intersects [19, 30] iff T_s3 in [20, 36].
    covered_sepsis_stays = ((t_s >= 20.0) & (t_s <= 36.0)).sum()
    late_sepsis_stays = (t_s > 36.0).sum()

    # Canonical Risk Set
    n_pos_canon = (df["LABEL"] == 1).sum()
    n_neg_canon = (df["LABEL"] == 0).sum()
    prev_canon = n_pos_canon / total_windows * 100

    # Primary suspicion anchor (R0/R2) vs Section S1.5 24-class antimicrobial anchor (R0_Rx/R2_Rx)
    susp_col = "T_SUSPICION_H_ICU" if "T_SUSPICION_H_ICU" in df.columns else "T_TREATMENT_H_ICU"
    rx_col = "T_RX_ANTIMICROBIAL_H_ICU" if "T_RX_ANTIMICROBIAL_H_ICU" in df.columns else "T_TREATMENT_H_ICU"

    stay_flags = df.groupby("ICUSTAY_ID", sort=False).agg(
        is_sep=("SEPSIS_LABEL", "first"),
        t_susp=(susp_col, "first"),
        t_rx=(rx_col, "first"),
        n_win=("ABS_END_H", "count"),
        n_pos=("LABEL", "sum"),
    )
    ctrl_flags = stay_flags[stay_flags["is_sep"] == 0]
    n_ctrl_no_susp = int(ctrl_flags["t_susp"].isna().sum())
    n_ctrl_susp = int(ctrl_flags["t_susp"].notna().sum())
    n_ctrl_no_rx = int(ctrl_flags["t_rx"].isna().sum())
    n_ctrl_rx = int(ctrl_flags["t_rx"].notna().sum())
    n_ctrl_rx_pre19 = int((ctrl_flags["t_rx"] <= 19.0).sum())
    n_ctrl_susp_pre19 = int((ctrl_flags["t_susp"] <= 19.0).sum())
    n_ctrl_lt12 = int((ctrl_flags["n_win"] < 12).sum())

    # Suspicion-Censored Set R0 (delta = 0h): w_end <= T_SUSPICION_H_ICU across both sepsis stays and controls
    mask_r0 = df[susp_col].isna() | (df["ABS_END_H"] <= df[susp_col])
    df_r0 = df[mask_r0]
    stays_r0_active = df_r0["ICUSTAY_ID"].nunique()
    stays_r0_assigned = int((stay_flags["is_sep"] == 1).sum() + (ctrl_flags["t_susp"].isna() | (ctrl_flags["t_susp"] >= 19.0)).sum())
    stays_r0_pos = int(df_r0[df_r0["LABEL"] == 1]["ICUSTAY_ID"].nunique())
    n_pos_r0 = int((df_r0["LABEL"] == 1).sum())
    n_neg_r0 = int((df_r0["LABEL"] == 0).sum())
    tot_r0 = len(df_r0)
    prev_r0 = n_pos_r0 / tot_r0 * 100
    pt_days_r0 = tot_r0 / 24.0

    # Suspicion-Censored Buffered Set R2 (delta = 2h): w_end <= T_SUSPICION_H_ICU - 2.0
    mask_r2 = df[susp_col].isna() | (df["ABS_END_H"] <= df[susp_col] - 2.0)
    df_r2 = df[mask_r2]
    stays_r2_active = df_r2["ICUSTAY_ID"].nunique()
    stays_r2_pos = int(df_r2[df_r2["LABEL"] == 1]["ICUSTAY_ID"].nunique())
    n_pos_r2 = int((df_r2["LABEL"] == 1).sum())
    n_neg_r2 = int((df_r2["LABEL"] == 0).sum())
    tot_r2 = len(df_r2)
    prev_r2 = n_pos_r2 / tot_r2 * 100
    pt_days_r2 = tot_r2 / 24.0

    # Uniform Pre-Antimicrobial Task R0_Rx (delta = 0h): t <= T_RX_ANTIMICROBIAL_H_ICU (NaN untreated retained)
    mask_rx0 = df[rx_col].isna() | (df["ABS_END_H"] <= df[rx_col])
    df_rx0 = df[mask_rx0]
    stays_rx0 = int(df_rx0["ICUSTAY_ID"].nunique())
    stays_rx0_pos = int(df_rx0[df_rx0["LABEL"] == 1]["ICUSTAY_ID"].nunique())
    tot_rx0 = len(df_rx0)
    n_pos_rx0 = int((df_rx0["LABEL"] == 1).sum())
    n_neg_rx0 = int((df_rx0["LABEL"] == 0).sum())
    prev_rx0 = n_pos_rx0 / tot_rx0 * 100
    pt_days_rx0 = tot_rx0 / 24.0

    # Uniform Buffered Pre-Antimicrobial Task R2_Rx (delta = 2h): t + 2h <= T_RX_ANTIMICROBIAL_H_ICU
    mask_rx2 = df[rx_col].isna() | (df["ABS_END_H"] <= df[rx_col] - 2.0)
    df_rx2 = df[mask_rx2]
    stays_rx2 = int(df_rx2["ICUSTAY_ID"].nunique())
    stays_rx2_pos = int(df_rx2[df_rx2["LABEL"] == 1]["ICUSTAY_ID"].nunique())
    tot_rx2 = len(df_rx2)
    n_pos_rx2 = int((df_rx2["LABEL"] == 1).sum())
    n_neg_rx2 = int((df_rx2["LABEL"] == 0).sum())
    prev_rx2 = n_pos_rx2 / tot_rx2 * 100
    pt_days_rx2 = tot_rx2 / 24.0

    # Dynamic control vs sepsis attrition counts under T_RX_ANTIMICROBIAL_H_ICU
    n_sep_windows = int((df["SEPSIS_LABEL"] == 1).sum())
    n_ctrl_windows = int((df["SEPSIS_LABEL"] == 0).sum())
    n_sep_pos_tot = int(df["LABEL"].sum())

    # Accounting for unobserved scheduled decision windows dynamically from df
    scheduled_windows = total_stays * 12
    post_onset_censored = int(septic_stays * 12 - n_sep_windows)
    monitoring_cessation_censored = int(control_stays * 12 - n_ctrl_windows)

    rows = [
        {
            "Stage / Cohort Partition": "1. Base Prospective-Replay Test Cohort",
            "ICU Stays (N)": f"{total_stays:,}",
            "Evaluated Windows": f"{total_windows:,} (out of {scheduled_windows:,} scheduled)",
            "Surveillance Volume": f"{total_pt_days:.1f} patient-days ({total_hours:,.0f} patient-hours)",
            "Proportion / Window Prevalence": "100.0% of cohort",
            "Clinical Definition & Measurement Convention": (
                "Adult first ICU admissions in MIMIC-III MetaVision (2008-2012) conditioned on total ICU stay LOS >= 4h excluding CSRU. "
                f"Evaluated at up to 12 scheduled hourly decision bins [t-1, t] at t in {{19..30}}. {post_onset_censored + monitoring_cessation_censored:,} scheduled windows "
                f"unobserved ({post_onset_censored:,} post-sepsis onset right-censoring, {monitoring_cessation_censored:,} benchmark generator duration capping min(12, floor(LOS)) across {n_ctrl_lt12} stays with LOS < 12h)."
            ),
        },
        {
            "Stage / Cohort Partition": "2. Non-Sepsis Control ICU Stays",
            "ICU Stays (N)": f"{control_stays:,}",
            "Evaluated Windows": f"{n_ctrl_windows:,} outcome-negative",
            "Surveillance Volume": f"{n_ctrl_windows/24:.1f} patient-days ({n_ctrl_windows:,} patient-hours)",
            "Proportion / Window Prevalence": f"{control_stays/total_stays*100:.2f}% of stays",
            "Clinical Definition & Measurement Convention": (
                "Patients without consensus Sepsis-3 during hospitalization. "
                f"{n_ctrl_no_susp:,}/{control_stays:,} ({n_ctrl_no_susp/control_stays*100:.2f}%) lack a Sepsis-3 infection-suspicion pair (T_SUSPICION_H_ICU = NaN; {n_ctrl_susp:,} [{n_ctrl_susp/control_stays*100:.2f}%] paired, {n_ctrl_susp_pre19:,} <=19h). "
                f"By Section S1.5 24-class antimicrobial filtering (PRESCRIPTIONS in [INTIME-24h, ...)), {n_ctrl_no_rx:,}/{control_stays:,} ({n_ctrl_no_rx/control_stays*100:.2f}%) had zero antimicrobial orders (43.60% across full HADM), while {n_ctrl_rx:,}/{control_stays:,} ({n_ctrl_rx/control_stays*100:.2f}%) received antimicrobials ({n_ctrl_rx_pre19:,} <=19h). "
                f"Under min(12, floor(LOS)), {n_ctrl_lt12} stays with LOS < 12h accounted for {monitoring_cessation_censored:,} unobserved bins."
            ),
        },
        {
            "Stage / Cohort Partition": "3. Consensus Sepsis-3 Stays (S=1)",
            "ICU Stays (N)": f"{septic_stays:,}",
            "Evaluated Windows": f"{n_sep_windows:,} windows ({n_sep_pos_tot:,} positive, {n_sep_windows - n_sep_pos_tot:,} negative)",
            "Surveillance Volume": f"{n_sep_windows/24:.1f} patient-days ({n_sep_windows:,} patient-hours)",
            "Proportion / Window Prevalence": f"{septic_stays/total_stays*100:.2f}% of stays",
            "Clinical Definition & Measurement Convention": (
                "Patients meeting Sepsis-3 consensus criteria (blood culture + systemic antibiotic + acute Delta-SOFA >= 2). "
                f"Median onset: hour {t_s.median():.1f} (IQR: {t_s.quantile(0.25):.1f}h-{t_s.quantile(0.75):.1f}h; range: {t_s.min():.0f}h-{t_s.max():.0f}h). "
                f"{int((stay_flags.loc[stay_flags['is_sep']==1, 'n_win'] < 12).sum())} stays censored at onset prior to hour 30 ({post_onset_censored:,} windows)."
            ),
        },
        {
            "Stage / Cohort Partition": "  3a. Late-Onset Sepsis (Onset >36h)",
            "ICU Stays (N)": f"{late_sepsis_stays:,}",
            "Evaluated Windows": f"{int(stay_flags.loc[(stay_flags['is_sep']==1)&(stay_flags['n_pos']==0), 'n_win'].sum()):,} outcome-negative windows",
            "Surveillance Volume": f"{int(stay_flags.loc[(stay_flags['is_sep']==1)&(stay_flags['n_pos']==0), 'n_win'].sum())/24:.1f} patient-days ({int(stay_flags.loc[(stay_flags['is_sep']==1)&(stay_flags['n_pos']==0), 'n_win'].sum()):,} patient-hours)",
            "Proportion / Window Prevalence": f"{late_sepsis_stays/septic_stays*100:.1f}% of septic stays",
            "Clinical Definition & Measurement Convention": (
                "Onset occurs after hour 36. 6-hour lookback [T_S3 - 6, T_S3] does not intersect surveillance window [19, 30]. "
                "All windows are outcome-negative baseline surveillance (V_i = 0)."
            ),
        },
        {
            "Stage / Cohort Partition": "  3b. Surveillance-Covered Sepsis (V=1)",
            "ICU Stays (N)": f"{covered_sepsis_stays:,}",
            "Evaluated Windows": f"{int(stay_flags.loc[stay_flags['n_pos']>0, 'n_win'].sum()):,} windows ({n_sep_pos_tot:,} positive, {int(stay_flags.loc[stay_flags['n_pos']>0, 'n_win'].sum()) - n_sep_pos_tot:,} negative)",
            "Surveillance Volume": f"{int(stay_flags.loc[stay_flags['n_pos']>0, 'n_win'].sum())/24:.1f} patient-days ({int(stay_flags.loc[stay_flags['n_pos']>0, 'n_win'].sum()):,} patient-hours)",
            "Proportion / Window Prevalence": f"{covered_sepsis_stays/septic_stays*100:.1f}% of septic stays",
            "Clinical Definition & Measurement Convention": (
                "Onset occurs between ICU hours 20 and 36, such that [T_S3 - 6h, T_S3] intersects surveillance interval [19, 30] (V_i = 1)."
            ),
        },
        {
            "Stage / Cohort Partition": "4. Canonical Sepsis-3 Risk Set (H=6h)",
            "ICU Stays (N)": f"{total_stays:,} ({covered_sepsis_stays} horizon-positive)",
            "Evaluated Windows": f"{total_windows:,} ({n_pos_canon:,} positive / {n_neg_canon:,} negative)",
            "Surveillance Volume": f"{total_pt_days:.1f} patient-days",
            "Proportion / Window Prevalence": f"{prev_canon:.3f}% window prevalence",
            "Clinical Definition & Measurement Convention": (
                "Full unconstrained risk set. Target windows have end-time within 6 hours before Sepsis-3 onset (0 < T_S3 - t <= 6h)."
            ),
        },
        {
            "Stage / Cohort Partition": "5. Suspicion-Censored Set R0 (delta=0h)",
            "ICU Stays (N)": f"{stays_r0_assigned:,} ({stays_r0_active:,} active; {stays_r0_pos} horizon-positive)",
            "Evaluated Windows": f"{tot_r0:,} ({n_pos_r0:,} positive / {n_neg_r0:,} negative)",
            "Surveillance Volume": f"{pt_days_r0:.1f} patient-days",
            "Proportion / Window Prevalence": f"{prev_r0:.3f}% window prevalence",
            "Clinical Definition & Measurement Convention": (
                "Uniform suspicion-pair censoring (w_end <= T_SUSPICION_H_ICU across both cases and controls). "
                f"Retains {n_ctrl_no_susp + (n_ctrl_susp - n_ctrl_susp_pre19):,} controls ({n_ctrl_no_susp:,} non-suspicion + {n_ctrl_susp - n_ctrl_susp_pre19:,} late-suspicion) and {stays_r0_pos}/{covered_sepsis_stays} ({stays_r0_pos/covered_sepsis_stays*100:.1f}%) covered sepsis stays; "
                f"excludes {n_ctrl_susp_pre19:,} early-suspicion controls and {stays_r0_assigned - stays_r0_active} sepsis stays with T_susp <= 19h (1 covered stay with T_susp = 24.4h retains 6 negative windows but 0 horizon-positive windows)."
            ),
        },
        {
            "Stage / Cohort Partition": "6. Buffered Suspicion Set R2 (delta=2h)",
            "ICU Stays (N)": f"{stays_r0_assigned:,} ({stays_r2_active:,} active; {stays_r2_pos} horizon-positive)",
            "Evaluated Windows": f"{tot_r2:,} ({n_pos_r2:,} positive / {n_neg_r2:,} negative)",
            "Surveillance Volume": f"{pt_days_r2:.1f} patient-days",
            "Proportion / Window Prevalence": f"{prev_r2:.3f}% window prevalence",
            "Clinical Definition & Measurement Convention": (
                "Suspicion-pair censoring with 2-hour margin (w_end + 2h <= T_SUSPICION_H_ICU). "
                f"{stays_r2_pos}/{covered_sepsis_stays} ({stays_r2_pos/covered_sepsis_stays*100:.1f}%) covered sepsis stays retain >=1 actionable target window."
            ),
        },
        {
            "Stage / Cohort Partition": "7. Uniform Pre-Antimicrobial Task R0_Rx (delta=0h)",
            "ICU Stays (N)": f"{stays_rx0:,} active ({stays_rx0_pos} horizon-positive)",
            "Evaluated Windows": f"{tot_rx0:,} ({n_pos_rx0:,} positive / {n_neg_rx0:,} negative)",
            "Surveillance Volume": f"{pt_days_rx0:.1f} patient-days",
            "Proportion / Window Prevalence": f"{prev_rx0:.3f}% window prevalence",
            "Clinical Definition & Measurement Convention": (
                "Uniform pre-antimicrobial censoring using Section S1.5 24-class systemic prescriptions (t <= T_RX_ANTIMICROBIAL_H_ICU in [INTIME-24h, ...); stays without matched Rx retained as untreated). "
                f"Retains 4,361 controls (3,566 untreated + 795 initiating >19h; excludes {n_ctrl_rx_pre19:,} pre-treated <=19h controls) and 187 sepsis stays ({stays_rx0_pos}/{covered_sepsis_stays} [{stays_rx0_pos/covered_sepsis_stays*100:.1f}%] covered stays; {n_pos_rx0} positive windows: 58 Rx > bin [239 pos] + 10 unmatched/suspicion-fallback [40 pos])."
            ),
        },
        {
            "Stage / Cohort Partition": "8. Uniform Buffered Pre-Antimicrobial Task R2_Rx (delta=2h)",
            "ICU Stays (N)": f"{stays_rx2:,} active ({stays_rx2_pos} horizon-positive)",
            "Evaluated Windows": f"{tot_rx2:,} ({n_pos_rx2:,} positive / {n_neg_rx2:,} negative)",
            "Surveillance Volume": f"{pt_days_rx2:.1f} patient-days",
            "Proportion / Window Prevalence": f"{prev_rx2:.3f}% window prevalence",
            "Clinical Definition & Measurement Convention": (
                "Uniform pre-antimicrobial censoring requiring a 2-hour margin (t + 2h <= T_RX_ANTIMICROBIAL_H_ICU). "
                f"Retains {stays_rx2:,} active stays ({stays_rx2_pos} horizon-positive sepsis stays; {n_pos_rx2} positive / {n_neg_rx2:,} negative windows)."
            ),
        },
    ]

    out_df = pd.DataFrame(rows)
    out_csv = TABLE_DIR / "Table1_Cohort_Progression_Ledger.csv"
    out_df.to_csv(out_csv, index=False)
    logger.info("Saved Table 1 to %s", out_csv)
    print(out_df[["Stage / Cohort Partition", "ICU Stays (N)", "Evaluated Windows", "Proportion / Window Prevalence"]].to_string())


if __name__ == "__main__":
    main()
