#!/usr/bin/env python3
"""generate_cross_database_lookback_table.py

Computes the cross-database sensitivity comparison for the 24-hour discrete
lookback floor artifact (G_i = T_susp - T_S3 in [23h, 25h]) across:
  1. MIMIC-III MetaVision Prospective-Replay Cohort (computed from parquet + tri-onset CSV)
  2. MIMIC-III Broad Historical Sepsis Cohort (from tri_onset_labels_mimiciii.csv)
  3. MIMIC-IV Incident Sepsis Cohort (from tri_onset_labels_mimiciv.csv)

Reports BOTH overall lead-gap median/IQR/range AND [23h, 25h] boundary-subset
median and IQR programmatically for every cohort.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd

DEFAULT_PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _summarize_cohort(cohort_name: str, lead_gap: pd.Series, mv_exact_floor: bool = False) -> dict:
    n_tot = len(lead_gap)
    subset_23_25 = lead_gap[(lead_gap >= 23.0) & (lead_gap <= 25.0)]
    subset_24_25 = lead_gap[(lead_gap >= 24.0) & (lead_gap < 25.0)]
    primary_sub = subset_24_25 if mv_exact_floor else subset_23_25

    return {
        "Cohort_Database": cohort_name,
        "Total_Sepsis_Stays": int(n_tot),
        "Floor_Boundary_Assigned_N": int(len(primary_sub)),
        "Floor_Boundary_Share_%": round(len(primary_sub) / n_tot * 100.0, 2) if n_tot else 0.0,
        "Median_Lead_Gap_h": round(float(lead_gap.median()), 2),
        "IQR_Lead_Gap_h": f"[{lead_gap.quantile(0.25):.2f}, {lead_gap.quantile(0.75):.2f}]",
        "Lead_Gap_Range_h": f"[{lead_gap.min():.2f}, {lead_gap.max():.2f}]",
        "Subset_23_25_N": int(len(subset_23_25)),
        "Subset_23_25_Share_%": round(len(subset_23_25) / n_tot * 100.0, 2) if n_tot else 0.0,
        "Subset_23_25_Median_h": round(float(subset_23_25.median()), 2) if len(subset_23_25) else float("nan"),
        "Subset_23_25_IQR_h": (
            f"[{subset_23_25.quantile(0.25):.2f}, {subset_23_25.quantile(0.75):.2f}]"
            if len(subset_23_25) else "N/A"
        ),
    }


def compute_cross_database_summary(
    parquet_path: Path,
    mimiciii_csv: Path,
    mimiciv_csv: Path,
) -> pd.DataFrame:
    df_iii = pd.read_csv(mimiciii_csv)
    df_iv = pd.read_csv(mimiciv_csv)
    df_pq = pd.read_parquet(parquet_path, columns=["ICUSTAY_ID", "SEPSIS_LABEL"])

    mv_sepsis_ids = set(df_pq.loc[df_pq["SEPSIS_LABEL"] == 1, "ICUSTAY_ID"].unique())
    df_mv = df_iii[df_iii["ICUSTAY_ID"].isin(mv_sepsis_ids)]

    gap_mv = -df_mv["delta_suspicion_gap_h"]
    gap_iii = -df_iii["delta_suspicion_gap_h"]
    gap_iv = -df_iv["delta_suspicion_gap_h"]

    rows = [
        _summarize_cohort("MIMIC-III MetaVision (Primary Test)", gap_mv, mv_exact_floor=True),
        _summarize_cohort("MIMIC-III Broad Historical (CareVue+MetaVision)", gap_iii, mv_exact_floor=False),
        _summarize_cohort("MIMIC-IV Incident Sepsis (Modern Validation)", gap_iv, mv_exact_floor=False),
    ]
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Compute Table S1D cross-database lookback floor summary")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--mimiciii-csv", type=Path, default=None)
    parser.add_argument("--mimiciv-csv", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    table_dir = args.project_root / "reports" / "tables"
    parquet_path = args.parquet_path or (args.project_root / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet")
    mimiciii_csv = args.mimiciii_csv or (table_dir / "tri_onset_labels_mimiciii.csv")
    mimiciv_csv = args.mimiciv_csv or (table_dir / "tri_onset_labels_mimiciv.csv")
    out_csv = args.out_csv or (table_dir / "TableS1D_Cross_Database_Lookback_Floor_Summary.csv")

    df = compute_cross_database_summary(parquet_path, mimiciii_csv, mimiciv_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved Table S1D to %s", out_csv)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
