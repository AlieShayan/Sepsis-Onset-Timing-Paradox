#!/usr/bin/env python3
"""compute_interval_censored_bounds.py

Constructs Table 4 / Table S4: Two-Axis Clinical Subgroup & Timestamp Uncertainty Matrix.
Programmatically computes interval-censored opportunity bounds across:
  1. MetaVision Prospective-Replay (Suspicion Anchor T_susp, N=408)
  2. MetaVision Sensitivity: Earliest Rx (T_Rx,start, N=408)
  3. MIMIC-III Broad Incident Sepsis (Prescription Proxy T_Rx,start, N=3,581)
  4. MIMIC-IV Incident Sepsis (eMAR Confirmed vs. Fallback Provenance, N=1,596)

Implements:
  A_i = { t in T_i : 0 < T_S3,i - t <= 6h }
  V_i = 1{ |A_i| > 0 }
  For point timestamps (b_i == a_i): O^def = O^poss = 1{ exists t in A_i : t <= a_i }
  For midnight calendar-day intervals [a_i, b_i) with b_i = a_i + 24h:
    O^def  = 1{ exists t in A_i : t <= a_i }
    O^poss = 1{ exists t in A_i : t <  b_i }
    O^indet = O^poss - O^def
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[2]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ONSET_CATEGORIES = [
    "Early Incident (<=24h)",
    "Intermediate Incident (24-48h)",
    "Late Incident (>48h)",
]


def _is_midnight_timestamp(ts_series: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(ts_series, errors="coerce")
    return ((dt.dt.hour == 0) & (dt.dt.minute == 0) & (dt.dt.second == 0)).fillna(True).to_numpy(dtype=bool)


def _summarize_interval_bounds(
    stay_df: pd.DataFrame,
    cohort_label: str,
    dec_windows_by_stay: dict[int, np.ndarray] | None = None,
    default_grid: np.ndarray | None = None,
    pct_decimals: int = 1,
) -> list[dict]:
    """Evaluate interval-censored opportunity bounds across Early / Intermediate / Late onset groups."""
    if default_grid is None:
        default_grid = np.arange(19.0, 31.0, 1.0)

    records = []
    for _, row in stay_df.iterrows():
        sid = row["ICUSTAY_ID"]
        t_s3 = float(row["t_s3_h"])
        a_i = float(row["a_i"])
        b_i = float(row["b_i"])
        t_dec = dec_windows_by_stay[sid] if dec_windows_by_stay is not None else default_grid
        A_i = t_dec[(t_s3 - t_dec > 0.0) & (t_s3 - t_dec <= 6.0)]
        v_i = int(len(A_i) > 0)
        if not v_i:
            d_el, ind, d_in = 0, 0, 1
        else:
            d_el = int(np.any(A_i <= a_i))
            poss = int(np.any(A_i < b_i)) if b_i > a_i else d_el
            ind = int(poss and not d_el)
            d_in = int(not poss)
        records.append({
            "ICUSTAY_ID": sid,
            "t_s3_h": t_s3,
            "V_i": v_i,
            "def_eligible": d_el,
            "point_eligible": d_el,
            "indeterminate": ind,
            "possibly_eligible": d_el + ind,
            "def_ineligible": d_in,
        })

    df_res = pd.DataFrame(records)
    df_res["onset_group"] = pd.cut(
        df_res["t_s3_h"],
        bins=[0.0, 24.0, 48.0, np.inf],
        labels=ONSET_CATEGORIES,
    )

    n_tot = len(df_res)
    fmt = f"{{:.{pct_decimals}f}}"

    def _build_row(sub: pd.DataFrame, cat_name: str, is_overall: bool = False) -> dict:
        n_sub = len(sub)
        v1 = int(sub["V_i"].sum())
        d_el = int(sub["def_eligible"].sum())
        pt_el = int(sub["point_eligible"].sum())
        ind = int(sub["indeterminate"].sum())
        poss = int(sub["possibly_eligible"].sum())
        d_in = int(sub["def_ineligible"].sum())

        w_low = (d_el / n_sub * 100.0) if n_sub else 0.0
        w_high = (poss / n_sub * 100.0) if n_sub else 0.0
        cov_low = (d_el / v1 * 100.0) if v1 > 0 else 0.0
        cov_high = (poss / v1 * 100.0) if v1 > 0 else 0.0
        tot_low = (d_el / n_tot * 100.0) if n_tot else 0.0
        tot_high = (poss / n_tot * 100.0) if n_tot else 0.0

        tot_fmt = "{:.2f}" if (n_tot > 1000) else "{:.1f}"
        sub_fmt = fmt
        return {
            "Cohort & Timestamp Source": cohort_label,
            "Sepsis Onset Category": cat_name,
            "Subgroup Denominator (N)": n_sub,
            "Surveillance Covered Stays (V=1)": f"{v1} ({v1 / n_sub * 100.0:.1f}%)" if n_sub else "0 (0.0%)",
            "Definitely Eligible Count": d_el,
            "Point-Assigned Count": pt_el,
            "Indeterminate Count": ind,
            "Possibly Eligible Count": poss,
            "Definitely Ineligible Count": d_in,
            "Within-Subgroup Opportunity Bounds": f"[{sub_fmt.format(w_low)}%, {sub_fmt.format(w_high)}%]",
            "Within-Covered Opportunity Bounds": f"[{sub_fmt.format(cov_low)}%, {sub_fmt.format(cov_high)}%]" if v1 > 0 else "N/A (No covered stays)",
            "Contribution to Overall Cohort Bound": (
                f"[{d_el}, {poss}] / {n_tot} ([{tot_fmt.format(tot_low)}%, {tot_fmt.format(tot_high)}%])"
            ),
        }

    rows = [_build_row(df_res[df_res["onset_group"] == cat], cat) for cat in ONSET_CATEGORIES]
    rows.append(_build_row(df_res, "All Incident Sepsis-3 Cases", is_overall=True))
    return rows


def compute_metavision_tables(parquet_path: Path, mimiciii_csv: Path) -> list[dict]:
    """Compute MetaVision Primary Suspicion Anchor and Earliest Rx Sensitivity blocks."""
    df_test = pd.read_parquet(parquet_path)
    septic_test = df_test[df_test["SEPSIS_LABEL"] == 1]
    df3 = pd.read_csv(mimiciii_csv)

    dec_windows = {
        sid: grp["ABS_END_H"].to_numpy(dtype=float)
        for sid, grp in septic_test.groupby("ICUSTAY_ID")
    }
    mv_stays = septic_test.groupby("ICUSTAY_ID", as_index=False).first()[
        ["ICUSTAY_ID", "T_SEPSIS3_H_ICU", "T_TREATMENT_H_ICU"]
    ].rename(columns={"T_TREATMENT_H_ICU": "T_SUSP_H_ICU_PQ"})

    mv_merged = mv_stays.merge(
        df3[["ICUSTAY_ID", "INTIME", "T_SUSPICION", "T_TREATMENT", "T_TREATMENT_H_ICU"]],
        on="ICUSTAY_ID",
        how="left",
    )

    # 1. Primary MetaVision benchmark under T_susp (midnight interval when abx-paired, point when culture-charttime)
    susp_is_mid = _is_midnight_timestamp(mv_merged["T_SUSPICION"])
    mv_susp = pd.DataFrame({
        "ICUSTAY_ID": mv_merged["ICUSTAY_ID"],
        "t_s3_h": mv_merged["T_SEPSIS3_H_ICU"],
        "a_i": mv_merged["T_SUSP_H_ICU_PQ"],
        "b_i": mv_merged["T_SUSP_H_ICU_PQ"] + np.where(susp_is_mid, 24.0, 0.0),
    })
    rows_susp = _summarize_interval_bounds(
        mv_susp,
        cohort_label="MetaVision Prospective-Replay (Suspicion Anchor T_susp)",
        dec_windows_by_stay=dec_windows,
        pct_decimals=1,
    )

    # 2. Sensitivity analysis under earliest antimicrobial order T_Rx,start (date-coarsened midnight interval)
    rx_is_mid = _is_midnight_timestamp(mv_merged["T_TREATMENT"])
    mv_rx = pd.DataFrame({
        "ICUSTAY_ID": mv_merged["ICUSTAY_ID"],
        "t_s3_h": mv_merged["T_SEPSIS3_H_ICU"],
        "a_i": mv_merged["T_TREATMENT_H_ICU"],
        "b_i": mv_merged["T_TREATMENT_H_ICU"] + np.where(rx_is_mid, 24.0, 0.0),
    })
    rows_rx = _summarize_interval_bounds(
        mv_rx,
        cohort_label="MetaVision Sensitivity: Earliest Rx (Prescription Proxy T_Rx,start)",
        dec_windows_by_stay=dec_windows,
        pct_decimals=1,
    )
    return rows_susp + rows_rx


def compute_mimiciii_broad_table(mimiciii_csv: Path) -> list[dict]:
    """Compute MIMIC-III Broad Incident Sepsis (date-level prescription proxy) bounds."""
    df3 = pd.read_csv(mimiciii_csv)
    intime = pd.to_datetime(df3["INTIME"])
    treat_date = pd.to_datetime(df3["T_TREATMENT"].astype(str).str.slice(0, 10))
    a_i = (treat_date - intime).dt.total_seconds() / 3600.0
    b_i = a_i + 24.0

    stay_df = pd.DataFrame({
        "ICUSTAY_ID": df3["ICUSTAY_ID"],
        "t_s3_h": df3["T_SEPSIS3_H_ICU"],
        "a_i": a_i,
        "b_i": b_i,
    })
    return _summarize_interval_bounds(
        stay_df,
        cohort_label="MIMIC-III Broad Incident Sepsis (Prescription Proxy T_Rx,start)",
        default_grid=np.arange(19.0, 31.0, 1.0),
        pct_decimals=2,
    )


def compute_mimiciv_table(mimiciv_csv: Path) -> list[dict]:
    """Compute MIMIC-IV Incident Sepsis bounds using eMAR point timestamps vs tracked fallbacks."""
    df4 = pd.read_csv(mimiciv_csv)
    a_i = df4["T_TREATMENT_H_ICU"].to_numpy(dtype=float)

    if "TREATMENT_EMAR_CONFIRMED" in df4.columns:
        emar_ok = df4["TREATMENT_EMAR_CONFIRMED"].fillna(False).astype(bool).to_numpy()
        n_emar = int(emar_ok.sum())
        n_tot = len(df4)
        # Minute/second eMAR charttime or non-midnight suspicion/rx timestamps have point precision (width=0);
        # midnight-coarsened fallback timestamps carry 24h uncertainty unless confirmed non-midnight.
        is_mid = _is_midnight_timestamp(df4["T_TREATMENT"])
        interval_w = np.where((~emar_ok) & is_mid, 24.0, 0.0)
        if n_emar > 0:
            label = f"MIMIC-IV Incident Sepsis (eMAR Confirmed: {n_emar}/{n_tot} = {n_emar / n_tot * 100.0:.1f}%)"
        else:
            label = "MIMIC-IV Incident Sepsis (Zero eMAR Confirmed; Fallback Only)"
    else:
        # Pre-eMAR legacy CSV fallback disclosure: never mislabel as eMAR Confirmed
        is_mid = _is_midnight_timestamp(df4["T_TREATMENT"])
        interval_w = np.where(is_mid, 24.0, 0.0)
        label = "MIMIC-IV Incident Sepsis (Legacy Prescriptions CSV — Not Yet Re-extracted With eMAR)"
        logger.warning(
            "MIMIC-IV CSV lacks TREATMENT_EMAR_CONFIRMED column; labeling transparently as non-eMAR legacy baseline."
        )

    stay_df = pd.DataFrame({
        "ICUSTAY_ID": df4["ICUSTAY_ID"],
        "t_s3_h": df4["T_SEPSIS3_H_ICU"],
        "a_i": a_i,
        "b_i": a_i + interval_w,
    })
    return _summarize_interval_bounds(
        stay_df,
        cohort_label=label,
        default_grid=np.arange(19.0, 31.0, 1.0),
        pct_decimals=2,
    )


def main():
    parser = argparse.ArgumentParser(description="Compute Table 4 / S4 interval-censored opportunity bounds")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--mimiciii-csv", type=Path, default=None)
    parser.add_argument("--mimiciv-csv", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root
    table_dir = root / "reports" / "tables"
    parquet_path = args.parquet_path or (root / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet")
    mimiciii_csv = args.mimiciii_csv or (table_dir / "tri_onset_labels_mimiciii.csv")
    mimiciv_csv = args.mimiciv_csv or (table_dir / "tri_onset_labels_mimiciv.csv")
    out_csv = args.out_csv or (table_dir / "Table4_Two_Axis_Subgroup_Uncertainty_Matrix.csv")

    all_rows = compute_metavision_tables(parquet_path, mimiciii_csv)
    all_rows.extend(compute_mimiciii_broad_table(mimiciii_csv))
    if mimiciv_csv.exists():
        all_rows.extend(compute_mimiciv_table(mimiciv_csv))

    df_t4 = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_t4.to_csv(out_csv, index=False)
    logger.info("Saved Table 4 / S4 bounds to %s (%d rows)", out_csv, len(df_t4))
    print(df_t4.to_string(index=False))


if __name__ == "__main__":
    main()
