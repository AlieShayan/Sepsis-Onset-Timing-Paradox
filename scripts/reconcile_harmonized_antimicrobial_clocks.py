#!/usr/bin/env python3
"""reconcile_harmonized_antimicrobial_clocks.py

Audits and enriches the MetaVision prospective-replay benchmark parquet
(reports/predictions/canonical_test_predictions_harmonized.parquet) across all
evaluated ICU stays (cases and non-sepsis controls) using the exact Section S1.5
24-class antimicrobial dictionary and systemic route rules.

Adds two explicit non-conflated columns:
  - T_SUSPICION_H_ICU        : Existing suspicion/treatment clock from upstream
                               benchmark (unchanged).
  - T_RX_ANTIMICROBIAL_H_ICU : Earliest Section S1.5 24-class systemic
                               antimicrobial prescription start relative to ICU
                               INTIME (`NaN` if no qualifying antimicrobial was
                               prescribed within [INTIME - lookback_hours, ...);
                               never filled with T_SUSPICION).

Existing `T_TREATMENT_H_ICU` is preserved unchanged so legacy suspicion-anchored
and Table 3 outputs remain reproducible without breaking downstream scripts.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.antimicrobial_dictionary import (
    filter_systemic_route_mask,
    mask_qualifying_antimicrobial_names,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _resolve_mimiciii_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for key in ("MIMICIII_SOURCE", "MIMIC3_DIR"):
        val = os.environ.get(key)
        if val:
            return Path(val)
    data_root = os.environ.get("MIMIC_DATA_ROOT")
    if data_root:
        return Path(data_root) / "mimic-iii-clinical-database-1.4"
    return PROJECT_ROOT / "data" / "raw" / "mimic-iii-clinical-database-1.4"


def reconcile_metavision_antimicrobial_clocks(
    parquet_path: Path,
    mimiciii_source: Path,
    routes_mode: str = "systemic",
    lookback_hours: float | None = 24.0,
    chunksize: int = 500_000,
) -> dict:
    """Extract clean 24-class antimicrobial clocks for all stays in parquet and save in-place."""
    for req in ("ICUSTAYS.csv.gz", "PRESCRIPTIONS.csv.gz"):
        if not (mimiciii_source / req).exists():
            raise FileNotFoundError(
                f"Required MIMIC-III file not found: {mimiciii_source / req}. "
                "Pass --mimiciii-source or set MIMICIII_SOURCE."
            )

    logger.info("Loading harmonized benchmark parquet from %s", parquet_path)
    df_pq = pd.read_parquet(parquet_path)

    stay_summary = df_pq.groupby("ICUSTAY_ID", as_index=False)[
        ["SEPSIS_LABEL", "T_SEPSIS3_H_ICU", "T_TREATMENT_H_ICU"]
    ].first()
    mv_stay_ids = set(stay_summary["ICUSTAY_ID"].astype(int).unique())
    logger.info("Cohort size: %d total stays (%d windows)", len(mv_stay_ids), len(df_pq))

    icu_df = pd.read_csv(
        mimiciii_source / "ICUSTAYS.csv.gz",
        usecols=["HADM_ID", "ICUSTAY_ID", "INTIME"],
    )
    icu_df = icu_df[icu_df["ICUSTAY_ID"].isin(mv_stay_ids)].copy()
    icu_df["INTIME"] = pd.to_datetime(icu_df["INTIME"])
    if len(icu_df) != len(mv_stay_ids):
        raise RuntimeError(
            f"ICUSTAYS linkage mismatch: matched {len(icu_df)} vs expected {len(mv_stay_ids)} stays."
        )

    hadm_set = set(icu_df["HADM_ID"].astype(int).unique())
    rx_chunks = []
    rx_total_rows = 0
    rx_route_rows = 0
    rx_abx_rows = 0

    logger.info("Streaming MIMIC-III PRESCRIPTIONS from %s", mimiciii_source / "PRESCRIPTIONS.csv.gz")
    for chunk in pd.read_csv(
        mimiciii_source / "PRESCRIPTIONS.csv.gz",
        usecols=["HADM_ID", "STARTDATE", "ROUTE", "DRUG_TYPE", "DRUG"],
        chunksize=chunksize,
        on_bad_lines="skip",
        low_memory=False,
    ):
        sub = chunk[chunk["HADM_ID"].isin(hadm_set)].copy()
        if sub.empty:
            continue
        rx_total_rows += len(sub)
        sub["STARTDATE"] = pd.to_datetime(sub["STARTDATE"], errors="coerce")
        sub = sub.dropna(subset=["STARTDATE"])
        sub["ROUTE_CLEAN"] = sub["ROUTE"].fillna("").astype(str).str.upper().str.strip()
        sub["DRUG_TYPE_CLEAN"] = sub["DRUG_TYPE"].fillna("").astype(str).str.upper().str.strip()

        mask_rt = filter_systemic_route_mask(sub["ROUTE_CLEAN"], routes_mode=routes_mode, allow_missing=False)
        mask_na = sub["DRUG_TYPE_CLEAN"] != "ADDITIVE"
        mask_abx = mask_qualifying_antimicrobial_names(sub["DRUG"])

        rx_route_rows += int((mask_rt & mask_na).sum())
        kept = sub[mask_rt & mask_na & mask_abx][["HADM_ID", "STARTDATE"]]
        rx_abx_rows += len(kept)
        if not kept.empty:
            rx_chunks.append(kept)

    logger.info(
        "[MIMIC-III MV PRESCRIPTIONS] Cohort rows=%d -> route+non-additive=%d (%.1f%%) -> 24-class antimicrobials=%d (%.1f%%)",
        rx_total_rows,
        rx_route_rows,
        (rx_route_rows / rx_total_rows * 100.0) if rx_total_rows else 0.0,
        rx_abx_rows,
        (rx_abx_rows / rx_total_rows * 100.0) if rx_total_rows else 0.0,
    )

    rx_abx = pd.concat(rx_chunks, ignore_index=True) if rx_chunks else pd.DataFrame(columns=["HADM_ID", "STARTDATE"])
    merged_rx = rx_abx.merge(icu_df[["HADM_ID", "ICUSTAY_ID", "INTIME"]], on="HADM_ID", how="inner")
    if lookback_hours is not None:
        merged_rx = merged_rx[merged_rx["STARTDATE"] >= (merged_rx["INTIME"] - pd.Timedelta(hours=lookback_hours))]

    first_rx = (
        merged_rx.groupby("ICUSTAY_ID", as_index=False)["STARTDATE"]
        .min()
        .merge(icu_df[["ICUSTAY_ID", "INTIME"]], on="ICUSTAY_ID", how="inner")
    )
    first_rx["T_RX_ANTIMICROBIAL_H_ICU"] = (
        first_rx["STARTDATE"] - first_rx["INTIME"]
    ).dt.total_seconds() / 3600.0

    stay_rx = stay_summary.merge(first_rx[["ICUSTAY_ID", "T_RX_ANTIMICROBIAL_H_ICU"]], on="ICUSTAY_ID", how="left")
    rx_map = stay_rx.set_index("ICUSTAY_ID")["T_RX_ANTIMICROBIAL_H_ICU"]

    # Preserve T_SUSPICION_H_ICU explicitly (unchanged upstream suspicion clock) alongside clean antimicrobial clock
    if "T_SUSPICION_H_ICU" not in df_pq.columns:
        df_pq["T_SUSPICION_H_ICU"] = df_pq["T_TREATMENT_H_ICU"]
    df_pq["T_RX_ANTIMICROBIAL_H_ICU"] = df_pq["ICUSTAY_ID"].map(rx_map).astype("float64")

    ctrl_old_untreated = float(stay_summary.loc[stay_summary["SEPSIS_LABEL"] == 0, "T_TREATMENT_H_ICU"].isna().mean() * 100.0)
    ctrl_new = stay_rx.loc[stay_rx["SEPSIS_LABEL"] == 0, "T_RX_ANTIMICROBIAL_H_ICU"]
    ctrl_new_untreated = float(ctrl_new.isna().mean() * 100.0)
    sep_new = stay_rx.loc[stay_rx["SEPSIS_LABEL"] == 1, "T_RX_ANTIMICROBIAL_H_ICU"]
    sep_new_untreated = float(sep_new.isna().mean() * 100.0)

    r0_rx_mask = df_pq["T_RX_ANTIMICROBIAL_H_ICU"].isna() | (df_pq["ABS_END_H"] <= df_pq["T_RX_ANTIMICROBIAL_H_ICU"])
    r0_rx_df = df_pq[r0_rx_mask]
    n_pos_rx = int((r0_rx_df["LABEL"] == 1).sum())
    n_cov_pos_stays = int(r0_rx_df.loc[r0_rx_df["LABEL"] == 1, "ICUSTAY_ID"].nunique())

    logger.info(
        "Controls (N=%d): legacy null T_TREATMENT_H_ICU (non-suspicion) = %.2f%%; "
        "clean 24-class untreated controls (T_RX_ANTIMICROBIAL_H_ICU is NaN) = %.2f%% (%d/%d)",
        len(ctrl_new), ctrl_old_untreated, ctrl_new_untreated, int(ctrl_new.isna().sum()), len(ctrl_new),
    )
    logger.info(
        "Sepsis (N=%d): clean 24-class antimicrobial found = %d (%.2f%%), missing/untreated (NaN) = %d (%.2f%%)",
        len(sep_new), int(sep_new.notna().sum()), 100.0 - sep_new_untreated, int(sep_new.isna().sum()), sep_new_untreated,
    )
    logger.info(
        "Uniform pre-antimicrobial risk set R0_Rx: %d stays, %d windows, %d positive windows across %d covered sepsis stays",
        r0_rx_df["ICUSTAY_ID"].nunique(), len(r0_rx_df), n_pos_rx, n_cov_pos_stays,
    )

    df_pq.to_parquet(parquet_path, index=False)
    logger.info("Updated harmonized parquet with T_SUSPICION_H_ICU and T_RX_ANTIMICROBIAL_H_ICU at %s", parquet_path)

    return {
        "n_stays": len(stay_rx),
        "ctrl_old_untreated_pct": ctrl_old_untreated,
        "ctrl_new_untreated_pct": ctrl_new_untreated,
        "sep_new_untreated_pct": sep_new_untreated,
        "r0_rx_stays": int(r0_rx_df["ICUSTAY_ID"].nunique()),
        "r0_rx_windows": int(len(r0_rx_df)),
        "r0_rx_pos_windows": n_pos_rx,
        "r0_rx_pos_stays": n_cov_pos_stays,
    }


def main():
    parser = argparse.ArgumentParser(description="Add clean 24-class antimicrobial clock column to MetaVision parquet")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--parquet-path", type=Path, default=None)
    parser.add_argument("--mimiciii-source", type=Path, default=None)
    parser.add_argument("--routes-mode", choices=("systemic", "iv"), default="systemic")
    parser.add_argument("--lookback-hours", type=float, default=24.0, help="Pre-ICU lookback floor in hours (negative disables)")
    parser.add_argument("--chunksize", type=int, default=500_000)
    args = parser.parse_args()

    pq_path = args.parquet_path or (args.project_root / "reports" / "predictions" / "canonical_test_predictions_harmonized.parquet")
    m3_src = _resolve_mimiciii_dir(args.mimiciii_source)
    lb = None if args.lookback_hours < 0 else args.lookback_hours

    reconcile_metavision_antimicrobial_clocks(
        parquet_path=pq_path,
        mimiciii_source=m3_src,
        routes_mode=args.routes_mode,
        lookback_hours=lb,
        chunksize=args.chunksize,
    )


if __name__ == "__main__":
    main()
