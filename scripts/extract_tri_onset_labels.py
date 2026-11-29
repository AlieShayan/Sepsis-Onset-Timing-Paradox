#!/usr/bin/env python3
"""extract_tri_onset_labels.py

Extracts operational onset timestamps for each ICU admission across
MIMIC-III (MetaVision / CareVue) and MIMIC-IV:
  1. T_sepsis3   : Canonical Sepsis-3 consensus onset (culture + abx + delta SOFA >= 2)
  2. T_treatment : Clinical intervention onset (earliest qualifying antimicrobial)
  3. T_sofa      : Acute organ-dysfunction onset marker recorded in upstream cohort (T_ONSET)

Implements Section S1.5 & Table S1C rules:
  - Filters DRUG / drug / medication strictly against the 24-class antimicrobial dictionary.
  - Excludes topical, ophthalmic, otic, inhaled, catheter-flush, bladder-irrigation products,
    non-systemic routes, and DRUG_TYPE == "ADDITIVE".
  - For MIMIC-IV, streams hosp/emar.csv.gz + deduplicated hosp/emar_detail.csv.gz first,
    logs the complete cohort event_txt distribution, keeps verified administration events,
    uses emar.charttime as primary T_TREATMENT, and explicitly tracks fallbacks to
    hosp/prescriptions.csv.gz and T_SUSPICION.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("SEPSIS_TIMING_ROOT", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.antimicrobial_dictionary import (
    EXCLUDED_PRODUCT_REGEX,
    filter_systemic_route_mask,
    mask_qualifying_antimicrobial_names,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Exact lowercase normalized eMAR event_txt allowlist & exclusions verified against MIMIC-IV v3.1
ADMIN_EVENT_TXT_ALLOWLIST: frozenset[str] = frozenset({
    "administered",
    "administered bolus from iv drip",
    "administered in other location",
    "delayed administered",
    "partial administered",
    "started",
    "started in other location",
    "delayed started",
    "restarted",
    "restarted in other location",
    "applied",
    "applied in other location",
    "delayed applied",
    "removed existing / applied new",
})

EXCLUDED_EVENT_TXT_SET: frozenset[str] = frozenset({
    "",
    "<na>",
    "not given",
    "not given per sliding scale",
    "hold dose",
    "not started",
    "not started per sliding scale",
    "not applied",
    "delayed not applied",
    "stopped",
    "stopped - unscheduled",
    "stopped in other location",
    "stopped - unscheduled in other location",
    "stopped as directed",
    "delayed stopped",
    "not stopped",
    "flushed",
    "flushed in other location",
    "delayed flushed",
    "not flushed",
    "removed",
    "removed in other location",
    "delayed removed",
    "not removed",
    "assessed",
    "assessed in other location",
    "delayed assessed",
    "not assessed",
    "confirmed",
    "confirmed in other location",
    "delayed confirmed",
    "not confirmed",
    "rate change",
    "infusion reconciliation",
    "infusion reconciliation not done",
    "delayed",
    "in other location",
    "documented in o.r. holding",
    "read",
})


def _resolve_default_preprocessing_root() -> Path:
    env_val = os.environ.get("SEPSIS_PREPROCESSING_ROOT")
    if env_val:
        return Path(env_val)
    sibling = PROJECT_ROOT.parent / "Personalized-Medicine-Early-Sepsis-Prediction"
    return sibling if sibling.exists() else PROJECT_ROOT


def _resolve_mimic_dir(explicit: Path | None, env_keys: tuple[str, ...], fallback_dirname: str) -> Path:
    if explicit is not None:
        return explicit
    for key in env_keys:
        val = os.environ.get(key)
        if val:
            return Path(val)
    data_root = os.environ.get("MIMIC_DATA_ROOT")
    if data_root:
        return Path(data_root) / fallback_dirname
    return PROJECT_ROOT / "data" / "raw" / fallback_dirname


def _validate_required_files(base_dir: Path, rel_paths: list[str], label: str) -> None:
    missing = [str(base_dir / rel) for rel in rel_paths if not (base_dir / rel).exists()]
    if missing:
        raise FileNotFoundError(
            f"{label} raw data files not found under {base_dir}: missing {missing}. "
            "Mount the dataset volume or pass --mimiciii-source / --mimiciv-source / env vars."
        )


def _select_earliest_treatment(
    events: pd.DataFrame,
    cohort: pd.DataFrame,
    hadm_col: str,
    time_col: str,
    lookback_hours: float = 24.0,
) -> pd.DataFrame:
    """Link medication events to ICU stays within [INTIME - 24h, ...) and return earliest timestamp + route."""
    if events.empty:
        return pd.DataFrame(columns=["ICUSTAY_ID", "T_TREATMENT_EVENT", "TREATMENT_ROUTE"])
    merged = events.merge(
        cohort[["HADM_ID", "ICUSTAY_ID", "INTIME"]],
        left_on=hadm_col,
        right_on="HADM_ID",
        how="inner",
    )
    in_window = merged[merged[time_col] >= (merged["INTIME"] - pd.Timedelta(hours=lookback_hours))]
    if in_window.empty:
        return pd.DataFrame(columns=["ICUSTAY_ID", "T_TREATMENT_EVENT", "TREATMENT_ROUTE"])
    in_window = in_window.sort_values(["ICUSTAY_ID", time_col])
    earliest = in_window.drop_duplicates(subset=["ICUSTAY_ID"], keep="first")
    route_col = "ROUTE_CLEAN" if "ROUTE_CLEAN" in earliest.columns else None
    out = pd.DataFrame({
        "ICUSTAY_ID": earliest["ICUSTAY_ID"].values,
        "T_TREATMENT_EVENT": earliest[time_col].values,
        "TREATMENT_ROUTE": earliest[route_col].values if route_col else np.nan,
    })
    return out


def filter_prescriptions_antimicrobial(
    rx: pd.DataFrame,
    drug_col: str,
    route_col: str,
    drug_type_col: str,
    routes_mode: str = "systemic",
    stage_label: str = "prescriptions",
) -> pd.DataFrame:
    """Apply Section S1.5 antimicrobial dictionary, route, and additive filters."""
    n_in = len(rx)
    rx = rx.copy()
    rx["ROUTE_CLEAN"] = rx[route_col].fillna("").astype(str).str.upper().str.strip()
    rx["DRUG_TYPE_CLEAN"] = rx[drug_type_col].fillna("").astype(str).str.upper().str.strip()

    mask_route = filter_systemic_route_mask(rx["ROUTE_CLEAN"], routes_mode=routes_mode, allow_missing=False)
    mask_not_additive = rx["DRUG_TYPE_CLEAN"] != "ADDITIVE"
    mask_abx = mask_qualifying_antimicrobial_names(rx[drug_col])

    rx_route_nonadd = rx[mask_route & mask_not_additive]
    rx_filtered = rx[mask_route & mask_not_additive & mask_abx].copy()
    logger.info(
        "[%s] Cohort rows=%d -> route+non-additive=%d (%.1f%%) -> 24-class antimicrobials=%d (%.1f%%)",
        stage_label,
        n_in,
        len(rx_route_nonadd),
        (len(rx_route_nonadd) / n_in * 100.0) if n_in else 0.0,
        len(rx_filtered),
        (len(rx_filtered) / n_in * 100.0) if n_in else 0.0,
    )
    return rx_filtered


def classify_emar_event_mask(event_series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Keep verified administration events (including Delayed Administered/Started) and flag unseen values."""
    ev = event_series.fillna("").astype(str).str.strip().str.lower()
    keep = ev.isin(ADMIN_EVENT_TXT_ALLOWLIST)
    unknown_vals = sorted(set(ev[~ev.isin(ADMIN_EVENT_TXT_ALLOWLIST | EXCLUDED_EVENT_TXT_SET)]))
    return keep, unknown_vals


def _finalize_tri_onset_frame(df_out: pd.DataFrame) -> pd.DataFrame:
    df_out["T_SOFA"] = df_out["T_ONSET"]
    df_out["T_SEPSIS3_H_ICU"] = df_out["T_ONSET_H_ICU"]
    df_out["T_TREATMENT_H_ICU"] = (df_out["T_TREATMENT"] - df_out["INTIME"]).dt.total_seconds() / 3600.0
    df_out["T_SOFA_H_ICU"] = df_out["T_SEPSIS3_H_ICU"]
    df_out["delta_treatment_gap_h"] = (df_out["T_ONSET"] - df_out["T_TREATMENT"]).dt.total_seconds() / 3600.0
    df_out["delta_suspicion_gap_h"] = (df_out["T_ONSET"] - df_out["T_SUSPICION"]).dt.total_seconds() / 3600.0
    return df_out


def extract_tri_onset_mimiciii(
    cohort_path: Path,
    mimic_source: Path,
    output_path: Path,
    routes_mode: str = "systemic",
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    """Extract tri-onset labels for MIMIC-III using strict 24-class antimicrobial filtering."""
    _validate_required_files(mimic_source, ["PRESCRIPTIONS.csv.gz"], "MIMIC-III")
    logger.info("Loading MIMIC-III cohort from %s", cohort_path)
    cohort = pd.read_csv(cohort_path)
    for col in ("INTIME", "OUTTIME", "T_ONSET", "T_SUSPICION"):
        cohort[col] = pd.to_datetime(cohort[col])

    hadm_set = set(cohort["HADM_ID"].dropna().astype(int).unique())
    logger.info("Found %d stays across %d HADMs (MIMIC-III)", len(cohort), len(hadm_set))

    rx_path = mimic_source / "PRESCRIPTIONS.csv.gz"
    rx_chunks = []
    for chunk in pd.read_csv(
        rx_path,
        usecols=["HADM_ID", "STARTDATE", "ROUTE", "DRUG_TYPE", "DRUG"],
        chunksize=chunksize,
        on_bad_lines="skip",
        low_memory=False,
    ):
        sub = chunk[chunk["HADM_ID"].isin(hadm_set)].copy()
        if not sub.empty:
            sub["STARTDATE"] = pd.to_datetime(sub["STARTDATE"], errors="coerce")
            sub = sub.dropna(subset=["STARTDATE"])
            if not sub.empty:
                rx_chunks.append(sub)

    rx = pd.concat(rx_chunks, ignore_index=True) if rx_chunks else pd.DataFrame(
        columns=["HADM_ID", "STARTDATE", "ROUTE", "DRUG_TYPE", "DRUG"]
    )
    rx_abx = filter_prescriptions_antimicrobial(
        rx, drug_col="DRUG", route_col="ROUTE", drug_type_col="DRUG_TYPE",
        routes_mode=routes_mode, stage_label="MIMIC-III PRESCRIPTIONS",
    )
    first_rx = _select_earliest_treatment(rx_abx, cohort, hadm_col="HADM_ID", time_col="STARTDATE")

    df_out = cohort.copy().merge(first_rx, on="ICUSTAY_ID", how="left")
    has_rx = df_out["T_TREATMENT_EVENT"].notna()
    df_out["TREATMENT_SOURCE"] = np.where(has_rx, "prescriptions", "suspicion_fallback")
    df_out["TREATMENT_EMAR_CONFIRMED"] = False
    df_out["TREATMENT_FALLBACK_TO_SUSPICION"] = (~has_rx).astype(int)
    df_out["T_TREATMENT"] = df_out["T_TREATMENT_EVENT"].fillna(df_out["T_SUSPICION"])

    n_fb = int((~has_rx).sum())
    n_tot = len(df_out)
    logger.info(
        "MIMIC-III treatment source summary: prescriptions=%d/%d (%.2f%%), T_SUSPICION fallback=%d/%d (%.2f%%)",
        n_tot - n_fb, n_tot, ((n_tot - n_fb) / n_tot * 100.0) if n_tot else 0.0,
        n_fb, n_tot, (n_fb / n_tot * 100.0) if n_tot else 0.0,
    )

    df_out = _finalize_tri_onset_frame(df_out)
    cols_to_keep = [
        "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "DBSOURCE", "FIRST_CAREUNIT",
        "INTIME", "OUTTIME", "ICU_LOS_HOURS", "AGE_AT_ADMISSION",
        "T_ONSET", "T_SUSPICION", "T_TREATMENT", "T_SOFA",
        "T_SEPSIS3_H_ICU", "T_TREATMENT_H_ICU", "T_SOFA_H_ICU",
        "delta_treatment_gap_h", "delta_suspicion_gap_h",
        "TREATMENT_SOURCE", "TREATMENT_EMAR_CONFIRMED", "TREATMENT_FALLBACK_TO_SUSPICION", "TREATMENT_ROUTE",
        "SUSPICION_PAIR_TIMING", "SEPSIS_LABEL",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final = df_out[[c for c in cols_to_keep if c in df_out.columns]]
    df_final.to_csv(output_path, index=False)
    logger.info("Saved MIMIC-III tri-onset labels to %s (%d rows)", output_path, len(df_final))
    return df_final


def _stream_mimiciv_emar(
    mimic_source: Path,
    hadm_set: set[int],
    routes_mode: str = "systemic",
    chunksize: int = 1_000_000,
    inspect_only: bool = False,
) -> tuple[pd.DataFrame, Counter]:
    """Stream hosp/emar.csv.gz + deduplicated hosp/emar_detail.csv.gz for qualifying antimicrobials."""
    emar_path = mimic_source / "hosp" / "emar.csv.gz"
    detail_path = mimic_source / "hosp" / "emar_detail.csv.gz"

    event_counts: Counter = Counter()
    all_unknown_events: set[str] = set()
    emar_chunks = []
    emar_usecols = ["hadm_id", "event_txt"] if inspect_only else ["hadm_id", "emar_id", "emar_seq", "charttime", "medication", "event_txt"]

    logger.info("Streaming MIMIC-IV eMAR from %s (chunksize=%d)", emar_path, chunksize)
    rows_scanned = 0
    for chunk in pd.read_csv(
        emar_path,
        usecols=emar_usecols,
        chunksize=chunksize,
        on_bad_lines="skip",
        low_memory=False,
    ):
        rows_scanned += len(chunk)
        sub = chunk[chunk["hadm_id"].isin(hadm_set)]
        if sub.empty:
            continue
        event_counts.update(sub["event_txt"].fillna("<NA>").astype(str).tolist())
        if inspect_only:
            continue
        sub = sub.copy()
        sub["charttime"] = pd.to_datetime(sub["charttime"], errors="coerce")
        sub = sub.dropna(subset=["charttime"])
        ev_keep, unknown_ev = classify_emar_event_mask(sub["event_txt"])
        all_unknown_events.update(unknown_ev)
        abx_keep = mask_qualifying_antimicrobial_names(sub["medication"])
        kept = sub[ev_keep & abx_keep]
        if not kept.empty:
            emar_chunks.append(kept)
    logger.info("Scanned %d total rows in %s", rows_scanned, emar_path.name)

    logger.info("MIMIC-IV eMAR cohort event_txt frequency distribution (%d unique values):", len(event_counts))
    for ev_val, cnt in event_counts.most_common():
        logger.info("  event_txt=%r: %d rows", ev_val, cnt)
    if all_unknown_events:
        logger.warning("Uncategorized MIMIC-IV eMAR event_txt values excluded by allowlist: %s", sorted(all_unknown_events))

    if inspect_only:
        return pd.DataFrame(), event_counts

    if not emar_chunks:
        logger.warning("No qualifying eMAR antimicrobial administration rows matched cohort.")
        return pd.DataFrame(columns=["hadm_id", "emar_id", "charttime", "medication", "ROUTE_CLEAN"]), event_counts

    emar_df = pd.concat(emar_chunks, ignore_index=True)
    candidate_emar_ids = set(emar_df["emar_id"].dropna().astype(str).unique())
    logger.info("Streaming MIMIC-IV eMAR detail from %s for %d candidate emar_ids", detail_path, len(candidate_emar_ids))

    detail_chunks = []
    for chunk in pd.read_csv(
        detail_path,
        usecols=["emar_id", "emar_seq", "parent_field_ordinal", "route", "complete_dose_not_given", "product_description"],
        chunksize=chunksize,
        on_bad_lines="skip",
        low_memory=False,
    ):
        sub = chunk[chunk["emar_id"].astype(str).isin(candidate_emar_ids)]
        if not sub.empty:
            detail_chunks.append(sub)

    if chunks := detail_chunks:
        detail_raw = pd.concat(chunks, ignore_index=True)
        detail_raw["emar_id"] = detail_raw["emar_id"].astype(str)
        # Prefer detail rows carrying explicit route and lowest parent_field_ordinal/emar_seq before deduplicating per emar_id
        detail_raw["_has_route"] = detail_raw["route"].notna() & (detail_raw["route"].astype(str).str.strip() != "")
        detail_raw["_ord_num"] = pd.to_numeric(detail_raw["parent_field_ordinal"], errors="coerce").fillna(-1.0)
        detail_raw = detail_raw.sort_values(
            ["emar_id", "_has_route", "_ord_num", "emar_seq"],
            ascending=[True, False, True, True],
        )
        detail_dedup = detail_raw.drop_duplicates(subset=["emar_id"], keep="first").drop(columns=["_has_route", "_ord_num"])
        assert detail_dedup["emar_id"].is_unique, "emar_detail deduplication failed uniqueness check"
        emar_df["emar_id"] = emar_df["emar_id"].astype(str)
        emar_joined = emar_df.merge(
            detail_dedup[["emar_id", "route", "complete_dose_not_given", "product_description"]],
            on="emar_id",
            how="left",
        )
    else:
        emar_joined = emar_df.copy()
        emar_joined["route"] = np.nan
        emar_joined["complete_dose_not_given"] = np.nan
        emar_joined["product_description"] = np.nan

    n_joined = len(emar_joined)
    not_given_flag = emar_joined["complete_dose_not_given"].fillna("").astype(str).str.upper().str.strip().isin({"Y", "YES", "TRUE", "1"})
    prod_excluded = emar_joined["product_description"].fillna("").astype(str).str.contains(EXCLUDED_PRODUCT_REGEX, regex=True, na=False)
    # Require systemic route if detail route is populated; track missing-route fraction transparently
    n_missing_route = int((emar_joined["route"].isna() | (emar_joined["route"].astype(str).str.strip() == "")).sum())
    route_ok = filter_systemic_route_mask(emar_joined["route"], routes_mode=routes_mode, allow_missing=True)

    emar_valid = emar_joined[(~not_given_flag) & (~prod_excluded) & route_ok].copy()
    emar_valid["ROUTE_CLEAN"] = emar_valid["route"].fillna("EMAR_UNSPECIFIED").astype(str).str.upper().str.strip()
    logger.info(
        "[MIMIC-IV eMAR] Candidate admin abx rows=%d -> after emar_detail route/not-given filter=%d (missing detail route in %d rows)",
        n_joined, len(emar_valid), n_missing_route,
    )
    return emar_valid, event_counts


def extract_tri_onset_mimiciv(
    cohort_path: Path,
    mimic_source: Path,
    output_path: Path,
    routes_mode: str = "systemic",
    allow_rx_fallback: bool = True,
    chunksize: int = 1_000_000,
    inspect_only: bool = False,
) -> pd.DataFrame:
    """Extract tri-onset labels for MIMIC-IV using eMAR primary + tracked prescriptions/suspicion fallbacks."""
    req = ["hosp/emar.csv.gz", "hosp/emar_detail.csv.gz"]
    if allow_rx_fallback and not inspect_only:
        req.append("hosp/prescriptions.csv.gz")
    _validate_required_files(mimic_source, req, "MIMIC-IV")

    logger.info("Loading MIMIC-IV cohort from %s", cohort_path)
    cohort = pd.read_csv(cohort_path)
    for col in ("INTIME", "OUTTIME", "T_ONSET", "T_SUSPICION"):
        cohort[col] = pd.to_datetime(cohort[col])

    hadm_set = set(cohort["HADM_ID"].dropna().astype(int).unique())
    logger.info("Found %d stays across %d HADMs in MIMIC-IV", len(cohort), len(hadm_set))

    emar_valid, _ = _stream_mimiciv_emar(
        mimic_source, hadm_set=hadm_set, routes_mode=routes_mode, chunksize=chunksize, inspect_only=inspect_only
    )
    if inspect_only:
        return pd.DataFrame()

    first_emar = _select_earliest_treatment(emar_valid, cohort, hadm_col="hadm_id", time_col="charttime")
    df_out = cohort.copy().merge(
        first_emar.rename(columns={"T_TREATMENT_EVENT": "T_EMAR", "TREATMENT_ROUTE": "EMAR_ROUTE"}),
        on="ICUSTAY_ID",
        how="left",
    )

    if allow_rx_fallback:
        missing_emar_hadms = set(df_out.loc[df_out["T_EMAR"].isna(), "HADM_ID"].dropna().astype(int).unique())
        if missing_emar_hadms:
            rx_path = mimic_source / "hosp" / "prescriptions.csv.gz"
            logger.info("Streaming MIMIC-IV prescriptions fallback from %s for %d stays without eMAR", rx_path, len(missing_emar_hadms))
            rx_chunks = []
            for chunk in pd.read_csv(
                rx_path,
                usecols=["hadm_id", "starttime", "route", "drug_type", "drug"],
                chunksize=chunksize,
                on_bad_lines="skip",
                low_memory=False,
            ):
                sub = chunk[chunk["hadm_id"].isin(missing_emar_hadms)].copy()
                if not sub.empty:
                    sub["starttime"] = pd.to_datetime(sub["starttime"], errors="coerce")
                    sub = sub.dropna(subset=["starttime"])
                    if not sub.empty:
                        rx_chunks.append(sub)
            rx_df = pd.concat(rx_chunks, ignore_index=True) if rx_chunks else pd.DataFrame(
                columns=["hadm_id", "starttime", "route", "drug_type", "drug"]
            )
            rx_abx = filter_prescriptions_antimicrobial(
                rx_df, drug_col="drug", route_col="route", drug_type_col="drug_type",
                routes_mode=routes_mode, stage_label="MIMIC-IV PRESCRIPTIONS FALLBACK",
            )
            first_rx = _select_earliest_treatment(rx_abx, cohort, hadm_col="hadm_id", time_col="starttime")
            df_out = df_out.merge(
                first_rx.rename(columns={"T_TREATMENT_EVENT": "T_RX_FALLBACK", "TREATMENT_ROUTE": "RX_ROUTE"}),
                on="ICUSTAY_ID",
                how="left",
            )
        else:
            df_out["T_RX_FALLBACK"] = pd.NaT
            df_out["RX_ROUTE"] = np.nan
    else:
        df_out["T_RX_FALLBACK"] = pd.NaT
        df_out["RX_ROUTE"] = np.nan

    has_emar = df_out["T_EMAR"].notna()
    has_rx_fb = (~has_emar) & df_out["T_RX_FALLBACK"].notna()
    is_susp_fb = (~has_emar) & (~has_rx_fb)

    df_out["TREATMENT_SOURCE"] = np.where(
        has_emar, "emar", np.where(has_rx_fb, "prescriptions_fallback", "suspicion_fallback")
    )
    df_out["TREATMENT_EMAR_CONFIRMED"] = has_emar
    df_out["TREATMENT_FALLBACK_TO_SUSPICION"] = is_susp_fb.astype(int)
    df_out["TREATMENT_ROUTE"] = np.where(has_emar, df_out["EMAR_ROUTE"], df_out["RX_ROUTE"])
    df_out["T_TREATMENT"] = df_out["T_EMAR"].fillna(df_out["T_RX_FALLBACK"]).fillna(df_out["T_SUSPICION"])

    n_tot = len(df_out)
    n_em = int(has_emar.sum())
    n_rx = int(has_rx_fb.sum())
    n_su = int(is_susp_fb.sum())
    logger.info(
        "MIMIC-IV treatment source summary: eMAR=%d/%d (%.2f%%), prescriptions_fallback=%d/%d (%.2f%%), T_SUSPICION_fallback=%d/%d (%.2f%%)",
        n_em, n_tot, (n_em / n_tot * 100.0) if n_tot else 0.0,
        n_rx, n_tot, (n_rx / n_tot * 100.0) if n_tot else 0.0,
        n_su, n_tot, (n_su / n_tot * 100.0) if n_tot else 0.0,
    )
    if "ANCHOR_YEAR_GROUP" in df_out.columns:
        by_yr = df_out.groupby("ANCHOR_YEAR_GROUP")["TREATMENT_EMAR_CONFIRMED"].agg(["count", "sum", "mean"])
        logger.info("MIMIC-IV eMAR coverage by ANCHOR_YEAR_GROUP:\n%s", by_yr.to_string())

    df_out = _finalize_tri_onset_frame(df_out)
    cols_to_keep = [
        "SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "FIRST_CAREUNIT",
        "ANCHOR_YEAR_GROUP", "anchor_year_group_normalized",
        "INTIME", "OUTTIME", "ICU_LOS_HOURS", "AGE_AT_ADMISSION",
        "T_ONSET", "T_SUSPICION", "T_TREATMENT", "T_SOFA",
        "T_SEPSIS3_H_ICU", "T_TREATMENT_H_ICU", "T_SOFA_H_ICU",
        "delta_treatment_gap_h", "delta_suspicion_gap_h",
        "TREATMENT_SOURCE", "TREATMENT_EMAR_CONFIRMED", "TREATMENT_FALLBACK_TO_SUSPICION", "TREATMENT_ROUTE",
        "SEPSIS_LABEL",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_final = df_out[[c for c in cols_to_keep if c in df_out.columns]]
    df_final.to_csv(output_path, index=False)
    logger.info("Saved MIMIC-IV tri-onset labels to %s (%d rows)", output_path, len(df_final))
    return df_final


def main():
    default_prep_root = _resolve_default_preprocessing_root()
    parser = argparse.ArgumentParser(description="Extract tri-onset labels for MIMIC-III and MIMIC-IV")
    parser.add_argument("--repo-root", type=Path, default=default_prep_root, help="Path to cohort preprocessing repo")
    parser.add_argument("--mimiciii-source", type=Path, default=_resolve_mimic_dir(None, ("MIMICIII_SOURCE", "MIMIC3_DIR"), "mimic-iii-clinical-database-1.4"))
    parser.add_argument("--mimiciv-source", type=Path, default=_resolve_mimic_dir(None, ("MIMICIV_SOURCE", "MIMIC4_DIR"), "mimic-iv-3.1"))
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports" / "tables")
    parser.add_argument("--routes-mode", choices=("systemic", "iv"), default="systemic", help="Route rule (default: Section S1.5 systemic)")
    parser.add_argument("--no-rx-fallback", action="store_true", help="Disable prescriptions.csv.gz fallback for MIMIC-IV stays without eMAR")
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--inspect-emar-events", action="store_true", help="Stream MIMIC-IV eMAR only to log event_txt counts without writing CSVs")
    args = parser.parse_args()

    if not args.inspect_emar_events:
        c3_path = args.repo_root / "artifacts" / "phase5" / "d2c_v2" / "data" / "incident_sepsis_cohort.csv"
        out3_path = args.out_dir / "tri_onset_labels_mimiciii.csv"
        if c3_path.exists():
            extract_tri_onset_mimiciii(c3_path, args.mimiciii_source, out3_path, routes_mode=args.routes_mode, chunksize=args.chunksize)
        else:
            logger.warning("MIMIC-III cohort file not found: %s", c3_path)

    c4_path = args.repo_root / "artifacts" / "phase5_iv" / "d2c_v2" / "data" / "incident_sepsis_cohort_iv.csv"
    out4_path = args.out_dir / "tri_onset_labels_mimiciv.csv"
    if c4_path.exists():
        extract_tri_onset_mimiciv(
            c4_path,
            args.mimiciv_source,
            out4_path,
            routes_mode=args.routes_mode,
            allow_rx_fallback=not args.no_rx_fallback,
            chunksize=args.chunksize,
            inspect_only=args.inspect_emar_events,
        )
    else:
        logger.warning("MIMIC-IV cohort file not found: %s", c4_path)

    logger.info("Extraction complete!")


if __name__ == "__main__":
    main()
