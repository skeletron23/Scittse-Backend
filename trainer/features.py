"""Physics-informed feature engineering for F1 tyre degradation (Phase 2).

Fixes the legacy model bug (which predicted raw lap time and memorized circuit
lengths, yielding negative per-circuit R^2 on 22/23 tracks) by decomposing:
  lap_time = base_pace + fuel_penalty(lap) + track_evolution + tyre_deg + traffic + noise

Produces strictly causal features for:
  - Model A (structural): monotonic wear curve + P10/P50/P90 uncertainty
  - Model B (live):       lag-1/2 stint state, slope, 2nd-derivative accel & speed traps
  - Cliff classifier:     binary warning label for >= +0.45s jump in next 1-2 laps
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

STRUCTURAL_FEATURES = [
    "c_hardness",
    "rel_compound_ord",
    "is_soft",
    "is_medium",
    "is_hard",
    "tyre_life",
    "tyre_life_sq",
    "tyre_life_log",
    "stint",
    "fresh_tyre_num",
    "era_2026",
    "track_abrasiveness_prior",
    "track_temp_c",
    "air_temp_c",
    "humidity_pct",
    "track_temp_delta_c",
    "lap_pct_race",
]

# Non-decreasing constraints (+1) on tyre age features for structural XGBoost
STRUCTURAL_MONOTONE_CONSTRAINTS = tuple(
    1 if f in ("tyre_life", "tyre_life_sq", "tyre_life_log") else 0
    for f in STRUCTURAL_FEATURES
)

LIVE_FEATURES = STRUCTURAL_FEATURES + [
    "prev_deg_s",
    "prev_deg_s_lag2",
    "rolling_mean_3l",
    "rolling_slope_3l",
    "rolling_accel_3l",
    "i1_speed_ratio",
    "i2_speed_ratio",
    "st_speed_ratio",
]

COMPOUND_TO_ORD = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0}


def build_training_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter raw race_laps into clean dry green-flag laps with causal deg targets."""
    if raw_df.empty:
        return pd.DataFrame(), {}

    df = raw_df.copy()
    stats_in = {
        "raw_rows": int(len(df)),
        "raw_races": int(df["session_id"].nunique()) if "session_id" in df.columns else 0,
    }

    # Normalize booleans / numerics safely
    for col in ("in_pit", "is_out_lap", "is_green_flag", "in_dirty_air", "fresh_tyre"):
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool)
        else:
            df[col] = False

    df["compound"] = df["compound"].astype(str).str.upper()
    df["lap_time_s"] = pd.to_numeric(df["lap_time_s"], errors="coerce")
    df["fuel_corrected_s"] = pd.to_numeric(df.get("fuel_corrected_s"), errors="coerce")
    df["tyre_life"] = pd.to_numeric(df["tyre_life"], errors="coerce")
    df["stint"] = pd.to_numeric(df.get("stint", 1), errors="coerce").fillna(1.0)
    df["lap"] = pd.to_numeric(df["lap"], errors="coerce")
    df["total_laps"] = pd.to_numeric(df.get("total_laps", 55), errors="coerce").fillna(55.0)
    df["c_hardness"] = pd.to_numeric(df.get("c_hardness", 3), errors="coerce").fillna(3.0)

    # Clean green-flag, clear-air dry laps only
    clean = df[
        (df["compound"].isin(["SOFT", "MEDIUM", "HARD"]))
        & (df["regime"].fillna("DRY").astype(str).str.upper() == "DRY")
        & (df["lap"] >= 2)
        & (~df["in_pit"])
        & (~df["is_out_lap"])
        & (df["is_green_flag"])
        & (~df["in_dirty_air"])
        & (df["lap_time_s"].between(45.0, 180.0))
        & (df["tyre_life"].between(1.0, 70.0))
    ].copy()

    if clean.empty:
        return pd.DataFrame(), stats_in

    # Ensure fuel_corrected_s is populated
    miss_fc = clean["fuel_corrected_s"].isna()
    if miss_fc.any():
        fb = pd.to_numeric(clean.get("fuel_burn_rate_s", 0.038), errors="coerce").fillna(0.038)
        clean.loc[miss_fc, "fuel_corrected_s"] = clean.loc[miss_fc, "lap_time_s"] - fb[miss_fc] * (
            clean.loc[miss_fc, "total_laps"] - clean.loc[miss_fc, "lap"]
        ).clip(lower=0.0)

    # Remove extreme outliers per (session_id, compound) using IQR fences
    keep_idx = []
    for _, grp in clean.groupby(["session_id", "compound"]):
        if len(grp) < 5:
            keep_idx.append(grp.index)
            continue
        q1 = grp["fuel_corrected_s"].quantile(0.25)
        q3 = grp["fuel_corrected_s"].quantile(0.75)
        med = grp["fuel_corrected_s"].median()
        iqr = max(0.4, q3 - q1)
        upper = min(med * 1.10, q3 + 2.2 * iqr)
        lower = max(med * 0.90, q1 - 2.2 * iqr)
        keep_idx.append(grp[(grp["fuel_corrected_s"] >= lower) & (grp["fuel_corrected_s"] <= upper)].index)
    clean = clean.loc[np.concatenate(keep_idx)].copy() if keep_idx else pd.DataFrame()

    if clean.empty:
        return pd.DataFrame(), stats_in

    # Normalize speed traps per session (handles fast vs slow circuits cleanly)
    for col, ratio_col in (
        ("i1_speed_kmh", "i1_speed_ratio"),
        ("i2_speed_kmh", "i2_speed_ratio"),
        ("st_speed_kmh", "st_speed_ratio"),
    ):
        if col in clean.columns:
            vals = pd.to_numeric(clean[col], errors="coerce")
            ref = vals.groupby(clean["session_id"]).transform(lambda s: s.quantile(0.90) if s.notna().sum() >= 5 else 300.0)
            clean[ratio_col] = (vals / ref.replace(0, np.nan)).fillna(1.0).clip(0.5, 1.15)
        else:
            clean[ratio_col] = 1.0

    # Mild linear track-evolution reference per session (approx grip improvement over race)
    # Computed using early/mid stint fresh-tyre laps (tyre_life <= 6) when enough exist
    session_evo_slope: dict[str, float] = {}
    for sid, sgrp in clean.groupby("session_id"):
        fresh = sgrp[sgrp["tyre_life"] <= 6]
        if len(fresh) >= 15 and fresh["lap"].nunique() >= 4:
            x = fresh["lap"].to_numpy(dtype=float)
            y = fresh["fuel_corrected_s"].to_numpy(dtype=float)
            slope = float(np.polyfit(x, y, 1)[0])
            # Clamp to plausible physical rubbering-in range [-0.06, +0.02] s/lap
            session_evo_slope[str(sid)] = max(-0.06, min(0.02, slope))
        else:
            session_evo_slope[str(sid)] = -0.012

    clean["evo_slope_s_per_lap"] = clean["session_id"].astype(str).map(session_evo_slope).fillna(-0.012)
    clean["evolution_adj_s"] = clean["fuel_corrected_s"] - clean["evo_slope_s_per_lap"] * (clean["lap"] - 2.0).clip(lower=0.0)

    # Compound pace offsets per session (fresh pace relative to SOFT / fastest compound)
    race_best: dict[str, float] = clean.groupby("session_id")["evolution_adj_s"].quantile(0.05).to_dict()
    comp_offsets_raw: dict[str, list[float]] = {"SOFT": [], "MEDIUM": [], "HARD": []}

    # Causal stint baseline + lag/slope/accel + cliff label
    clean.sort_values(["session_id", "driver", "stint", "lap"], inplace=True)
    stint_frames = []
    for (sid, drv, st), grp in clean.groupby(["session_id", "driver", "stint"]):
        if len(grp) < 4:
            continue
        grp = grp.sort_values("lap").copy()
        first_k = min(3, len(grp))
        stint_base = float(grp["evolution_adj_s"].iloc[:first_k].median())
        grp["stint_id"] = f"{sid}_{int(drv)}_{int(st)}"
        grp["stint_base_s"] = stint_base
        # TRUE tyre degradation target (delta vs. fresh-tyre stint pace!)
        grp["deg_penalty_s"] = (grp["evolution_adj_s"] - stint_base).clip(-2.0, 6.0)

        # Strictly causal lags within the same stint
        grp["prev_deg_s"] = grp["deg_penalty_s"].shift(1).fillna(0.0)
        grp["prev_deg_s_lag2"] = grp["deg_penalty_s"].shift(2).fillna(grp["prev_deg_s"])
        grp["rolling_mean_3l"] = grp["deg_penalty_s"].shift(1).rolling(3, min_periods=1).mean().fillna(0.0)
        grp["rolling_slope_3l"] = (grp["prev_deg_s"] - grp["prev_deg_s_lag2"]).clip(-1.5, 1.5)
        prev_slope = grp["rolling_slope_3l"].shift(1).fillna(0.0)
        grp["rolling_accel_3l"] = (grp["rolling_slope_3l"] - prev_slope).clip(-1.5, 1.5)

        # Future cliff label (strictly target — NEVER used as a feature!)
        next1 = grp["deg_penalty_s"].shift(-1)
        next2 = grp["deg_penalty_s"].shift(-2)
        future_max = pd.concat([next1, next2], axis=1).max(axis=1)
        grp["is_cliff_next"] = (
            ((future_max - grp["deg_penalty_s"]) >= 0.45) & (future_max >= 1.1)
        ).fillna(False).astype(int)

        comp = str(grp["compound"].iloc[0])
        if comp in comp_offsets_raw and sid in race_best:
            comp_offsets_raw[comp].append(float(grp["evolution_adj_s"].iloc[:first_k].min()) - float(race_best[sid]))

        stint_frames.append(grp)

    if not stint_frames:
        return pd.DataFrame(), stats_in

    out = pd.concat(stint_frames, ignore_index=True)

    # Numeric feature engineering & safe imputation
    out["rel_compound_ord"] = out["compound"].map(COMPOUND_TO_ORD).fillna(1.0)
    out["is_soft"] = (out["compound"] == "SOFT").astype(float)
    out["is_medium"] = (out["compound"] == "MEDIUM").astype(float)
    out["is_hard"] = (out["compound"] == "HARD").astype(float)
    out["tyre_life_sq"] = (out["tyre_life"] ** 2) / 100.0
    out["tyre_life_log"] = np.log1p(out["tyre_life"])
    out["fresh_tyre_num"] = out["fresh_tyre"].astype(float)
    out["era_2026"] = (out["reg_era"].astype(str) == "ACTIVE_AERO_2026").astype(float)
    out["track_abrasiveness_prior"] = pd.to_numeric(out.get("track_abrasiveness_prior", 1.0), errors="coerce").fillna(1.0)
    out["lap_pct_race"] = (out["lap"] / out["total_laps"].clip(lower=1.0)).clip(0.0, 1.0)

    for col, fallback in (
        ("track_temp_c", 32.0),
        ("air_temp_c", 23.0),
        ("humidity_pct", 50.0),
        ("track_temp_delta_c", 0.0),
    ):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(fallback)
        else:
            out[col] = fallback

    # Relative compound offsets (SOFT = 0.0)
    meds = {c: float(np.median(v)) for c, v in comp_offsets_raw.items() if v}
    soft_ref = meds.get("SOFT", 0.0)
    offsets = {
        "SOFT": 0.0,
        "MEDIUM": round(max(0.15, meds.get("MEDIUM", soft_ref + 0.55) - soft_ref), 3),
        "HARD": round(max(0.45, meds.get("HARD", soft_ref + 1.15) - soft_ref), 3),
    }

    # Empirical quadratic curves per compound (useful sanity reference & fallback)
    emp_curves: dict[str, dict[str, Any]] = {}
    for comp in ("SOFT", "MEDIUM", "HARD"):
        sub = out[out["compound"] == comp]
        if len(sub) >= 30:
            x = sub["tyre_life"].to_numpy(dtype=float)
            y = sub["deg_penalty_s"].to_numpy(dtype=float)
            lin = np.polyfit(x, y, 1)
            quad = np.polyfit(x, y, 2)
            emp_curves[comp] = {
                "samples": int(len(sub)),
                "linear_s_per_lap": round(float(max(0.01, lin[0])), 4),
                "quad_a": round(float(quad[0]), 5),
                "quad_b": round(float(quad[1]), 4),
                "quad_c": round(float(quad[2]), 4),
                "median_stint_max_life": int(sub.groupby("stint_id")["tyre_life"].max().median()),
            }

    stats = {
        **stats_in,
        "clean_rows": int(len(out)),
        "clean_races": int(out["session_id"].nunique()),
        "clean_stints": int(out["stint_id"].nunique()),
        "cliff_positive_rate": round(float(out["is_cliff_next"].mean()), 4),
        "years_present": sorted(int(y) for y in out["year"].dropna().unique().tolist()),
        "compound_counts": {k: int(v) for k, v in out["compound"].value_counts().to_dict().items()},
        "compound_pace_offsets_s": offsets,
        "empirical_curves": emp_curves,
    }
    return out, stats
