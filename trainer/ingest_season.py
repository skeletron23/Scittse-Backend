"""Cloud-only FastF1 season ingestion job (2020-2026) -> GCS + BigQuery.

For each Grand Prix race (`R`) in a target season:
  1. Opens an isolated temporary FastF1 cache via `fastf1_temp_cache()` so raw
     `.ff1pkl` files are ALWAYS deleted immediately after the race finishes
     (even on crash/exception), keeping memory and GCS well inside free tiers.
  2. Exports a compact 5 Hz `.jsonl.gz` telemetry replay matching the exact
     `CompactReplaySource` contract -> `gs://<bucket>/replays/{year}_{slug}_r.jsonl.gz`.
  3. Extracts rich lap-level ML training rows (timing, Pirelli C1-C6 mapping,
     regulation era, TrackTemp/AirTemp/Humidity/Rainfall from `weather_data`,
     dirty-air gap proxy, telemetry aggregates, and field-shift `regime`), plus
     `pit_stops` and `weather_samples`.
  4. Uploads season Parquet files -> `gs://<bucket>/datasets/` and atomically
     replaces that season's rows in BigQuery (`scittse.race_laps`, `pit_stops`,
     `weather_samples`).
  5. Writes a per-season manifest shard (`replays/manifests/season_{year}.json`)
     so parallel season jobs never overwrite `replays/manifest.json`. Run
     `python -m trainer.rebuild_manifest` once jobs finish.

Usage:
    python -m trainer.ingest_season --year 2024 --upload-gcs --load-bq --skip-existing
    python -m trainer.ingest_season --year 2024 --track "British Grand Prix" --upload-gcs --load-bq
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trainer.cache_cleanup import fastf1_temp_cache
from trainer.pirelli_compounds import (
    estimate_fuel_burn_s_per_lap,
    get_circuit_profile,
    map_to_c_compound,
    slugify,
)

# Project root on sys.path so backend.sources helpers are importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _td_s(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    if hasattr(val, "total_seconds"):
        return float(val.total_seconds())
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_float(val, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (ValueError, TypeError):
        return default


def _safe_int(val, default: int | None = None) -> int | None:
    f = _safe_float(val, None)
    return int(round(f)) if f is not None else default


def _detect_lap_regime(
    compound: str | None,
    rainfall: bool,
    lap_time_s: float | None,
    dry_ref_s: float | None,
) -> str:
    comp = (compound or "").upper()
    if comp in ("INTERMEDIATE", "WET"):
        return "WET"
    if rainfall:
        return "CROSSOVER"
    if lap_time_s is not None and dry_ref_s is not None and dry_ref_s > 40.0:
        if lap_time_s > dry_ref_s * 1.09:
            return "CROSSOVER"
    return "DRY"


def _compute_dirty_air_gaps(laps_df: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Estimate gap_to_car_ahead_s at the start/finish crossing of each lap."""
    gaps: dict[tuple[int, int], float] = {}
    if laps_df.empty or "Time" not in laps_df.columns:
        return gaps
    work = laps_df[["DriverNumber", "LapNumber", "Time"]].copy()
    work["_end_s"] = work["Time"].dt.total_seconds()
    work = work.dropna(subset=["_end_s", "LapNumber", "DriverNumber"])
    for lap_num, grp in work.groupby("LapNumber"):
        ordered = grp.sort_values("_end_s")
        times = ordered["_end_s"].to_numpy()
        drivers = ordered["DriverNumber"].to_numpy()
        for i in range(1, len(drivers)):
            gap = float(times[i] - times[i - 1])
            if 0.0 <= gap <= 120.0:
                gaps[(int(drivers[i]), int(lap_num))] = round(gap, 3)
    return gaps


def _build_weather_df(session, session_id: str, year: int, track_name: str) -> pd.DataFrame:
    wdf = getattr(session, "weather_data", None)
    if wdf is None or wdf.empty:
        return pd.DataFrame()
    out = pd.DataFrame({
        "session_id": session_id,
        "year": int(year),
        "track_name": track_name,
        "session_time_s": wdf["Time"].dt.total_seconds().round(2),
        "air_temp_c": pd.to_numeric(wdf.get("AirTemp"), errors="coerce"),
        "track_temp_c": pd.to_numeric(wdf.get("TrackTemp"), errors="coerce"),
        "humidity_pct": pd.to_numeric(wdf.get("Humidity"), errors="coerce"),
        "pressure_mbar": pd.to_numeric(wdf.get("Pressure"), errors="coerce"),
        "wind_speed_ms": pd.to_numeric(wdf.get("WindSpeed"), errors="coerce"),
        "rainfall": wdf.get("Rainfall", False).fillna(False).astype(bool),
    }).dropna(subset=["session_time_s"]).sort_values("session_time_s")
    return out.reset_index(drop=True)


def _summarize_driver_telemetry(tel: pd.DataFrame, lap_starts: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Aggregate per-lap telemetry summaries for a single driver."""
    if tel.empty or lap_starts.empty:
        return {}
    t = tel.copy()
    if "SessionTime" not in t.columns:
        t["SessionTime"] = t["Time"]
    t["_s"] = t["SessionTime"].dt.total_seconds()
    t = t.dropna(subset=["_s"]).sort_values("_s")
    ls = lap_starts.dropna(subset=["_lap_start_s"]).sort_values("_lap_start_s")
    if ls.empty:
        return {}
    merged = pd.merge_asof(t, ls, left_on="_s", right_on="_lap_start_s", direction="backward")
    summaries: dict[int, dict[str, Any]] = {}
    for lap_num, grp in merged.groupby("_lap_number"):
        if grp.empty:
            continue
        spd = pd.to_numeric(grp.get("Speed"), errors="coerce").dropna()
        thr = pd.to_numeric(grp.get("Throttle"), errors="coerce").dropna()
        brk_raw = grp.get("Brake")
        brk = pd.to_numeric(brk_raw, errors="coerce").fillna(0) if brk_raw is not None else pd.Series(dtype=float)
        is_brk = brk > 0
        brk_events = int((is_brk & (~is_brk.shift(1, fill_value=False))).sum()) if not is_brk.empty else 0
        drs = pd.to_numeric(grp.get("DRS"), errors="coerce").fillna(0) if "DRS" in grp.columns else pd.Series(dtype=float)
        drs_pct = float((drs >= 10).mean()) if not drs.empty else 0.0
        peak_decel_g = 0.0
        if len(spd) >= 3:
            dt = grp["_s"].diff()
            ds = pd.to_numeric(grp.get("Speed"), errors="coerce").diff() / 3.6
            valid = (dt > 0.02) & (dt < 2.0) & ds.notna()
            if valid.any():
                g = (ds[valid] / dt[valid]) / 9.81
                peak_decel_g = float(max(0.0, -g.min()))
        summaries[int(lap_num)] = {
            "avg_speed_kmh": round(float(spd.mean()), 2) if not spd.empty else None,
            "max_speed_kmh": round(float(spd.max()), 2) if not spd.empty else None,
            "pct_full_throttle": round(float((thr >= 95).mean()), 4) if not thr.empty else None,
            "pct_braking": round(float(is_brk.mean()), 4) if not is_brk.empty else None,
            "brake_events": brk_events,
            "drs_active_pct": round(drs_pct, 4),
            "peak_brake_g": round(min(7.5, peak_decel_g), 3),
        }
    return summaries


def _export_compact_replay_from_session(
    year: int,
    track: str,
    target_hz: float,
    out_path: Path,
) -> dict[str, Any] | None:
    """Use existing FastF1ReplaySource (with active cache) to emit compact .jsonl.gz."""
    from backend.sources.fastf1_replay import FastF1ReplaySource

    src = FastF1ReplaySource(
        year=year,
        track=track,
        session_type="R",
        driver="all",
        emit_control=True,
        realtime=False,
    )
    min_dt = 1.0 / max(1.0, target_hz)
    last_ts: dict[int, float] = {}
    last_lap: dict[int, int] = {}
    last_pit: dict[int, bool] = {}
    session_meta = None
    frame_count = 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=6) as gz:
        for msg in src.frames():
            mtype = msg.get("type")
            if mtype == "session_init":
                session_meta = msg["session"]
                gz.write(json.dumps(msg, separators=(",", ":")) + "\n")
                continue
            if mtype in ("track_status", "lap_complete"):
                gz.write(json.dumps(msg, separators=(",", ":")) + "\n")
                continue
            if mtype == "telemetry":
                d = msg["driver"]
                ts = msg["timestamp"]
                lap = msg["lap"]
                in_pit = bool(msg.get("in_pit"))
                prev_t = last_ts.get(d)
                important_edge = (
                    prev_t is None or lap != last_lap.get(d) or in_pit != last_pit.get(d)
                )
                if not important_edge and (ts - prev_t) < min_dt:
                    continue
                last_ts[d] = ts
                last_lap[d] = lap
                last_pit[d] = in_pit
                gz.write(json.dumps(msg, separators=(",", ":")) + "\n")
                frame_count += 1

    if session_meta is None:
        out_path.unlink(missing_ok=True)
        return None

    return {
        "id": session_meta["id"],
        "file": out_path.name,
        "year": int(session_meta["year"]),
        "track": str(session_meta["track"]),
        "session": str(session_meta["session_type"]),
        "session_label": str(session_meta.get("session_name", "Race")),
        "total_laps": int(session_meta.get("total_laps", 0)),
        "drivers": session_meta.get("drivers", []),
        "frame_count": frame_count,
        "size_bytes": out_path.stat().st_size,
    }


def _extract_race_tables(
    session,
    year: int,
    round_number: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    """Extract (lap_rows, pit_stop_rows, weather_df) for a loaded FastF1 race session."""
    event_name = str(session.event.get("EventName", "Unknown Grand Prix"))
    session_id = f"{year}-{event_name}-R"
    profile = get_circuit_profile(year, event_name)
    total_laps = _safe_int(getattr(session, "total_laps", None), 0) or 0
    laps = session.laps.copy()
    if total_laps <= 0 and not laps.empty:
        total_laps = _safe_int(laps["LapNumber"].max(), 52) or 52

    fuel_rate = estimate_fuel_burn_s_per_lap(total_laps)
    weather_df = _build_weather_df(session, session_id, year, event_name)
    start_track_temp = (
        float(weather_df["track_temp_c"].dropna().iloc[0])
        if not weather_df.empty and not weather_df["track_temp_c"].dropna().empty
        else None
    )

    # Dry pace reference (10th percentile of clean slick laps) for crossover regime detection
    dry_mask = laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"]) & laps["PitInTime"].isna() & laps["PitOutTime"].isna()
    dry_times = laps.loc[dry_mask, "LapTime"].dt.total_seconds().dropna()
    dry_ref_s = float(np.percentile(dry_times, 10)) if len(dry_times) >= 10 else None

    # Merge weather onto laps via backward merge_asof on LapStartTime
    laps["_start_s"] = laps["LapStartTime"].dt.total_seconds()
    laps = laps.dropna(subset=["_start_s"]).sort_values("_start_s")
    if not weather_df.empty:
        w_cols = weather_df[
            ["session_time_s", "air_temp_c", "track_temp_c", "humidity_pct", "pressure_mbar", "wind_speed_ms", "rainfall"]
        ].sort_values("session_time_s")
        laps = pd.merge_asof(laps, w_cols, left_on="_start_s", right_on="session_time_s", direction="backward")
    else:
        for col in ("air_temp_c", "track_temp_c", "humidity_pct", "pressure_mbar", "wind_speed_ms"):
            laps[col] = np.nan
        laps["rainfall"] = False

    # Dirty air gaps per (driver_num, lap_num)
    gaps_map = _compute_dirty_air_gaps(laps)

    # Per-driver telemetry summaries + lap / pit-stop row construction
    lap_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []

    for dnum_raw in sorted(laps["DriverNumber"].dropna().unique()):
        dnum = int(dnum_raw)
        dlaps = laps[laps["DriverNumber"].astype(str) == str(dnum)].sort_values("LapNumber")
        if dlaps.empty:
            continue
        abbrev = str(dlaps["Driver"].iloc[0]) if "Driver" in dlaps.columns and pd.notna(dlaps["Driver"].iloc[0]) else str(dnum)
        team = str(dlaps["Team"].iloc[0]) if "Team" in dlaps.columns and pd.notna(dlaps["Team"].iloc[0]) else "Unknown"

        lap_starts = pd.DataFrame({
            "_lap_start_s": dlaps["_start_s"],
            "_lap_number": dlaps["LapNumber"].fillna(1).astype(int),
        })
        try:
            tel = dlaps.get_telemetry()
            tel_sum = _summarize_driver_telemetry(tel, lap_starts)
        except Exception:
            tel_sum = {}

        prev_comp: str | None = None
        prev_in_pit = False
        stint_idx = 1

        for _, row in dlaps.iterrows():
            lap_num = _safe_int(row.get("LapNumber"), 0) or 0
            if lap_num <= 0:
                continue
            lap_time_s = _td_s(row.get("LapTime"))
            comp = str(row.get("Compound")).upper() if pd.notna(row.get("Compound")) else None
            c_comp, c_ord = map_to_c_compound(year, event_name, comp)

            pit_in_s = _td_s(row.get("PitInTime"))
            pit_out_s = _td_s(row.get("PitOutTime"))
            in_pit = pit_in_s is not None
            is_out_lap = prev_in_pit or (pit_out_s is not None)

            raw_stint = _safe_int(row.get("Stint"), None)
            if prev_comp is not None and comp is not None and comp != prev_comp:
                stint_idx += 1
            stint_val = raw_stint if raw_stint is not None else stint_idx

            ts_raw = str(row.get("TrackStatus", "1")) if pd.notna(row.get("TrackStatus")) else "1"
            ts_primary = ts_raw.strip()[0] if ts_raw.strip() else "1"
            is_green = ts_primary == "1"

            rainfall = bool(row.get("rainfall")) if pd.notna(row.get("rainfall")) else False
            track_temp = _safe_float(row.get("track_temp_c"))
            tt_delta = (track_temp - start_track_temp) if (track_temp is not None and start_track_temp is not None) else None
            gap_ahead = gaps_map.get((dnum, lap_num))
            in_dirty_air = (gap_ahead is not None) and (gap_ahead < 1.5)
            ts_dict = tel_sum.get(lap_num, {})
            regime = _detect_lap_regime(comp, rainfall, lap_time_s, dry_ref_s)
            fuel_corr = (
                round(lap_time_s - fuel_rate * max(0, total_laps - lap_num), 4)
                if lap_time_s is not None
                else None
            )

            lap_rows.append({
                "session_id": session_id,
                "year": int(year),
                "round_number": int(round_number),
                "track_name": event_name,
                "track_id": profile.key,
                "reg_era": profile.reg_era,
                "total_laps": int(total_laps),
                "driver": dnum,
                "abbreviation": abbrev,
                "team": team,
                "lap": lap_num,
                "lap_pct_race": round(float(lap_num) / float(max(1, total_laps)), 4),
                "lap_time_s": round(lap_time_s, 4) if lap_time_s is not None else None,
                "fuel_corrected_s": fuel_corr,
                "fuel_burn_rate_s": fuel_rate,
                "s1_s": round(_td_s(row.get("Sector1Time")), 4) if _td_s(row.get("Sector1Time")) is not None else None,
                "s2_s": round(_td_s(row.get("Sector2Time")), 4) if _td_s(row.get("Sector2Time")) is not None else None,
                "s3_s": round(_td_s(row.get("Sector3Time")), 4) if _td_s(row.get("Sector3Time")) is not None else None,
                "position": _safe_int(row.get("Position")),
                "compound": comp,
                "c_compound": c_comp,
                "c_hardness": c_ord,
                "tyre_life": _safe_int(row.get("TyreLife")),
                "fresh_tyre": bool(row.get("FreshTyre")) if pd.notna(row.get("FreshTyre")) else None,
                "stint": int(stint_val),
                "in_pit": in_pit,
                "is_out_lap": is_out_lap,
                "is_pb": bool(row.get("IsPersonalBest")) if pd.notna(row.get("IsPersonalBest")) else False,
                "is_accurate": bool(row.get("IsAccurate")) if pd.notna(row.get("IsAccurate")) else True,
                "track_status_raw": ts_raw,
                "track_status_primary": ts_primary,
                "is_green_flag": is_green,
                "regime": regime,
                "track_abrasiveness_prior": profile.abrasiveness,
                "pit_loss_prior_s": profile.pit_loss_s,
                "track_temp_c": track_temp,
                "air_temp_c": _safe_float(row.get("air_temp_c")),
                "humidity_pct": _safe_float(row.get("humidity_pct")),
                "pressure_mbar": _safe_float(row.get("pressure_mbar")),
                "wind_speed_ms": _safe_float(row.get("wind_speed_ms")),
                "track_temp_delta_c": round(tt_delta, 3) if tt_delta is not None else None,
                "rainfall": rainfall,
                "gap_to_car_ahead_s": gap_ahead,
                "in_dirty_air": in_dirty_air,
                "avg_speed_kmh": ts_dict.get("avg_speed_kmh"),
                "max_speed_kmh": ts_dict.get("max_speed_kmh"),
                "pct_full_throttle": ts_dict.get("pct_full_throttle"),
                "pct_braking": ts_dict.get("pct_braking"),
                "brake_events": ts_dict.get("brake_events"),
                "drs_active_pct": ts_dict.get("drs_active_pct"),
                "peak_brake_g": ts_dict.get("peak_brake_g"),
                "lap_start_s": round(float(row["_start_s"]), 3),
            })

            if in_pit:
                pit_rows.append({
                    "session_id": session_id,
                    "year": int(year),
                    "track_name": event_name,
                    "driver": dnum,
                    "abbreviation": abbrev,
                    "lap": lap_num,
                    "in_compound": comp,
                    "in_c_compound": c_comp,
                    "tyre_life_at_pit": _safe_int(row.get("TyreLife")),
                    "track_status_primary": ts_primary,
                    "pit_in_time_s": round(pit_in_s, 3),
                    "in_lap_time_s": round(lap_time_s, 3) if lap_time_s is not None else None,
                    "out_compound": None,
                    "out_c_compound": None,
                    "pit_loss_est_s": profile.pit_loss_s,
                })
            elif prev_in_pit and pit_rows and pit_rows[-1]["driver"] == dnum and pit_rows[-1]["session_id"] == session_id:
                pit_rows[-1]["out_compound"] = comp
                pit_rows[-1]["out_c_compound"] = c_comp

            prev_comp = comp or prev_comp
            prev_in_pit = in_pit

    return lap_rows, pit_rows, weather_df


def _upload_file_to_gcs(bucket_name: str, local_path: Path, blob_name: str) -> str:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(str(local_path))
    return f"gs://{bucket_name}/{blob_name}"


def _gcs_blob_exists(bucket_name: str, blob_name: str) -> bool:
    from google.cloud import storage

    client = storage.Client()
    return client.bucket(bucket_name).blob(blob_name).exists()


def _load_parquet_to_bigquery(
    project_id: str,
    dataset_id: str,
    table_name: str,
    parquet_path: Path,
    year: int,
    cluster_fields: list[str] | None = None,
) -> int:
    """Idempotently replace one season's rows in BigQuery from a Parquet file."""
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    table_ref = f"{project_id}.{dataset_id}.{table_name}"

    # Check if table exists; if so, delete existing rows for this year for idempotency
    table_exists = False
    try:
        client.get_table(table_ref)
        table_exists = True
    except Exception:
        table_exists = False

    if table_exists:
        del_job = client.query(f"DELETE FROM `{table_ref}` WHERE year = {int(year)}")
        del_job.result()

    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND if table_exists else bigquery.WriteDisposition.WRITE_TRUNCATE,
        schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION] if table_exists else None,
        range_partitioning=bigquery.RangePartitioning(
            field="year",
            range_=bigquery.PartitionRange(start=2020, end=2031, interval=1),
        ) if not table_exists else None,
        clustering_fields=cluster_fields if (not table_exists and cluster_fields) else None,
    )

    with parquet_path.open("rb") as fh:
        load_job = client.load_table_from_file(fh, table_ref, job_config=job_config)
    load_job.result()
    return int(load_job.output_rows or 0)


def ingest_season(
    year: int,
    track_filter: str | None = None,
    target_hz: float = 5.0,
    bucket_name: str = "scittse-backend-replays",
    project_id: str = "scittse-backend",
    bq_dataset: str = "scittse",
    upload_gcs: bool = True,
    load_bq: bool = True,
    skip_existing: bool = True,
    temp_base: str | None = None,
) -> dict[str, Any]:
    import fastf1

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    events = []
    for _, row in schedule.iterrows():
        rnd = _safe_int(row.get("RoundNumber"), 0) or 0
        if rnd <= 0:
            continue
        name = str(row.get("EventName", "")).strip()
        if track_filter and track_filter.strip().lower() not in name.lower():
            continue
        events.append((rnd, name))

    if not events:
        print(f"[WARN] No events matched year={year}, track_filter={track_filter!r}")
        return {"year": year, "races_ok": 0, "races_failed": 0, "manifest_entries": []}

    print(f"=== Ingesting {year} F1 Season: {len(events)} race(s) ===")
    all_laps: list[dict[str, Any]] = []
    all_pits: list[dict[str, Any]] = []
    all_weather: list[pd.DataFrame] = []
    manifest_entries: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    skipped = 0

    for rnd, event_name in events:
        slug = slugify(event_name)
        replay_filename = f"{year}_{slug}_r.jsonl.gz"
        gcs_replay_blob = f"replays/{replay_filename}"

        # Skip only when NOT extracting full-season ML tables (or when track_filter is used)
        replay_exists = False
        if upload_gcs and skip_existing:
            replay_exists = _gcs_blob_exists(bucket_name, gcs_replay_blob)

        print(f"\n[{year} R{rnd:02d}] {event_name} (replay_exists={replay_exists})")
        try:
            # Isolated temp cache per race: ALWAYS purged on exit, even on crash!
            with fastf1_temp_cache(base_dir=temp_base, enable_fastf1=True, verbose=True) as cache_dir:
                os.environ["FASTF1_CACHE_DIR"] = str(cache_dir)
                session = fastf1.get_session(year, event_name, "R")
                session.load(laps=True, telemetry=True, weather=True, messages=False)

                # 1. Extract ML tables (laps, pit stops, weather)
                lap_rows, pit_rows, wdf = _extract_race_tables(session, year, rnd)
                all_laps.extend(lap_rows)
                all_pits.extend(pit_rows)
                if not wdf.empty:
                    all_weather.append(wdf)
                print(f"  -> ML rows: {len(lap_rows)} laps, {len(pit_rows)} pits, {len(wdf)} weather")

                # 2. Export compact 5 Hz replay .jsonl.gz if needed
                if upload_gcs and not replay_exists:
                    with tempfile.TemporaryDirectory(prefix="scittse_rep_") as rep_dir:
                        rep_path = Path(rep_dir) / replay_filename
                        entry = _export_compact_replay_from_session(year, event_name, target_hz, rep_path)
                        if entry is not None:
                            uri = _upload_file_to_gcs(bucket_name, rep_path, gcs_replay_blob)
                            manifest_entries.append(entry)
                            print(
                                f"  -> Uploaded replay: {uri} "
                                f"({entry['size_bytes'] / (1024 * 1024):.2f} MB, {entry['frame_count']:,} frames)"
                            )
                elif replay_exists:
                    skipped += 1
                    print(f"  -> Replay already in GCS, kept existing: {gcs_replay_blob}")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  [ERROR] Failed {year} {event_name}: {err_msg}", file=sys.stderr)
            traceback.print_exc()
            failed.append({"year": str(year), "track": event_name, "error": err_msg})

    # Write season Parquet datasets & load into BigQuery
    with tempfile.TemporaryDirectory(prefix="scittse_ds_") as ds_dir:
        ds_path = Path(ds_dir)

        if all_laps:
            laps_pq = ds_path / f"laps_{year}.parquet"
            pd.DataFrame(all_laps).to_parquet(laps_pq, index=False)
            if upload_gcs:
                suffix = f"_{slugify(track_filter)}" if track_filter else ""
                uri = _upload_file_to_gcs(bucket_name, laps_pq, f"datasets/laps_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri} ({laps_pq.stat().st_size / (1024 * 1024):.2f} MB)")
            if load_bq and not track_filter:
                nrows = _load_parquet_to_bigquery(
                    project_id, bq_dataset, "race_laps", laps_pq, year, ["track_name", "compound"]
                )
                print(f"[BQ] Loaded {nrows:,} rows into {project_id}.{bq_dataset}.race_laps (year={year})")

        if all_pits:
            pits_pq = ds_path / f"pit_stops_{year}.parquet"
            pd.DataFrame(all_pits).to_parquet(pits_pq, index=False)
            if upload_gcs:
                suffix = f"_{slugify(track_filter)}" if track_filter else ""
                uri = _upload_file_to_gcs(bucket_name, pits_pq, f"datasets/pit_stops_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri}")
            if load_bq and not track_filter:
                nrows = _load_parquet_to_bigquery(
                    project_id, bq_dataset, "pit_stops", pits_pq, year, ["track_name"]
                )
                print(f"[BQ] Loaded {nrows:,} rows into {project_id}.{bq_dataset}.pit_stops (year={year})")

        if all_weather:
            weather_pq = ds_path / f"weather_{year}.parquet"
            pd.concat(all_weather, ignore_index=True).to_parquet(weather_pq, index=False)
            if upload_gcs:
                suffix = f"_{slugify(track_filter)}" if track_filter else ""
                uri = _upload_file_to_gcs(bucket_name, weather_pq, f"datasets/weather_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri}")
            if load_bq and not track_filter:
                nrows = _load_parquet_to_bigquery(
                    project_id, bq_dataset, "weather_samples", weather_pq, year, ["track_name"]
                )
                print(f"[BQ] Loaded {nrows:,} rows into {project_id}.{bq_dataset}.weather_samples (year={year})")

        # Save per-season manifest shard to avoid parallel overwrite races
        if upload_gcs and manifest_entries:
            shard_name = f"season_{year}_{slugify(track_filter)}.json" if track_filter else f"season_{year}.json"
            shard_path = ds_path / shard_name
            shard_path.write_text(json.dumps({"sessions": manifest_entries}, indent=2), encoding="utf-8")
            uri = _upload_file_to_gcs(bucket_name, shard_path, f"replays/manifests/{shard_name}")
            print(f"[GCS] Wrote manifest shard: {uri} ({len(manifest_entries)} new session(s))")

    summary = {
        "year": year,
        "races_total": len(events),
        "races_replays_uploaded": len(manifest_entries),
        "races_replays_skipped": skipped,
        "races_failed": len(failed),
        "laps_extracted": len(all_laps),
        "pits_extracted": len(all_pits),
        "failed": failed,
    }
    print(f"\n[SUMMARY] {json.dumps(summary, indent=2)}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest one F1 season (FastF1) into GCS & BigQuery.")
    parser.add_argument("--year", type=int, required=True, help="Season year (2020-2026).")
    parser.add_argument("--track", type=str, default=None, help="Optional single-event filter (smoke test).")
    parser.add_argument("--hz", type=float, default=5.0, help="Compact replay sample rate (default 5 Hz).")
    parser.add_argument("--bucket", type=str, default=os.getenv("REPLAYS_GCS_BUCKET", "scittse-backend-replays"))
    parser.add_argument("--project", type=str, default=os.getenv("GCP_PROJECT_ID", "scittse-backend"))
    parser.add_argument("--dataset", type=str, default=os.getenv("BIGQUERY_DATASET", "scittse"))
    parser.add_argument("--no-gcs", action="store_true", help="Skip GCS uploads.")
    parser.add_argument("--no-bq", action="store_true", help="Skip BigQuery loads.")
    parser.add_argument("--overwrite-replays", action="store_true", help="Re-export replays even if already in GCS.")
    args = parser.parse_args(argv)

    summary = ingest_season(
        year=args.year,
        track_filter=args.track,
        target_hz=args.hz,
        bucket_name=args.bucket,
        project_id=args.project,
        bq_dataset=args.dataset,
        upload_gcs=not args.no_gcs,
        load_bq=not args.no_bq,
        skip_existing=not args.overwrite_replays,
        temp_base=os.getenv("FASTF1_TEMP_BASE", "/tmp"),
    )
    return 1 if summary["races_total"] > 0 and summary["laps_extracted"] == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
