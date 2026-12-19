"""Zero-auth OpenF1 historical race ingestion (2023-2026) -> GCS + BigQuery.

Replaces unauthenticated FastF1 cloud downloads (which F1 gated behind F1TV
login credentials) using OpenF1's free historical REST API (`api.openf1.org/v1`)
covering 2023-2026 (~96 race sessions). Discards 2020-2021 seasons and requires
zero API keys or F1TV credentials.

Per season, extracts:
  1. `race_laps`     (timing, sectors, Pirelli C1-C6, TyreLife, FreshTyre, Stint,
                      weather merge, real gap/dirty-air flags, SC/VSC/Yellow/Red
                      status from race_control, regime DRY/CROSSOVER/WET).
  2. `pit_stops`     (pit lap, lane_duration, stop_duration, in/out compound).
  3. `weather_samples` (track_temp_c, air_temp_c, humidity, pressure, wind, rainfall).

Uploads Parquet datasets to `gs://<bucket>/datasets/` and idempotently replaces
that season's rows in BigQuery (`scittse.race_laps`, `pit_stops`, `weather_samples`).

Usage:
    python -m trainer.ingest_openf1_season --year 2024
    python -m trainer.ingest_openf1_season --year 2024 --location Sakhir --no-bq
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trainer.pirelli_compounds import (
    estimate_fuel_burn_s_per_lap,
    get_circuit_profile,
    map_to_c_compound,
    slugify,
)

OPENF1_BASE = "https://api.openf1.org/v1"
USER_AGENT = "scittse-backend/1.0"


def _parse_iso_ts(val: str | None) -> float | None:
    if not val or not isinstance(val, str):
        return None
    try:
        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return None


def _safe_float(val, default: float | None = None) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return default


def _safe_int(val, default: int | None = None) -> int | None:
    f = _safe_float(val, None)
    return int(round(f)) if f is not None else default


def _fetch_json(endpoint: str, params: dict[str, Any], retries: int = 6, timeout: int = 30) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(params)
    url = f"{OPENF1_BASE}/{endpoint}?{query}"
    delay = 1.5
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                data = json.loads(raw)
                return data if isinstance(data, list) else []
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay = min(20.0, delay * 2.0)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(20.0, delay * 2.0)
                continue
            raise
    return []


def _normalize_event_name(session: dict[str, Any]) -> str:
    country = str(session.get("country_name") or "").strip()
    location = str(session.get("location") or "").strip()
    circuit = str(session.get("circuit_short_name") or "").strip()
    # Map common OpenF1 location/country names to F1 GP naming used by pirelli_compounds
    loc_low = location.lower()
    mapping = {
        "sakhir": "Bahrain Grand Prix",
        "jeddah": "Saudi Arabian Grand Prix",
        "melbourne": "Australian Grand Prix",
        "suzuka": "Japanese Grand Prix",
        "shanghai": "Chinese Grand Prix",
        "miami": "Miami Grand Prix",
        "imola": "Emilia Romagna Grand Prix",
        "monaco": "Monaco Grand Prix",
        "montreal": "Canadian Grand Prix",
        "montréal": "Canadian Grand Prix",
        "barcelona": "Spanish Grand Prix",
        "spielberg": "Austrian Grand Prix",
        "silverstone": "British Grand Prix",
        "budapest": "Hungarian Grand Prix",
        "spa-francorchamps": "Belgian Grand Prix",
        "zandvoort": "Dutch Grand Prix",
        "monza": "Italian Grand Prix",
        "baku": "Azerbaijan Grand Prix",
        "marina bay": "Singapore Grand Prix",
        "austin": "United States Grand Prix",
        "mexico city": "Mexico City Grand Prix",
        "são paulo": "Sao Paulo Grand Prix",
        "sao paulo": "Sao Paulo Grand Prix",
        "las vegas": "Las Vegas Grand Prix",
        "lusail": "Qatar Grand Prix",
        "yas island": "Abu Dhabi Grand Prix",
        "madrid": "Madrid Grand Prix",
    }
    if loc_low in mapping:
        return mapping[loc_low]
    base = country or location or circuit or "Unknown"
    return f"{base} Grand Prix" if "grand prix" not in base.lower() else base


def _build_track_status_timeline(race_control: list[dict[str, Any]]) -> tuple[list[float], list[str]]:
    """Convert OpenF1 race_control messages into sorted (timestamp_s, primary_code) arrays."""
    events: list[tuple[float, str]] = []
    for msg in race_control:
        ts = _parse_iso_ts(msg.get("date"))
        if ts is None:
            continue
        cat = str(msg.get("category") or "").upper()
        flag = str(msg.get("flag") or "").upper()
        text = str(msg.get("message") or "").upper()
        code: str | None = None
        if cat == "SAFETYCAR" or "SAFETY CAR" in text:
            if "VIRTUAL" in text or "VSC" in text:
                code = "7" if "ENDING" in text else "6"
            elif "IN THIS LAP" in text or "CLEAR" in text or "ENDING" in text:
                code = "1"
            elif "DEPLOYED" in text:
                code = "4"
        elif flag == "RED":
            code = "5"
        elif flag in ("YELLOW", "DOUBLE YELLOW"):
            code = "2"
        elif flag in ("GREEN", "CLEAR") or "TRACK CLEAR" in text:
            code = "1"
        if code is not None:
            events.append((ts, code))
    events.sort(key=lambda x: x[0])
    return [e[0] for e in events], [e[1] for e in events]


def _lookup_status(ts: float | None, rc_times: list[float], rc_codes: list[str]) -> str:
    if ts is None or not rc_times:
        return "1"
    idx = bisect.bisect_right(rc_times, ts) - 1
    return rc_codes[idx] if idx >= 0 else "1"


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


def _extract_openf1_race(
    session: dict[str, Any],
    year: int,
    round_number: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    sk = int(session["session_key"])
    event_name = _normalize_event_name(session)
    session_id = f"{year}-{event_name}-R"
    profile = get_circuit_profile(year, event_name)

    drivers_raw = _fetch_json("drivers", {"session_key": sk})
    time.sleep(0.35)
    laps_raw = _fetch_json("laps", {"session_key": sk})
    time.sleep(0.35)
    stints_raw = _fetch_json("stints", {"session_key": sk})
    time.sleep(0.35)
    pit_raw = _fetch_json("pit", {"session_key": sk})
    time.sleep(0.35)
    weather_raw = _fetch_json("weather", {"session_key": sk})
    time.sleep(0.35)
    rc_raw = _fetch_json("race_control", {"session_key": sk})

    if not laps_raw:
        return [], [], pd.DataFrame()

    # Driver metadata map
    drv_map: dict[int, dict[str, str]] = {}
    for d in drivers_raw:
        dnum = _safe_int(d.get("driver_number"))
        if dnum is None:
            continue
        drv_map[dnum] = {
            "abbreviation": str(d.get("name_acronym") or dnum),
            "team": str(d.get("team_name") or "Unknown"),
        }

    # Stint lookup: per driver, list of stint dicts
    stints_by_drv: dict[int, list[dict[str, Any]]] = {}
    for s in stints_raw:
        dnum = _safe_int(s.get("driver_number"))
        if dnum is None:
            continue
        stints_by_drv.setdefault(dnum, []).append(s)
    for lst in stints_by_drv.values():
        lst.sort(key=lambda x: _safe_int(x.get("lap_start"), 0) or 0)

    def _find_stint(dnum: int, lap_num: int) -> tuple[int, str | None, int | None, bool | None]:
        for st in stints_by_drv.get(dnum, []):
            ls = _safe_int(st.get("lap_start"), 1) or 1
            le = _safe_int(st.get("lap_end"), 999) or 999
            if ls <= lap_num <= le:
                snum = _safe_int(st.get("stint_number"), 1) or 1
                comp = str(st.get("compound")).upper() if st.get("compound") else None
                age_start = _safe_int(st.get("tyre_age_at_start"), 0) or 0
                tyre_life = age_start + (lap_num - ls) + 1
                fresh = age_start == 0
                return snum, comp, tyre_life, fresh
        return 1, None, None, None

    # Pit map: (driver, lap) -> pit record
    pit_map: dict[tuple[int, int], dict[str, Any]] = {}
    for p in pit_raw:
        dnum = _safe_int(p.get("driver_number"))
        lnum = _safe_int(p.get("lap_number"))
        if dnum is not None and lnum is not None:
            pit_map[(dnum, lnum)] = p

    # Weather timeline
    w_rows: list[dict[str, Any]] = []
    t0_ts: float | None = None
    for w in weather_raw:
        ts = _parse_iso_ts(w.get("date"))
        if ts is None:
            continue
        if t0_ts is None or ts < t0_ts:
            t0_ts = ts
        w_rows.append({
            "_ts": ts,
            "air_temp_c": _safe_float(w.get("air_temperature")),
            "track_temp_c": _safe_float(w.get("track_temperature")),
            "humidity_pct": _safe_float(w.get("humidity")),
            "pressure_mbar": _safe_float(w.get("pressure")),
            "wind_speed_ms": _safe_float(w.get("wind_speed")),
            "rainfall": bool(_safe_float(w.get("rainfall"), 0.0) or 0.0 > 0),
        })
    w_rows.sort(key=lambda x: x["_ts"])
    w_times = [w["_ts"] for w in w_rows]
    start_track_temp = next((w["track_temp_c"] for w in w_rows if w["track_temp_c"] is not None), None)

    weather_df = pd.DataFrame([
        {
            "session_id": session_id,
            "year": int(year),
            "track_name": event_name,
            "session_time_s": round(w["_ts"] - (t0_ts or w["_ts"]), 2),
            "air_temp_c": w["air_temp_c"],
            "track_temp_c": w["track_temp_c"],
            "humidity_pct": w["humidity_pct"],
            "pressure_mbar": w["pressure_mbar"],
            "wind_speed_ms": w["wind_speed_ms"],
            "rainfall": w["rainfall"],
        }
        for w in w_rows
    ])

    def _lookup_weather(ts: float | None) -> dict[str, Any]:
        if ts is None or not w_times:
            return {"air_temp_c": None, "track_temp_c": None, "humidity_pct": None, "pressure_mbar": None, "wind_speed_ms": None, "rainfall": False}
        idx = bisect.bisect_right(w_times, ts) - 1
        return w_rows[idx if idx >= 0 else 0]

    # Race control timeline
    rc_times, rc_codes = _build_track_status_timeline(rc_raw)

    # Determine total_laps & session_start_ts
    lap_numbers = [_safe_int(l.get("lap_number"), 0) or 0 for l in laps_raw]
    total_laps = max(lap_numbers) if lap_numbers else 52
    fuel_rate = estimate_fuel_burn_s_per_lap(total_laps)

    # Compute dry pace ref (10th percentile of clean slick laps)
    dry_times: list[float] = []
    for l in laps_raw:
        dur = _safe_float(l.get("lap_duration"))
        dnum = _safe_int(l.get("driver_number"))
        lnum = _safe_int(l.get("lap_number"))
        if dur is None or dur < 40.0 or dur > 200.0 or dnum is None or lnum is None:
            continue
        if l.get("is_pit_out_lap") or (dnum, lnum) in pit_map:
            continue
        _, comp, _, _ = _find_stint(dnum, lnum)
        if comp in ("SOFT", "MEDIUM", "HARD"):
            dry_times.append(dur)
    dry_ref_s = float(np.percentile(dry_times, 10)) if len(dry_times) >= 10 else None

    # Crossing timestamps per lap -> position & dirty-air gap
    crossings_by_lap: dict[int, list[tuple[float, int]]] = {}
    for l in laps_raw:
        dnum = _safe_int(l.get("driver_number"))
        lnum = _safe_int(l.get("lap_number"))
        start_ts = _parse_iso_ts(l.get("date_start"))
        dur = _safe_float(l.get("lap_duration"))
        if dnum is not None and lnum is not None and start_ts is not None and dur is not None:
            crossings_by_lap.setdefault(lnum, []).append((start_ts + dur, dnum))

    pos_map: dict[tuple[int, int], int] = {}
    gap_map: dict[tuple[int, int], float] = {}
    for lnum, items in crossings_by_lap.items():
        items.sort(key=lambda x: x[0])
        for i, (end_ts, dnum) in enumerate(items):
            pos_map[(dnum, lnum)] = i + 1
            if i > 0:
                gap = end_ts - items[i - 1][0]
                if 0.0 <= gap <= 120.0:
                    gap_map[(dnum, lnum)] = round(gap, 3)

    # Personal bests per driver
    pb_map: dict[int, float] = {}
    for l in laps_raw:
        dnum = _safe_int(l.get("driver_number"))
        dur = _safe_float(l.get("lap_duration"))
        if dnum is None or dur is None or dur <= 40.0 or l.get("is_pit_out_lap"):
            continue
        if dnum not in pb_map or dur < pb_map[dnum]:
            pb_map[dnum] = dur

    lap_rows: list[dict[str, Any]] = []
    pit_rows: list[dict[str, Any]] = []
    laps_sorted = sorted(
        laps_raw,
        key=lambda x: (_safe_int(x.get("driver_number"), 0) or 0, _safe_int(x.get("lap_number"), 0) or 0),
    )

    for l in laps_sorted:
        dnum = _safe_int(l.get("driver_number"))
        lnum = _safe_int(l.get("lap_number"))
        if dnum is None or lnum is None or lnum <= 0:
            continue
        dur = _safe_float(l.get("lap_duration"))
        start_ts = _parse_iso_ts(l.get("date_start"))
        dmeta = drv_map.get(dnum, {"abbreviation": str(dnum), "team": "Unknown"})
        stint_num, comp, tyre_life, fresh = _find_stint(dnum, lnum)
        c_comp, c_ord = map_to_c_compound(year, event_name, comp)

        pit_rec = pit_map.get((dnum, lnum))
        in_pit = pit_rec is not None
        is_out_lap = bool(l.get("is_pit_out_lap"))
        ts_primary = _lookup_status(start_ts, rc_times, rc_codes)
        is_green = ts_primary == "1"

        w = _lookup_weather(start_ts)
        track_temp = w["track_temp_c"]
        tt_delta = (track_temp - start_track_temp) if (track_temp is not None and start_track_temp is not None) else None
        rainfall = bool(w["rainfall"])
        gap_ahead = gap_map.get((dnum, lnum))
        in_dirty_air = (gap_ahead is not None) and (gap_ahead < 1.5)
        regime = _detect_lap_regime(comp, rainfall, dur, dry_ref_s)
        fuel_corr = round(dur - fuel_rate * max(0, total_laps - lnum), 4) if dur is not None else None
        is_pb = (dur is not None and dnum in pb_map and abs(dur - pb_map[dnum]) < 1e-4)

        lap_rows.append({
            "session_id": session_id,
            "session_key": sk,
            "source": "openf1",
            "year": int(year),
            "round_number": int(round_number),
            "track_name": event_name,
            "track_id": profile.key,
            "reg_era": profile.reg_era,
            "total_laps": int(total_laps),
            "driver": dnum,
            "abbreviation": dmeta["abbreviation"],
            "team": dmeta["team"],
            "lap": lnum,
            "lap_pct_race": round(float(lnum) / float(max(1, total_laps)), 4),
            "lap_time_s": round(dur, 4) if dur is not None else None,
            "fuel_corrected_s": fuel_corr,
            "fuel_burn_rate_s": fuel_rate,
            "s1_s": _safe_float(l.get("duration_sector_1")),
            "s2_s": _safe_float(l.get("duration_sector_2")),
            "s3_s": _safe_float(l.get("duration_sector_3")),
            "i1_speed_kmh": _safe_float(l.get("i1_speed")),
            "i2_speed_kmh": _safe_float(l.get("i2_speed")),
            "st_speed_kmh": _safe_float(l.get("st_speed")),
            "position": pos_map.get((dnum, lnum)),
            "compound": comp,
            "c_compound": c_comp,
            "c_hardness": c_ord,
            "tyre_life": tyre_life,
            "fresh_tyre": fresh,
            "stint": int(stint_num),
            "in_pit": in_pit,
            "is_out_lap": is_out_lap,
            "is_pb": is_pb,
            "track_status_primary": ts_primary,
            "is_green_flag": is_green,
            "regime": regime,
            "track_abrasiveness_prior": profile.abrasiveness,
            "pit_loss_prior_s": profile.pit_loss_s,
            "track_temp_c": track_temp,
            "air_temp_c": w["air_temp_c"],
            "humidity_pct": w["humidity_pct"],
            "pressure_mbar": w["pressure_mbar"],
            "wind_speed_ms": w["wind_speed_ms"],
            "track_temp_delta_c": round(tt_delta, 3) if tt_delta is not None else None,
            "rainfall": rainfall,
            "gap_to_car_ahead_s": gap_ahead,
            "in_dirty_air": in_dirty_air,
            "lap_start_s": round(start_ts - (t0_ts or start_ts), 3) if start_ts is not None else None,
        })

        if in_pit and pit_rec is not None:
            _, out_comp, _, _ = _find_stint(dnum, lnum + 1)
            out_c_comp, _ = map_to_c_compound(year, event_name, out_comp)
            pit_rows.append({
                "session_id": session_id,
                "session_key": sk,
                "year": int(year),
                "track_name": event_name,
                "driver": dnum,
                "abbreviation": dmeta["abbreviation"],
                "lap": lnum,
                "in_compound": comp,
                "in_c_compound": c_comp,
                "out_compound": out_comp,
                "out_c_compound": out_c_comp,
                "tyre_life_at_pit": tyre_life,
                "track_status_primary": ts_primary,
                "lane_duration_s": _safe_float(pit_rec.get("lane_duration")),
                "stop_duration_s": _safe_float(pit_rec.get("stop_duration")),
                "pit_loss_est_s": _safe_float(pit_rec.get("lane_duration")) or profile.pit_loss_s,
                "in_lap_time_s": round(dur, 3) if dur is not None else None,
            })

    return lap_rows, pit_rows, weather_df


def _upload_to_gcs(bucket_name: str, local_path: Path, blob_name: str) -> str:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    bucket.blob(blob_name).upload_from_filename(str(local_path))
    return f"gs://{bucket_name}/{blob_name}"


def _load_parquet_to_bq(
    project_id: str,
    dataset_id: str,
    table_name: str,
    parquet_path: Path,
    year: int,
    cluster_fields: list[str] | None = None,
) -> int:
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    table_ref = f"{project_id}.{dataset_id}.{table_name}"
    table_exists = False
    try:
        client.get_table(table_ref)
        table_exists = True
    except Exception:
        table_exists = False

    if table_exists:
        client.query(f"DELETE FROM `{table_ref}` WHERE year = {int(year)}").result()

    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND if table_exists else bigquery.WriteDisposition.WRITE_TRUNCATE,
        schema_update_options=[bigquery.SchemaUpdateOption.ALLOW_FIELD_ADDITION] if table_exists else None,
        range_partitioning=bigquery.RangePartitioning(
            field="year",
            range_=bigquery.PartitionRange(start=2023, end=2031, interval=1),
        ) if not table_exists else None,
        clustering_fields=cluster_fields if (not table_exists and cluster_fields) else None,
    )
    with parquet_path.open("rb") as fh:
        job = client.load_table_from_file(fh, table_ref, job_config=job_config)
    job.result()
    return int(job.output_rows or 0)


def ingest_openf1_season(
    year: int,
    location_filter: str | None = None,
    bucket_name: str = "scittse-backend-replays",
    project_id: str = "scittse-backend",
    bq_dataset: str = "scittse",
    upload_gcs: bool = True,
    load_bq: bool = True,
    sleep_s: float = 0.25,
) -> dict[str, Any]:
    if year < 2023:
        raise ValueError("OpenF1 historical API supports 2023+ only (2020-2021 discarded).")

    sessions = _fetch_json("sessions", {"year": year, "session_name": "Race"})
    # Keep true Grand Prix races (exclude future unrun sessions)
    now_ts = time.time()
    selected = []
    for s in sorted(sessions, key=lambda x: x.get("date_start") or ""):
        ds = _parse_iso_ts(s.get("date_start"))
        if ds is not None and ds > now_ts:
            continue
        loc = str(s.get("location") or "")
        if location_filter and location_filter.strip().lower() not in loc.lower():
            continue
        selected.append(s)

    print(f"=== OpenF1 Ingest {year}: {len(selected)} completed race(s) ===")
    all_laps: list[dict[str, Any]] = []
    all_pits: list[dict[str, Any]] = []
    all_weather: list[pd.DataFrame] = []
    failed: list[dict[str, str]] = []

    for rnd, sess in enumerate(selected, start=1):
        event_name = _normalize_event_name(sess)
        sk = sess.get("session_key")
        print(f"[{year} R{rnd:02d}] {event_name} (session_key={sk})")
        try:
            laps, pits, wdf = _extract_openf1_race(sess, year, rnd)
            all_laps.extend(laps)
            all_pits.extend(pits)
            if not wdf.empty:
                all_weather.append(wdf)
            print(f"  -> {len(laps)} laps, {len(pits)} pits, {len(wdf)} weather")
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            print(f"  [ERROR] {event_name}: {err}", file=sys.stderr)
            failed.append({"year": str(year), "track": event_name, "error": err})
        if sleep_s > 0:
            time.sleep(sleep_s)

    with tempfile.TemporaryDirectory(prefix="scittse_of1_") as td:
        tpath = Path(td)
        suffix = f"_{slugify(location_filter)}" if location_filter else ""

        if all_laps:
            lp = tpath / f"laps_{year}{suffix}.parquet"
            pd.DataFrame(all_laps).to_parquet(lp, index=False)
            if upload_gcs:
                uri = _upload_to_gcs(bucket_name, lp, f"datasets/laps_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri} ({lp.stat().st_size / (1024 * 1024):.2f} MB)")
            if load_bq and not location_filter:
                n = _load_parquet_to_bq(project_id, bq_dataset, "race_laps", lp, year, ["track_name", "compound"])
                print(f"[BQ] Loaded {n:,} rows -> {project_id}.{bq_dataset}.race_laps (year={year})")

        if all_pits:
            pp = tpath / f"pit_stops_{year}{suffix}.parquet"
            pd.DataFrame(all_pits).to_parquet(pp, index=False)
            if upload_gcs:
                uri = _upload_to_gcs(bucket_name, pp, f"datasets/pit_stops_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri}")
            if load_bq and not location_filter:
                n = _load_parquet_to_bq(project_id, bq_dataset, "pit_stops", pp, year, ["track_name"])
                print(f"[BQ] Loaded {n:,} rows -> {project_id}.{bq_dataset}.pit_stops (year={year})")

        if all_weather:
            wp = tpath / f"weather_{year}{suffix}.parquet"
            pd.concat(all_weather, ignore_index=True).to_parquet(wp, index=False)
            if upload_gcs:
                uri = _upload_to_gcs(bucket_name, wp, f"datasets/weather_{year}{suffix}.parquet")
                print(f"[GCS] Uploaded {uri}")
            if load_bq and not location_filter:
                n = _load_parquet_to_bq(project_id, bq_dataset, "weather_samples", wp, year, ["track_name"])
                print(f"[BQ] Loaded {n:,} rows -> {project_id}.{bq_dataset}.weather_samples (year={year})")

    summary = {
        "year": year,
        "races_total": len(selected),
        "races_failed": len(failed),
        "laps_extracted": len(all_laps),
        "pits_extracted": len(all_pits),
        "failed": failed,
    }
    print(f"\n[SUMMARY] {json.dumps(summary, indent=2)}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest OpenF1 historical season (2023-2026) -> GCS & BigQuery.")
    parser.add_argument("--year", type=int, required=True, help="Season year (2023-2026).")
    parser.add_argument("--location", type=str, default=None, help="Optional single-location filter (smoke test).")
    parser.add_argument("--bucket", type=str, default=os.getenv("REPLAYS_GCS_BUCKET", "scittse-backend-replays"))
    parser.add_argument("--project", type=str, default=os.getenv("GCP_PROJECT_ID", "scittse-backend"))
    parser.add_argument("--dataset", type=str, default=os.getenv("BIGQUERY_DATASET", "scittse"))
    parser.add_argument("--no-gcs", action="store_true")
    parser.add_argument("--no-bq", action="store_true")
    args = parser.parse_args(argv)

    summary = ingest_openf1_season(
        year=args.year,
        location_filter=args.location,
        bucket_name=args.bucket,
        project_id=args.project,
        bq_dataset=args.dataset,
        upload_gcs=not args.no_gcs,
        load_bq=not args.no_bq,
    )
    return 1 if summary["races_total"] > 0 and summary["laps_extracted"] == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
