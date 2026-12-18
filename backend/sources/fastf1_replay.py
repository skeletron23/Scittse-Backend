import heapq
import math
import os
import threading
import time
from typing import Callable

import fastf1
import numpy as np
import pandas as pd

from backend.sources.base import (
    TelemetrySource,
    compute_bounds,
    get_current_turn,
    map_track_status,
    normalise_coords,
    normalize_drs,
    safe_cast,
)


TEAM_COLOURS: dict[str, str] = {
    "Red Bull Racing": "#3671c6",
    "McLaren": "#ff8700",
    "Ferrari": "#e8002d",
    "Mercedes": "#27f4d2",
    "Aston Martin": "#229971",
    "Alpine": "#0993cc",
    "Williams": "#00a3e0",
    "Racing Bulls": "#6692ff",
    "RB": "#6692ff",
    "Kick Sauber": "#52e252",
    "Sauber": "#52e252",
    "Haas F1 Team": "#b6babd",
    "Audi": "#f50537",
    "Cadillac": "#909090",
}

FALLBACK_COLOURS = [
    "#e10600", "#ff8700", "#f7e300", "#00e676", "#00d4ff",
    "#2979ff", "#651fff", "#ff00ff", "#ff1744", "#ff6d00",
    "#aeea00", "#00e5ff", "#448aff", "#ea80fc", "#ff5252",
    "#e040fb", "#69f0ae", "#40c4ff", "#b2ff59", "#ff4081",
]


def _driver_colour(driver_num: int, team_name: str | None, team_colour_hex: str | None = None) -> str:
    if team_name and team_name in TEAM_COLOURS:
        return TEAM_COLOURS[team_name]
    if team_colour_hex and isinstance(team_colour_hex, str) and team_colour_hex.strip():
        clean = team_colour_hex.strip().lstrip("#")
        if len(clean) == 6:
            return f"#{clean.lower()}"
    idx = (int(driver_num) - 1) % len(FALLBACK_COLOURS)
    return FALLBACK_COLOURS[idx]


def _td_seconds(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    if hasattr(val, "total_seconds"):
        return float(val.total_seconds())
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


class FastF1ReplaySource(TelemetrySource):
    """Replay historical F1 session telemetry from a local FastF1 cache.

    Supports ``"all"``, a single driver number, or a comma-separated list.
    Frames are interleaved in session-timestamp order via a k-way min-heap merge,
    using a shared circuit bounding box across all drivers and emitting
    ``session_init`` (outline, corners, roster) and ``lap_complete`` events.
    """

    def __init__(
        self,
        year: int,
        track: str,
        session_type: str,
        driver: str = "all",
        start_lap: int = 1,
        speed: float = 1.0,
        emit_control: bool = True,
        realtime: bool = True,
        stop_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        speed_getter: Callable[[], float] | None = None,
    ):
        self.year = year
        self.track = track
        self.session_type = session_type
        self.driver = driver
        self.start_lap = max(1, int(start_lap))
        self.speed = max(0.1, float(speed))
        self.emit_control = emit_control
        self.realtime = realtime
        self.stop_event = stop_event or threading.Event()
        self.pause_event = pause_event or threading.Event()
        self._speed_getter = speed_getter
        self.session_init_payload: dict | None = None

    @property
    def source_name(self) -> str:
        return f"FastF1 Replay ({self.year} {self.track} {self.session_type}, Drivers: {self.driver})"

    def _current_speed(self) -> float:
        if self._speed_getter is not None:
            return max(0.1, float(self._speed_getter()))
        return self.speed

    def frames(self):
        session, corners_df, driver_nums, driver_info_map = self._load()
        if not driver_nums or self.stop_event.is_set():
            return

        # ── Extract shared circuit bounds + clean single-lap track outline ──
        shared_bounds, track_outline, corner_markers = _extract_circuit_geometry(
            session, corners_df
        )

        # ── Build driver roster metadata ──
        roster = []
        for dnum in driver_nums:
            info = driver_info_map.get(int(dnum))
            team = info.get("TeamName", None) if info is not None else None
            team_hex = info.get("TeamColor", None) if info is not None else None
            colour = _driver_colour(int(dnum), team, team_hex)
            abbrev = info.get("Abbreviation", str(dnum)) if info is not None else str(dnum)
            full_name = info.get("FullName", abbrev) if info is not None else abbrev
            roster.append({
                "driver": int(dnum),
                "abbreviation": str(abbrev),
                "full_name": str(full_name),
                "team": str(team or "Unknown"),
                "colour": colour,
            })

        total_laps = safe_cast(getattr(session, "total_laps", None), int, 0)
        if total_laps <= 0 and not session.laps.empty:
            total_laps = safe_cast(session.laps["LapNumber"].max(), int, 0)

        event_name = str(session.event.get("EventName", self.track))
        session_name = str(getattr(session, "name", self.session_type))

        self.session_init_payload = {
            "type": "session_init",
            "session": {
                "id": f"{self.year}-{event_name}-{self.session_type}",
                "source": "fastf1",
                "year": self.year,
                "track": event_name,
                "session_type": self.session_type,
                "session_name": session_name,
                "total_laps": total_laps,
                "track_outline": track_outline,
                "corners": corner_markers,
                "drivers": roster,
            },
        }

        if self.emit_control:
            yield self.session_init_payload

        # ── Track status timeline ──
        track_status_events = _extract_track_status_timeline(session)
        ts_idx = 0

        # ── Build per-driver telemetry & lap-enriched streams ──
        streams: list[dict] = []
        roster_by_num = {d["driver"]: d for d in roster}

        for dnum in driver_nums:
            if self.stop_event.is_set():
                return
            try:
                laps = session.laps.pick_drivers(str(dnum)).sort_values("LapNumber")
            except Exception:
                continue
            if laps.empty:
                continue

            # Build official lap completion list for lap_complete emissions
            completed_laps = _extract_completed_laps(laps)

            if self.start_lap > 1:
                laps_for_tel = laps[laps["LapNumber"] >= self.start_lap]
                if laps_for_tel.empty:
                    continue
            else:
                laps_for_tel = laps

            try:
                telemetry = laps_for_tel.get_telemetry()
            except Exception:
                continue
            if telemetry.empty:
                continue

            enriched = _enrich_telemetry_with_laps(telemetry, laps)
            records = _telemetry_to_records(enriched)
            if not records:
                continue

            d_max_mech_g = _calibrate_brake(telemetry)
            meta = roster_by_num[int(dnum)]

            streams.append({
                "records": records,
                "cursor": 0,
                "driver_num": int(dnum),
                "colour": meta["colour"],
                "abbreviation": meta["abbreviation"],
                "max_mech_g": d_max_mech_g,
                "bounds": shared_bounds,
                "corners": corner_markers,
                "brake_history": [],
                "prev_speed_ms": None,
                "prev_time": None,
                "prev_lap": None,
                "completed_laps": completed_laps,
            })

        if not streams:
            return

        # ── K-way merge by SessionTime ──
        heap: list[tuple[float, int, tuple]] = []
        for idx, s in enumerate(streams):
            rec = s["records"][0]
            s["cursor"] = 1
            heapq.heappush(heap, (rec[0], idx, rec))

        anchor_sim_ts: float | None = None
        anchor_real_ts: float | None = None
        anchor_speed: float = self._current_speed()
        current_track_status = ("1", "GREEN")

        # Advance track_status pointer to first emitted timestamp if seeking
        if heap and track_status_events:
            first_ts = heap[0][0]
            while ts_idx < len(track_status_events) and track_status_events[ts_idx][0] <= first_ts:
                current_track_status = track_status_events[ts_idx][1]
                ts_idx += 1
            if self.emit_control:
                yield {
                    "type": "track_status",
                    "status": current_track_status[0],
                    "label": current_track_status[1],
                    "timestamp": round(first_ts, 4),
                }

        while heap and not self.stop_event.is_set():
            # Handle pause cleanly without losing position
            was_paused = False
            while self.pause_event.is_set() and not self.stop_event.is_set():
                was_paused = True
                time.sleep(0.05)

            if self.stop_event.is_set():
                break

            ts, idx, rec = heapq.heappop(heap)
            s = streams[idx]

            # Push next record from this driver stream
            cur = s["cursor"]
            if cur < len(s["records"]):
                nxt = s["records"][cur]
                s["cursor"] = cur + 1
                heapq.heappush(heap, (nxt[0], idx, nxt))

            # Advance track status timeline
            while ts_idx < len(track_status_events) and track_status_events[ts_idx][0] <= ts:
                new_status = track_status_events[ts_idx][1]
                ts_idx += 1
                if new_status != current_track_status:
                    current_track_status = new_status
                    if self.emit_control:
                        yield {
                            "type": "track_status",
                            "status": current_track_status[0],
                            "label": current_track_status[1],
                            "timestamp": round(ts, 4),
                        }

            # Emit official lap completion when driver transitions to a new lap
            lap_num = rec[9]
            if self.emit_control and s["prev_lap"] is not None and lap_num > s["prev_lap"]:
                finished_lap = s["prev_lap"]
                lap_info = s["completed_laps"].get(finished_lap)
                if lap_info is not None:
                    yield {
                        "type": "lap_complete",
                        "driver": s["driver_num"],
                        **lap_info,
                    }
            s["prev_lap"] = lap_num

            frame = _build_frame_from_record(rec, s, current_track_status[0])
            if frame is None:
                continue

            # Drift-free wall-clock anchor pacing scaled by playback speed
            if self.realtime:
                speed_mult = self._current_speed()
                now = time.monotonic()
                if anchor_sim_ts is None or was_paused or speed_mult != anchor_speed:
                    anchor_sim_ts = ts
                    anchor_real_ts = now
                    anchor_speed = speed_mult
                else:
                    target_real = anchor_real_ts + (ts - anchor_sim_ts) / anchor_speed
                    wait_s = target_real - now
                    if wait_s > 0.004:
                        if wait_s > 0.5:
                            time.sleep(0.25)
                            anchor_sim_ts = ts
                            anchor_real_ts = time.monotonic()
                        else:
                            time.sleep(wait_s)

            yield frame

    def _load(self):
        project_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        cache_dir = os.getenv("FASTF1_CACHE_DIR") or os.path.join(project_root, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        fastf1.Cache.enable_cache(cache_dir)

        session = fastf1.get_session(self.year, self.track, self.session_type)
        session.load(telemetry=True, weather=False, messages=False)

        try:
            corners = session.get_circuit_info().corners
        except Exception:
            corners = None

        if self.driver.strip().lower() == "all":
            driver_nums = sorted(
                int(d) for d in session.laps["DriverNumber"].dropna().unique()
            )
        else:
            driver_nums = [
                int(d.strip()) for d in self.driver.split(",") if d.strip()
            ]

        driver_info_map = {}
        for dnum in driver_nums:
            try:
                driver_info_map[int(dnum)] = session.get_driver(str(dnum))
            except Exception:
                pass

        print(f"Session loaded: {self.year} {self.track} ({self.session_type})")
        print(f"   Drivers: {driver_nums}")

        return session, corners, driver_nums, driver_info_map


# ----------------------------------------------------------------
# Geometry, Track Status & Enriched Telemetry Helpers
# ----------------------------------------------------------------

def _extract_circuit_geometry(session, corners_df) -> tuple[dict, list[dict], list[dict]]:
    """Compute one shared bounding box, a clean single-lap outline, and corner markers."""
    ref_tel = None

    # Prefer the fastest clean lap for the cleanest racing line
    try:
        fastest = session.laps.pick_fastest()
        if fastest is not None and not fastest.empty:
            tel = fastest.get_telemetry()
            if not tel.empty:
                ref_tel = tel
    except Exception:
        ref_tel = None

    # Fallback: first driver with telemetry
    if ref_tel is None and not session.laps.empty:
        for dnum in session.laps["DriverNumber"].dropna().unique():
            try:
                first_lap = session.laps.pick_drivers(str(dnum)).iloc[:1]
                tel = first_lap.get_telemetry()
                if not tel.empty:
                    ref_tel = tel
                    break
            except Exception:
                continue

    if ref_tel is None or ref_tel.empty:
        return {"min_x": 0.0, "max_x": 1.0, "min_y": 0.0, "max_y": 1.0}, [], []

    # Expand bounds slightly using session-wide position telemetry if available
    xs = ref_tel["X"].dropna().to_numpy()
    ys = ref_tel["Y"].dropna().to_numpy()
    bounds = compute_bounds(xs, ys, padding_pct=0.04)

    # Downsample reference lap to ~320 clean points for crisp track outline
    n = len(ref_tel)
    step = max(1, n // 320)
    outline: list[dict] = []
    x_arr = ref_tel["X"].to_numpy()
    y_arr = ref_tel["Y"].to_numpy()
    for i in range(0, n, step):
        rx, ry = x_arr[i], y_arr[i]
        if math.isnan(rx) or math.isnan(ry):
            continue
        nx, ny = normalise_coords(float(rx), float(ry), bounds)
        outline.append({"x": round(nx, 5), "y": round(ny, 5)})

    # Interpolate corner coordinates along reference lap Distance
    corner_markers: list[dict] = []
    if corners_df is not None and not corners_df.empty and "Distance" in ref_tel.columns:
        dists = ref_tel["Distance"].to_numpy()
        valid_mask = ~(np.isnan(dists) | np.isnan(x_arr) | np.isnan(y_arr))
        if valid_mask.any():
            d_clean = dists[valid_mask]
            x_clean = x_arr[valid_mask]
            y_clean = y_arr[valid_mask]
            for _, c in corners_df.iterrows():
                cdist = safe_cast(c.get("Distance"), float, None)
                cnum = safe_cast(c.get("Number"), int, None)
                if cdist is None or cnum is None:
                    continue
                cx = float(np.interp(cdist, d_clean, x_clean))
                cy = float(np.interp(cdist, d_clean, y_clean))
                nx, ny = normalise_coords(cx, cy, bounds)
                corner_markers.append({
                    "number": cnum,
                    "distance": round(cdist, 2),
                    "x": round(nx, 5),
                    "y": round(ny, 5),
                })

    return bounds, outline, corner_markers


def _extract_track_status_timeline(session) -> list[tuple[float, tuple[str, str]]]:
    events: list[tuple[float, tuple[str, str]]] = []
    ts_df = getattr(session, "track_status", None)
    if ts_df is None or ts_df.empty:
        return events
    for _, row in ts_df.iterrows():
        t_s = _td_seconds(row.get("Time"))
        if t_s is None:
            continue
        events.append((t_s, map_track_status(row.get("Status"))))
    events.sort(key=lambda item: item[0])
    return events


def _extract_completed_laps(laps: pd.DataFrame) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for _, row in laps.iterrows():
        lap_num = safe_cast(row.get("LapNumber"), int, None)
        lap_time = _td_seconds(row.get("LapTime"))
        if lap_num is None or lap_time is None or lap_time <= 0:
            continue
        result[lap_num] = {
            "lap": lap_num,
            "time": round(lap_time, 3),
            "s1": round(_td_seconds(row.get("Sector1Time")), 3) if _td_seconds(row.get("Sector1Time")) else None,
            "s2": round(_td_seconds(row.get("Sector2Time")), 3) if _td_seconds(row.get("Sector2Time")) else None,
            "s3": round(_td_seconds(row.get("Sector3Time")), 3) if _td_seconds(row.get("Sector3Time")) else None,
            "compound": str(row.get("Compound")) if pd.notna(row.get("Compound")) else None,
            "is_pb": bool(row.get("IsPersonalBest")) if pd.notna(row.get("IsPersonalBest")) else False,
        }
    return result


def _enrich_telemetry_with_laps(telemetry: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Attach accurate LapNumber, Compound, TyreLife, Position, and in_pit flags via SessionTime."""
    tel = telemetry.copy()
    if "SessionTime" not in tel.columns:
        tel["SessionTime"] = tel["Time"]

    tel["_session_s"] = tel["SessionTime"].dt.total_seconds()
    tel = tel.dropna(subset=["_session_s"]).sort_values("_session_s")

    lap_meta = pd.DataFrame({
        "_lap_start_s": laps["LapStartTime"].dt.total_seconds(),
        "_lap_end_s": laps["Time"].dt.total_seconds(),
        "_lap_number": laps["LapNumber"].fillna(1).astype(int),
        "_compound": laps["Compound"].astype(object),
        "_tyre_life": laps["TyreLife"],
        "_position": laps["Position"],
        "_pit_in_s": laps["PitInTime"].dt.total_seconds() if "PitInTime" in laps.columns else np.nan,
        "_pit_out_s": laps["PitOutTime"].dt.total_seconds() if "PitOutTime" in laps.columns else np.nan,
    }).dropna(subset=["_lap_start_s"]).sort_values("_lap_start_s")

    if lap_meta.empty:
        tel["_lap_number"] = 1
        tel["_compound"] = None
        tel["_tyre_life"] = None
        tel["_position"] = 0
        tel["_in_pit"] = False
        return tel

    merged = pd.merge_asof(
        tel,
        lap_meta,
        left_on="_session_s",
        right_on="_lap_start_s",
        direction="backward",
    )
    merged["_lap_number"] = merged["_lap_number"].fillna(1).astype(int)

    in_pit_inlap = merged["_pit_in_s"].notna() & (merged["_session_s"] >= merged["_pit_in_s"])
    in_pit_outlap = merged["_pit_out_s"].notna() & (merged["_session_s"] <= merged["_pit_out_s"])
    merged["_in_pit"] = (in_pit_inlap | in_pit_outlap).astype(bool)

    if "Distance" in merged.columns:
        lap_start_dist = merged.groupby("_lap_number")["Distance"].transform("min")
        merged["_lap_distance"] = (merged["Distance"] - lap_start_dist).clip(lower=0.0)
    else:
        merged["_lap_distance"] = 0.0
    return merged


def _telemetry_to_records(df: pd.DataFrame) -> list[tuple]:
    """Convert enriched telemetry DataFrame into lightweight tuples for fast heap merging."""
    ts_arr = df["_session_s"].to_numpy()
    speed_arr = df["Speed"].to_numpy()
    rpm_arr = df["RPM"].to_numpy()
    gear_arr = df["nGear"].to_numpy()
    thr_arr = df["Throttle"].to_numpy()
    brk_arr = df["Brake"].to_numpy()
    drs_arr = df["DRS"].to_numpy() if "DRS" in df.columns else np.zeros(len(df))
    x_arr = df["X"].to_numpy()
    y_arr = df["Y"].to_numpy()
    lap_arr = df["_lap_number"].to_numpy()
    dist_arr = df["_lap_distance"].to_numpy() if "_lap_distance" in df.columns else np.zeros(len(df))
    pos_arr = df["_position"].to_numpy()
    comp_arr = df["_compound"].to_numpy()
    tlife_arr = df["_tyre_life"].to_numpy()
    pit_arr = df["_in_pit"].to_numpy()

    records: list[tuple] = []
    for i in range(len(df)):
        # (ts, speed, rpm, gear, throttle, brake, drs, x, y, lap, distance, pos, compound, tyre_life, in_pit)
        records.append((
            float(ts_arr[i]),
            safe_cast(speed_arr[i], float, 0.0),
            safe_cast(rpm_arr[i], int, 0),
            safe_cast(gear_arr[i], int, 0),
            safe_cast(thr_arr[i], int, 0),
            safe_cast(brk_arr[i], int, 0),
            drs_arr[i],
            safe_cast(x_arr[i], float, 0.0),
            safe_cast(y_arr[i], float, 0.0),
            int(lap_arr[i]),
            safe_cast(dist_arr[i], float, 0.0),
            safe_cast(pos_arr[i], int, 0),
            None if pd.isna(comp_arr[i]) else str(comp_arr[i]),
            safe_cast(tlife_arr[i], int, None),
            bool(pit_arr[i]),
        ))
    return records


def _calibrate_brake(telemetry, fallback: float = 3.0) -> float:
    try:
        s = telemetry["Speed"] / 3.6
        t_col = telemetry["SessionTime"] if "SessionTime" in telemetry.columns else telemetry["Time"]
        t = t_col.dt.total_seconds()
        a = s.diff() / t.diff()
        g = a / 9.81
        d = (s / 83.33) ** 2
        mg = (g.abs() - d).clip(lower=0)
        v = mg[telemetry["Brake"] > 0]
        return float(v.max()) if not v.empty and not math.isnan(v.max()) else fallback
    except Exception:
        return fallback


def _build_frame_from_record(rec: tuple, s: dict, track_status: str) -> dict | None:
    (
        cur_time,
        speed_kmh,
        rpm,
        gear,
        throttle,
        brake_binary,
        raw_drs,
        raw_x,
        raw_y,
        lap_num,
        car_distance,
        position,
        compound,
        tyre_life,
        in_pit,
    ) = rec

    speed_ms = speed_kmh / 3.6

    # Longitudinal G
    long_g = 0.0
    if s["prev_time"] is not None and s["prev_speed_ms"] is not None:
        time_delta = cur_time - s["prev_time"]
        if 0 < time_delta < 5.0:
            long_g = (speed_ms - s["prev_speed_ms"]) / time_delta / 9.81

    s["prev_time"] = cur_time
    s["prev_speed_ms"] = speed_ms

    # Virtual Brake Sensor (drag-subtracted + calibrated + 9-sample MA)
    if brake_binary > 0 and long_g < 0:
        drag_g = (speed_ms / 83.33) ** 2
        mech_g = max(0.0, abs(long_g) - drag_g)
        raw_brake = max(0.0, min(100.0, (mech_g / s["max_mech_g"]) * 100.0))
    else:
        raw_brake = 0.0

    s["brake_history"].append(raw_brake)
    if len(s["brake_history"]) > 9:
        s["brake_history"].pop(0)
    smooth_brake = sum(s["brake_history"]) / len(s["brake_history"])

    norm_x, norm_y = normalise_coords(raw_x, raw_y, s["bounds"])
    turn = get_current_turn(car_distance, s["corners"])

    return {
        "type": "telemetry",
        "driver": s["driver_num"],
        "colour": s["colour"],
        "abbreviation": s["abbreviation"],
        "rpm": rpm,
        "speed": int(speed_kmh),
        "gear": gear,
        "throttle": throttle,
        "brake": int(smooth_brake),
        "drs": normalize_drs(raw_drs),
        "g_force": round(long_g, 2),
        "x": round(norm_x, 5),
        "y": round(norm_y, 5),
        "lap": lap_num,
        "turn": turn,
        "distance": round(car_distance, 1),
        "position": position,
        "compound": compound,
        "tyre_life": tyre_life,
        "in_pit": in_pit,
        "track_status": track_status,
        "timestamp": round(cur_time, 4),
    }
