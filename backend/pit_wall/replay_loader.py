"""Causal replay loader & strictly isolated ground-truth extractor.

Guarantees zero future data leakage:
  - `load_causal_state(replay_file, up_to_lap)` feeds ONLY events & frames with
    `lap <= up_to_lap` into `RaceState`.
  - `load_ground_truth(replay_file)` extracts actual completed laps, pit stops,
    and stints strictly for post-hoc validation / backtesting.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from backend.pit_wall.state import RaceState
from backend.sources.compact_replay import _resolve_replay_asset


def _open_replay(replay_file: str) -> Path:
    path = _resolve_replay_asset(replay_file)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Replay file not found locally or in GCS: {replay_file}")
    return path


def load_causal_state(
    replay_file: str,
    up_to_lap: int,
    focus_drivers: set[int] | None = None,
) -> RaceState:
    """Build a strictly causal RaceState containing data only up to `up_to_lap`."""
    path = _open_replay(replay_file)
    state = RaceState()
    cutoff = max(1, int(up_to_lap))
    focus_seen_past_cutoff: set[int] = set()

    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for line in gz:
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            mtype = msg.get("type")

            if mtype == "session_init":
                state.on_session_init(msg)
                continue

            if mtype == "track_status":
                # Only ingest track status up to the leader's current cutoff lap timestamp
                if state.leader_last_ts is None or float(msg.get("timestamp", 0.0)) <= state.leader_last_ts + 1.0:
                    state.on_track_status(msg)
                continue

            if mtype == "lap_complete":
                lap = int(msg.get("lap", 0))
                if lap > cutoff:
                    continue
                state.on_lap_complete(msg)
                continue

            if mtype == "telemetry":
                d = int(msg.get("driver", -1))
                lap = int(msg.get("lap", 0))
                if lap > cutoff:
                    if focus_drivers is None or d in focus_drivers:
                        focus_seen_past_cutoff.add(d)
                    if focus_drivers is not None and focus_seen_past_cutoff >= focus_drivers:
                        break
                    if focus_drivers is None and len(focus_seen_past_cutoff) >= max(1, len(state.drivers_meta)):
                        break
                    continue
                state.on_telemetry(msg)

    return state


def load_ground_truth(replay_file: str) -> dict[str, Any]:
    """Extract actual race outcomes (completed laps, pit stops, stints) for backtesting ONLY."""
    path = _open_replay(replay_file)
    session_meta: dict[str, Any] = {}
    laps_by_driver: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pit_events: dict[int, list[dict[str, Any]]] = defaultdict(list)
    track_statuses: list[dict[str, Any]] = []
    prev_pit: dict[int, bool] = {}
    prev_comp: dict[int, str] = {}

    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for line in gz:
            if '"session_init"' in line and line.startswith('{"type":"session_init"'):
                session_meta = json.loads(line).get("session", {})
            elif '"track_status"' in line and line.startswith('{"type":"track_status"'):
                track_statuses.append(json.loads(line))
            elif '"lap_complete"' in line and line.startswith('{"type":"lap_complete"'):
                m = json.loads(line)
                d = int(m["driver"])
                laps_by_driver[d].append(m)
            elif '"telemetry"' in line and line.startswith('{"type":"telemetry"'):
                m = json.loads(line)
                d = int(m["driver"])
                ip = bool(m.get("in_pit"))
                comp = m.get("compound")
                lap = int(m.get("lap", 1))
                if d in prev_pit and not prev_pit[d] and ip:
                    pit_events[d].append({
                        "lap": lap,
                        "in_compound": prev_comp.get(d) or comp,
                        "out_compound": None,
                        "timestamp": float(m.get("timestamp", 0.0)),
                    })
                if d in prev_comp and comp and comp != prev_comp[d]:
                    if pit_events[d] and pit_events[d][-1]["out_compound"] is None:
                        pit_events[d][-1]["out_compound"] = comp
                prev_pit[d] = ip
                if comp:
                    prev_comp[d] = str(comp).upper()

    stints_by_driver: dict[int, list[dict[str, Any]]] = {}
    for d, laps in laps_by_driver.items():
        laps.sort(key=lambda x: int(x["lap"]))
        stints: list[dict[str, Any]] = []
        for l in laps:
            c = str(l.get("compound") or "UNKNOWN").upper()
            lnum = int(l["lap"])
            if not stints or stints[-1]["compound"] != c:
                stints.append({
                    "stint": len(stints) + 1,
                    "compound": c,
                    "start_lap": lnum,
                    "end_lap": lnum,
                    "laps": [l],
                })
            else:
                stints[-1]["end_lap"] = lnum
                stints[-1]["laps"].append(l)
        stints_by_driver[d] = stints

    return {
        "session": session_meta,
        "laps_by_driver": dict(laps_by_driver),
        "pit_stops_by_driver": dict(pit_events),
        "stints_by_driver": stints_by_driver,
        "track_statuses": track_statuses,
    }
