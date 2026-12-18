from collections import deque
import gzip
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend.sources.base import TelemetrySource


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TICK_INTERVAL_S = 0.05  # 20 Hz synchronized snapshots


def _replays_dir() -> Path:
    return Path(os.getenv("REPLAYS_DIR", str(_PROJECT_ROOT / "replays")))


def _cache_dir() -> Path:
    return Path(os.getenv("REPLAY_CACHE_DIR", str(_replays_dir())))


def _gcs_bucket_name() -> str:
    return os.getenv("REPLAYS_GCS_BUCKET", "").strip()


def _gcs_prefix() -> str:
    return os.getenv("REPLAYS_GCS_PREFIX", "replays").strip().strip("/")


def _download_from_gcs(blob_rel_path: str, dest_path: Path) -> bool:
    bucket_name = _gcs_bucket_name()
    if not bucket_name:
        return False
    try:
        from google.cloud import storage

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        prefix = _gcs_prefix()
        blob_name = f"{prefix}/{blob_rel_path}" if prefix else blob_rel_path
        blob = bucket.blob(blob_name)
        if not blob.exists():
            return False
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dest_path))
        return True
    except Exception as exc:
        print(f"[WARN] GCS download failed for {blob_rel_path}: {exc}")
        return False


def _resolve_replay_asset(filename: str, refresh_from_gcs: bool = False) -> Path | None:
    local_primary = _replays_dir() / filename
    if local_primary.exists() and not refresh_from_gcs:
        return local_primary

    cached = _cache_dir() / filename
    if cached.exists() and not refresh_from_gcs:
        return cached

    if _download_from_gcs(filename, cached):
        return cached

    return local_primary if local_primary.exists() else (cached if cached.exists() else None)


_MANIFEST_CACHE: dict[str, Any] = {"ts": 0.0, "sessions": []}
_MANIFEST_TTL_S = 300.0


def list_compact_replays(force_refresh: bool = False) -> list[dict[str, Any]]:
    """Return exported compact replay entries from local ./replays or GCS manifest.json."""
    now = time.monotonic()
    if not force_refresh and _MANIFEST_CACHE["sessions"] and (now - _MANIFEST_CACHE["ts"]) < _MANIFEST_TTL_S:
        return _MANIFEST_CACHE["sessions"]

    manifest_path = _resolve_replay_asset("manifest.json", refresh_from_gcs=bool(_gcs_bucket_name() and force_refresh))
    if manifest_path is None and _gcs_bucket_name():
        manifest_path = _resolve_replay_asset("manifest.json", refresh_from_gcs=True)

    if manifest_path is None or not manifest_path.exists():
        return []

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        sessions = list(data.get("sessions", []))
        _MANIFEST_CACHE["ts"] = now
        _MANIFEST_CACHE["sessions"] = sessions
        return sessions
    except Exception as exc:
        print(f"[WARN] Failed reading replay manifest: {exc}")
        return []


def find_compact_replay(
    year: int,
    track: str,
    session_type: str,
    replay_file: str | None = None,
) -> dict[str, Any] | None:
    sessions = list_compact_replays()
    if replay_file:
        for s in sessions:
            if s.get("file") == replay_file:
                return s

    target_track = track.strip().lower()
    target_sess = session_type.strip().upper()
    for s in sessions:
        if int(s.get("year", 0)) == int(year) and str(s.get("session", "")).upper() == target_sess:
            cand = str(s.get("track", "")).lower()
            if cand == target_track or target_track in cand or cand in target_track:
                return s
    return None


def _interpolate_driver(a: dict, b: dict, sim_ts: float) -> dict:
    """Linearly interpolate a driver's position and continuous telemetry between two frames."""
    ta = float(a["timestamp"])
    tb = float(b["timestamp"])
    span = tb - ta
    if span <= 0.0 or span > 5.0:
        return a

    alpha = max(0.0, min(1.0, (sim_ts - ta) / span))
    # Avoid interpolating across a lap-wrap jump in distance
    da = float(a.get("distance", 0.0))
    db = float(b.get("distance", 0.0))
    dist = da + (db - da) * alpha if db >= da else (da if alpha < 0.5 else db)

    pick = a if alpha < 0.5 else b
    return {
        "type": "telemetry",
        "driver": a["driver"],
        "colour": pick["colour"],
        "abbreviation": pick["abbreviation"],
        "rpm": int(round(a["rpm"] + (b["rpm"] - a["rpm"]) * alpha)),
        "speed": int(round(a["speed"] + (b["speed"] - a["speed"]) * alpha)),
        "gear": pick["gear"],
        "throttle": int(round(a["throttle"] + (b["throttle"] - a["throttle"]) * alpha)),
        "brake": int(round(a["brake"] + (b["brake"] - a["brake"]) * alpha)),
        "drs": pick.get("drs", 0),
        "g_force": round(a["g_force"] + (b["g_force"] - a["g_force"]) * alpha, 2),
        "x": round(a["x"] + (b["x"] - a["x"]) * alpha, 5),
        "y": round(a["y"] + (b["y"] - a["y"]) * alpha, 5),
        "lap": pick["lap"],
        "turn": pick["turn"],
        "distance": round(dist, 1),
        "position": pick.get("position", 0),
        "compound": pick.get("compound"),
        "tyre_life": pick.get("tyre_life"),
        "in_pit": pick.get("in_pit", False),
        "track_status": pick.get("track_status", "1"),
        "timestamp": round(sim_ts, 3),
    }


class CompactReplaySource(TelemetrySource):
    """Low-memory synchronized 20 Hz interpolated streamer backed by .jsonl.gz replays."""

    def __init__(
        self,
        replay_file: str,
        driver: str = "all",
        start_lap: int = 1,
        speed: float = 1.0,
        stop_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        speed_getter: Callable[[], float] | None = None,
    ):
        self.replay_file = replay_file
        self.driver = driver
        self.start_lap = max(1, int(start_lap))
        self.speed = max(0.1, float(speed))
        self.stop_event = stop_event or threading.Event()
        self.pause_event = pause_event or threading.Event()
        self._speed_getter = speed_getter
        self.session_init_payload: dict | None = None

        if self.driver.strip().lower() == "all":
            self._driver_filter: set[int] | None = None
        else:
            self._driver_filter = {
                int(d.strip()) for d in self.driver.split(",") if d.strip()
            }

    @property
    def source_name(self) -> str:
        return f"Compact Replay ({self.replay_file}, Drivers: {self.driver})"

    def _current_speed(self) -> float:
        if self._speed_getter is not None:
            return max(0.1, float(self._speed_getter()))
        return self.speed

    def frames(self):
        path = _resolve_replay_asset(self.replay_file)
        if path is None or not path.exists():
            raise FileNotFoundError(f"Replay file not found locally or in GCS: {self.replay_file}")

        queues: dict[int, deque[dict]] = {}
        prev_frame: dict[int, dict] = {}
        pending_events: deque[tuple[float, dict]] = deque()
        pending_track_status: dict | None = None
        passed_start_lap = self.start_lap <= 1
        eof = False
        max_read_ts = -1.0

        with gzip.open(path, "rt", encoding="utf-8") as gz:
            def _read_until(target_ts: float | None):
                nonlocal eof, passed_start_lap, pending_track_status, max_read_ts
                while not eof:
                    if target_ts is not None and max_read_ts > target_ts and queues:
                        break
                    raw = gz.readline()
                    if not raw:
                        eof = True
                        break
                    line = raw.strip()
                    if not line:
                        continue
                    msg = json.loads(line)
                    mtype = msg.get("type")

                    if mtype == "session_init":
                        if self._driver_filter is not None and "session" in msg:
                            msg["session"]["drivers"] = [
                                d for d in msg["session"].get("drivers", [])
                                if int(d.get("driver", -1)) in self._driver_filter
                            ]
                        self.session_init_payload = msg
                        pending_events.append((-1.0, msg))
                        continue

                    if mtype == "track_status":
                        ts_ev = float(msg.get("timestamp", 0.0))
                        if not passed_start_lap:
                            pending_track_status = msg
                        else:
                            pending_events.append((ts_ev, msg))
                        continue

                    if mtype == "lap_complete":
                        dnum = int(msg.get("driver", -1))
                        if self._driver_filter is not None and dnum not in self._driver_filter:
                            continue
                        if int(msg.get("lap", 1)) < self.start_lap:
                            continue
                        pending_events.append((max_read_ts, msg))
                        continue

                    # Telemetry frame
                    dnum = int(msg.get("driver", -1))
                    if self._driver_filter is not None and dnum not in self._driver_filter:
                        continue
                    lap_num = int(msg.get("lap", 1))
                    if not passed_start_lap:
                        if lap_num < self.start_lap:
                            continue
                        passed_start_lap = True
                        if pending_track_status is not None:
                            pending_events.append((float(msg.get("timestamp", 0.0)), pending_track_status))
                            pending_track_status = None

                    ts_f = float(msg.get("timestamp", 0.0))
                    if ts_f > max_read_ts:
                        max_read_ts = ts_f
                    q = queues.get(dnum)
                    if q is None:
                        q = deque()
                        queues[dnum] = q
                    q.append(msg)
                    if target_ts is None and len(queues) >= 1 and max_read_ts > 0:
                        # Seed initial frames once first telemetry timestamps arrive
                        pass

            # Read until we have initial frames past start_lap
            while not eof and (not queues or max_read_ts < 0):
                raw = gz.readline()
                if not raw:
                    eof = True
                    break
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                mtype = msg.get("type")
                if mtype == "session_init":
                    if self._driver_filter is not None and "session" in msg:
                        msg["session"]["drivers"] = [
                            d for d in msg["session"].get("drivers", [])
                            if int(d.get("driver", -1)) in self._driver_filter
                        ]
                    self.session_init_payload = msg
                    yield msg
                elif mtype == "track_status":
                    if not passed_start_lap:
                        pending_track_status = msg
                    else:
                        pending_events.append((float(msg.get("timestamp", 0.0)), msg))
                elif mtype == "telemetry":
                    dnum = int(msg.get("driver", -1))
                    if self._driver_filter is not None and dnum not in self._driver_filter:
                        continue
                    if not passed_start_lap:
                        if int(msg.get("lap", 1)) < self.start_lap:
                            continue
                        passed_start_lap = True
                    first_ts = float(msg.get("timestamp", 0.0))
                    max_read_ts = first_ts
                    queues[dnum] = deque([msg])
                    if pending_track_status is not None:
                        yield pending_track_status
                        pending_track_status = None
                    # Pre-read 1.0s ahead so all drivers' initial bracket frames are ready
                    _read_until(first_ts + 1.0)
                    break

            if not queues:
                return

            sim_ts = min(q[0]["timestamp"] for q in queues.values() if q)
            anchor_sim = sim_ts
            anchor_real = time.monotonic()
            anchor_speed = self._current_speed()
            next_wall = anchor_real

            while not self.stop_event.is_set():
                was_paused = False
                while self.pause_event.is_set() and not self.stop_event.is_set():
                    was_paused = True
                    time.sleep(0.05)

                if self.stop_event.is_set():
                    break

                now = time.monotonic()
                speed_mult = self._current_speed()
                if was_paused or speed_mult != anchor_speed:
                    anchor_sim = sim_ts
                    anchor_real = now
                    anchor_speed = speed_mult
                    next_wall = now
                else:
                    sim_ts = anchor_sim + (now - anchor_real) * anchor_speed

                _read_until(sim_ts + 1.0 * max(1.0, speed_mult))

                while pending_events and pending_events[0][0] <= sim_ts:
                    _, ev = pending_events.popleft()
                    yield ev

                snapshot: list[dict] = []
                has_future = False

                for dnum, q in queues.items():
                    while q and float(q[0]["timestamp"]) <= sim_ts:
                        prev_frame[dnum] = q.popleft()

                    if q:
                        has_future = True

                    p = prev_frame.get(dnum)
                    if p is None:
                        continue

                    if q:
                        snapshot.append(_interpolate_driver(p, q[0], sim_ts))
                    else:
                        snapshot.append(p)

                if snapshot:
                    yield {"type": "batch", "items": snapshot}

                if eof and not has_future:
                    # Flush any remaining lap_complete events
                    while pending_events:
                        _, ev = pending_events.popleft()
                        yield ev
                    break

                next_wall += TICK_INTERVAL_S
                sleep_s = next_wall - time.monotonic()
                if sleep_s > 0.002:
                    time.sleep(sleep_s)
                elif sleep_s < -0.2:
                    next_wall = time.monotonic()
