import gzip
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from backend.sources.base import TelemetrySource


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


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


class CompactReplaySource(TelemetrySource):
    """Low-memory streaming replay source backed by pre-exported .jsonl.gz files."""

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

        prev_emit_ts: float | None = None
        last_real = time.monotonic()
        pending_track_status: dict | None = None
        passed_start_lap = self.start_lap <= 1

        with gzip.open(path, "rt", encoding="utf-8") as gz:
            for line in gz:
                if self.stop_event.is_set():
                    break

                while self.pause_event.is_set() and not self.stop_event.is_set():
                    time.sleep(0.05)
                    last_real = time.monotonic()

                if self.stop_event.is_set():
                    break

                line = line.strip()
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
                    continue

                if mtype == "track_status":
                    if not passed_start_lap:
                        pending_track_status = msg
                    else:
                        yield msg
                    continue

                if mtype == "lap_complete":
                    if self._driver_filter is not None and int(msg.get("driver", -1)) not in self._driver_filter:
                        continue
                    if int(msg.get("lap", 1)) < self.start_lap:
                        continue
                    yield msg
                    continue

                # Telemetry frame
                if self._driver_filter is not None and int(msg.get("driver", -1)) not in self._driver_filter:
                    continue

                lap_num = int(msg.get("lap", 1))
                if not passed_start_lap:
                    if lap_num < self.start_lap:
                        continue
                    passed_start_lap = True
                    if pending_track_status is not None:
                        yield pending_track_status
                        pending_track_status = None

                ts = float(msg.get("timestamp", 0.0))
                if prev_emit_ts is not None:
                    speed_mult = self._current_speed()
                    elapsed = max(0.0, (ts - prev_emit_ts) / speed_mult)
                    now = time.monotonic()
                    sleep_dur = elapsed - (now - last_real)
                    if sleep_dur > 0:
                        time.sleep(min(sleep_dur, 0.25))
                last_real = time.monotonic()
                prev_emit_ts = ts

                yield msg
