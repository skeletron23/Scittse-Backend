"""Export cached FastF1 sessions into compact gzipped JSONL replay bundles.

Usage:
    python scripts/export_replay.py
    python scripts/export_replay.py --year 2024 --track "British Grand Prix" --session R --hz 5
"""

import argparse
import gzip
import json
import os
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.sources.fastf1_replay import FastF1ReplaySource

_CACHE_DIR = Path(os.getenv("FASTF1_CACHE_DIR", str(_PROJECT_ROOT / "cache")))
_REPLAYS_DIR = _PROJECT_ROOT / "replays"

_SESSION_FOLDER_TO_CODE = {
    "Race": "R",
    "Qualifying": "Q",
    "Sprint": "S",
    "Sprint_Qualifying": "SQ",
    "Sprint_Shootout": "SS",
    "Practice_1": "FP1",
    "Practice_2": "FP2",
    "Practice_3": "FP3",
}


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def discover_cached_sessions(cache_dir: Path = _CACHE_DIR) -> list[tuple[int, str, str]]:
    found: list[tuple[int, str, str]] = []
    if not cache_dir.exists():
        return found
    for year_dir in sorted(cache_dir.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        year = int(year_dir.name)
        for event_dir in sorted(year_dir.iterdir()):
            if not event_dir.is_dir():
                continue
            parts = event_dir.name.split("_", 1)
            event_name = parts[1].replace("_", " ") if len(parts) > 1 else event_dir.name
            for sess_dir in sorted(event_dir.iterdir()):
                if not sess_dir.is_dir() or not (sess_dir / "car_data.ff1pkl").exists():
                    continue
                sess_parts = sess_dir.name.split("_", 1)
                sess_label = sess_parts[1] if len(sess_parts) > 1 else sess_dir.name
                sess_code = _SESSION_FOLDER_TO_CODE.get(sess_label, sess_label)
                found.append((year, event_name, sess_code))
    return found


def export_one(year: int, track: str, session_type: str, target_hz: float, out_dir: Path) -> dict | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = FastF1ReplaySource(
        year=year,
        track=track,
        session_type=session_type,
        driver="all",
        emit_control=True,
        realtime=False,
    )

    min_dt = 1.0 / max(1.0, target_hz)
    last_ts: dict[int, float] = {}
    last_lap: dict[int, int] = {}
    last_pit: dict[int, bool] = {}

    session_meta = None
    filename = f"{year}_{_slugify(track)}_{session_type.lower()}.jsonl.gz"
    out_path = out_dir / filename
    frame_count = 0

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
                    prev_t is None
                    or lap != last_lap.get(d)
                    or in_pit != last_pit.get(d)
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

    size_bytes = out_path.stat().st_size
    print(
        f"[OK] Exported {filename}: {frame_count:,} frames, "
        f"{size_bytes / (1024 * 1024):.2f} MB"
    )
    return {
        "id": session_meta["id"],
        "file": filename,
        "year": session_meta["year"],
        "track": session_meta["track"],
        "session": session_meta["session_type"],
        "session_label": session_meta.get("session_name", session_type),
        "total_laps": session_meta.get("total_laps", 0),
        "drivers": session_meta.get("drivers", []),
        "frame_count": frame_count,
        "size_bytes": size_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description="Export FastF1 cached sessions to compact .jsonl.gz replays")
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--track", type=str, default=None)
    parser.add_argument("--session", type=str, default="R")
    parser.add_argument("--hz", type=float, default=5.0, help="Target per-driver sample rate (default 5 Hz)")
    parser.add_argument("--cache-dir", type=str, default=str(_CACHE_DIR))
    parser.add_argument("--out-dir", type=str, default=str(_REPLAYS_DIR))
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    os.environ["FASTF1_CACHE_DIR"] = str(cache_dir.resolve())
    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "manifest.json"
    existing: dict[str, dict] = {}
    if manifest_path.exists():
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")).get("sessions", []):
            existing[entry["file"]] = entry

    if args.year is not None and args.track is not None:
        targets = [(args.year, args.track, args.session)]
    else:
        targets = discover_cached_sessions(cache_dir)

    if not targets:
        print("No cached FastF1 sessions found in ./cache")
        sys.exit(1)

    for year, track, sess in targets:
        print(f"Exporting {year} {track} ({sess}) @ {args.hz} Hz...")
        entry = export_one(year, track, sess, args.hz, out_dir)
        if entry is not None:
            existing[entry["file"]] = entry

    sessions = sorted(existing.values(), key=lambda x: (x["year"], x["track"], x["session"]), reverse=True)
    manifest_path.write_text(json.dumps({"sessions": sessions}, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote manifest with {len(sessions)} session(s) -> {manifest_path}")


if __name__ == "__main__":
    main()
