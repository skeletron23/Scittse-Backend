"""S.C.I.T.T.S.E. Telemetry Ingestion — Unified Entry Point

Set the ``DATA_SOURCE`` environment variable to choose the data source:

    fastf1 (default)
        Replay historical session telemetry from a local FastF1 cache.
        Accepts the same CLI arguments as before:
            --year, --track, --session, --driver

    openf1
        Subscribe to the OpenF1 live WebSocket feed.  No CLI arguments
        are required; circuit bounds are loaded from the pre-computed
        ``sources/circuit_bounds.json`` and ``sources/circuit_corners.json``
        files shipped with the repo.

Examples
--------
    # FastF1 replay (default)
    python backend/ingestion.py --year 2024 --track Silverstone --session R --driver 4

    # OpenF1 live
    set DATA_SOURCE=openf1
    python backend/ingestion.py

Redis, the FastAPI gateway, and the React frontend require **zero changes**
regardless of which source is active — every source publishes identical
payloads to the ``race:telemetry`` channel.
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so that `backend.*` imports resolve
# regardless of whether this script is run as
#     python backend/ingestion.py
# or
#     python -m backend.ingestion
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import msgpack
import redis

from backend.sources import FastF1ReplaySource, OpenF1LiveSource


# ---------------------------------------------------------------------------
# Redis connection (unchanged from original ingestion.py)
# ---------------------------------------------------------------------------

try:
    r = redis.Redis(host="localhost", port=6379, db=0)
    r.ping()
    print("[OK] S.C.I.T.T.S.E. Data Bus Connected.")
except redis.ConnectionError:
    print("[ERR] Redis Connection Failed.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# CLI argument parsing (FastF1 replay mode only)
# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="S.C.I.T.T.S.E. Live Telemetry Simulator",
    )
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--track", type=str, default="Silverstone")
    parser.add_argument("--session", type=str, default="R")
    parser.add_argument("--driver", type=str, default="all",
                        help="Driver number, comma-separated list, or 'all' (default)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Source factory
# ---------------------------------------------------------------------------

def get_source():
    """Return a :class:`TelemetrySource` based on the DATA_SOURCE env var."""
    source_type = os.getenv("DATA_SOURCE", "fastf1").strip().lower()

    if source_type == "openf1":
        if OpenF1LiveSource is None:
            print(
                "🔴 OpenF1 live source requires websocket-client. "
                "Install it with: pip install websocket-client"
            )
            sys.exit(1)
        return OpenF1LiveSource()

    # Default: FastF1 replay
    args = parse_arguments()
    return FastF1ReplaySource(
        year=args.year,
        track=args.track,
        session_type=args.session,
        driver=args.driver,
    )


# ---------------------------------------------------------------------------
# Main — publish frames from the selected source to Redis
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    source = get_source()
    print(f"Data Source: {source.source_name}")

    frame_count = 0
    try:
        for frame in source.frames():
            packed = msgpack.packb(frame)
            r.publish("race:telemetry", packed)
            frame_count += 1
            if frame_count % 100 == 0:
                print(f"   [{frame_count:,}] frames published")
    except KeyboardInterrupt:
        print(f"\nStopped after {frame_count:,} frames.")