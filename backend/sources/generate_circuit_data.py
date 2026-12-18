"""One-shot generator for circuit_bounds.json and circuit_corners.json.

Run this whenever a new circuit needs to be added to the lookup files.
The generated files are checked into the repo so the OpenF1 live source
can normalise coordinates without a FastF1 dependency at runtime.
"""
import json
import math
import os
from pathlib import Path

import fastf1


OUT_DIR = Path(__file__).resolve().parent
BOUNDS_PATH = OUT_DIR / "circuit_bounds.json"
CORNERS_PATH = OUT_DIR / "circuit_corners.json"

# Load existing files if they exist, so we only ADD circuits, never overwrite.
existing_bounds: dict = {}
existing_corners: dict = {}
if BOUNDS_PATH.exists():
    existing_bounds = json.loads(BOUNDS_PATH.read_text())
if CORNERS_PATH.exists():
    existing_corners = json.loads(CORNERS_PATH.read_text())


def generate(circuit_name: str, year: int, session_type: str = "R"):
    """Extract bounds + corners for a circuit and merge into the JSON files."""
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache_dir = os.path.join(project_root, "cache")
    fastf1.Cache.enable_cache(cache_dir)

    print(f"Loading {year} {circuit_name} [{session_type}] …")
    session = fastf1.get_session(year, circuit_name, session_type)
    session.load(telemetry=True, weather=False, messages=False)

    # ── Bounds (from the first driver's telemetry) ──
    first_driver = session.laps["Driver"].iloc[0]
    driver_laps = session.laps.pick_drivers(str(first_driver))
    telemetry = driver_laps.get_telemetry()
    bounds = {
        "min_x": float(telemetry["X"].min()),
        "max_x": float(telemetry["X"].max()),
        "min_y": float(telemetry["Y"].min()),
        "max_y": float(telemetry["Y"].max()),
    }
    existing_bounds[circuit_name] = bounds

    # ── Corners ──
    try:
        circuit_info = session.get_circuit_info()
        corners_list = []
        for _, corner in circuit_info.corners.iterrows():
            corners_list.append({
                "distance": float(corner["Distance"]),
                "number": int(corner["Number"]),
            })
        existing_corners[circuit_name] = corners_list
    except Exception as e:
        print(f"  ⚠ Could not extract corners for {circuit_name}: {e}")

    BOUNDS_PATH.write_text(json.dumps(existing_bounds, indent=2))
    CORNERS_PATH.write_text(json.dumps(existing_corners, indent=2))

    print(f"  Bounds : {bounds}")
    print(f"  Corners: {len(existing_corners.get(circuit_name, []))} entries")
    print(f"  Wrote  → {BOUNDS_PATH}")
    print(f"  Wrote  → {CORNERS_PATH}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate circuit lookup data")
    parser.add_argument("circuit", help="Circuit name as FastF1 expects it")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--session", default="R")
    args = parser.parse_args()

    generate(args.circuit, args.year, args.session)
    print("Done.")