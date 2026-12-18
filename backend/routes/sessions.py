from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from backend.sources.base import safe_cast
from backend.sources.compact_replay import find_compact_replay, list_compact_replays

try:
    import fastf1
    from backend.sources.fastf1_replay import _driver_colour
except ImportError:
    fastf1 = None  # type: ignore
    _driver_colour = None  # type: ignore


router = APIRouter(prefix="/api/sessions", tags=["sessions"])

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CACHE_DIR = _PROJECT_ROOT / "cache"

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

_ROSTER_CACHE: dict[tuple[int, str, str], dict[str, Any]] = {}


def _ensure_fastf1_cache() -> None:
    if fastf1 is None:
        return
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(_CACHE_DIR))


@router.get("/cached")
def list_cached_sessions(refresh: bool = Query(False)) -> dict[str, Any]:
    """List pre-baked compact replays (local or GCS) plus local FastF1 cache if enabled."""
    sessions: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str]] = set()

    for entry in list_compact_replays(force_refresh=refresh):
        yr = int(entry.get("year", 0))
        trk = str(entry.get("track", ""))
        sess = str(entry.get("session", "R")).upper()
        seen_keys.add((yr, trk.lower(), sess))
        sessions.append({
            "source": "compact",
            "file": entry.get("file"),
            "year": yr,
            "track": trk,
            "session": sess,
            "session_label": entry.get("session_label", sess),
            "total_laps": entry.get("total_laps", 0),
            "has_telemetry": True,
        })

    if fastf1 is not None and _CACHE_DIR.exists():
        for year_dir in sorted(_CACHE_DIR.iterdir(), reverse=True):
            if not year_dir.is_dir() or not year_dir.name.isdigit():
                continue
            year = int(year_dir.name)
            for event_dir in sorted(year_dir.iterdir()):
                if not event_dir.is_dir():
                    continue
                parts = event_dir.name.split("_", 1)
                date_str = parts[0] if len(parts) > 1 else ""
                event_name = parts[1].replace("_", " ") if len(parts) > 1 else event_dir.name

                for sess_dir in sorted(event_dir.iterdir()):
                    if not sess_dir.is_dir():
                        continue
                    sess_parts = sess_dir.name.split("_", 1)
                    sess_label = sess_parts[1] if len(sess_parts) > 1 else sess_dir.name
                    sess_code = _SESSION_FOLDER_TO_CODE.get(sess_label, sess_label).upper()
                    if (year, event_name.lower(), sess_code) in seen_keys:
                        continue
                    has_car_data = (sess_dir / "car_data.ff1pkl").exists()
                    if not has_car_data:
                        continue
                    sessions.append({
                        "source": "fastf1",
                        "file": None,
                        "year": year,
                        "date": date_str,
                        "track": event_name,
                        "session": sess_code,
                        "session_label": sess_label.replace("_", " "),
                        "has_telemetry": has_car_data,
                    })

    return {
        "sessions": sessions,
        "fastf1_enabled": fastf1 is not None,
    }


@router.get("/schedule")
def get_schedule(year: int = Query(2024, ge=2018, le=2030)) -> dict[str, Any]:
    """Return F1 event schedule for a given season (requires fastf1 runtime)."""
    if fastf1 is None:
        return {"year": year, "events": [], "fastf1_enabled": False}

    _ensure_fastf1_cache()
    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to load schedule for {year}: {exc}")

    events: list[dict[str, Any]] = []
    for _, row in schedule.iterrows():
        round_num = safe_cast(row.get("RoundNumber"), int, 0)
        if round_num <= 0:
            continue
        fmt = str(row.get("EventFormat", "conventional"))
        if "sprint" in fmt.lower():
            available = ["FP1", "SQ", "S", "Q", "R"]
        else:
            available = ["FP1", "FP2", "FP3", "Q", "R"]
        events.append({
            "round": round_num,
            "track": str(row.get("EventName", "")),
            "location": str(row.get("Location", "")),
            "country": str(row.get("Country", "")),
            "date": str(row.get("EventDate", ""))[:10],
            "format": fmt,
            "sessions": available,
        })

    return {"year": year, "events": events, "fastf1_enabled": True}


@router.get("/drivers")
def get_session_drivers(
    year: int = Query(2024, ge=2018, le=2030),
    track: str = Query("British Grand Prix"),
    session: str = Query("R"),
    file: str | None = Query(None),
) -> dict[str, Any]:
    """Return driver roster from compact replay manifest first, or FastF1 fallback."""
    compact = find_compact_replay(year, track, session, replay_file=file)
    if compact is not None and compact.get("drivers"):
        return {
            "source": "compact",
            "file": compact.get("file"),
            "year": int(compact.get("year", year)),
            "track": str(compact.get("track", track)),
            "session": str(compact.get("session", session)),
            "total_laps": int(compact.get("total_laps", 0)),
            "drivers": compact["drivers"],
        }

    if fastf1 is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session {year} {track} ({session}) is not in pre-baked cloud replays.",
        )

    cache_key = (year, track.strip(), session.strip().upper())
    if cache_key in _ROSTER_CACHE:
        return _ROSTER_CACHE[cache_key]

    _ensure_fastf1_cache()
    try:
        ff1_session = fastf1.get_session(year, track, session)
        ff1_session.load(laps=True, telemetry=False, weather=False, messages=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not load session {year} {track} ({session}): {exc}")

    driver_nums = sorted(
        int(d) for d in ff1_session.laps["DriverNumber"].dropna().unique()
    ) if not ff1_session.laps.empty else []

    drivers: list[dict[str, Any]] = []
    for dnum in driver_nums:
        try:
            info = ff1_session.get_driver(str(dnum))
        except Exception:
            info = None
        team = info.get("TeamName", None) if info is not None else None
        team_hex = info.get("TeamColor", None) if info is not None else None
        abbrev = info.get("Abbreviation", str(dnum)) if info is not None else str(dnum)
        full_name = info.get("FullName", abbrev) if info is not None else abbrev
        drivers.append({
            "driver": int(dnum),
            "abbreviation": str(abbrev),
            "full_name": str(full_name),
            "team": str(team or "Unknown"),
            "colour": _driver_colour(int(dnum), team, team_hex) if _driver_colour else "#00d4ff",
        })

    total_laps = safe_cast(getattr(ff1_session, "total_laps", None), int, 0)
    if total_laps <= 0 and not ff1_session.laps.empty:
        total_laps = safe_cast(ff1_session.laps["LapNumber"].max(), int, 0)

    result = {
        "source": "fastf1",
        "file": None,
        "year": year,
        "track": str(ff1_session.event.get("EventName", track)),
        "session": session,
        "total_laps": total_laps,
        "drivers": drivers,
    }
    _ROSTER_CACHE[cache_key] = result
    return result
