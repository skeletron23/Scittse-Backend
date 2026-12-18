import math
from abc import ABC, abstractmethod
from typing import Iterable, Iterator


TRACK_STATUS_MAP: dict[str, str] = {
    "1": "GREEN",
    "2": "YELLOW",
    "3": "UNKNOWN",
    "4": "SC",
    "5": "RED",
    "6": "VSC",
    "7": "VSC_ENDING",
}


class TelemetrySource(ABC):
    """Every source yields dicts matching the S.C.I.T.T.S.E. telemetry contract.

    Control envelopes (optional):
        {"type": "session_init", "session": {...}}
        {"type": "track_status", "status": "1", "label": "GREEN", "timestamp": ...}

    Telemetry frames (type="telemetry" or untyped legacy dict):
        driver: int         — driver number (e.g. 4 for Norris)
        colour: str         — hex team colour
        abbreviation: str   — 3-letter code or number
        rpm: int            — engine RPM
        speed: int          — km/h
        gear: int           — current gear (0 = neutral)
        throttle: int       — 0–100%
        brake: int          — 0–100%
        drs: int            — 0=OFF, 1=AVAIL, 2=ACTIVE
        g_force: float      — longitudinal G, rounded to 2 decimal places
        x: float            — normalised 0–1
        y: float            — normalised 0–1
        lap: int            — current lap number (>=1)
        turn: str           — "Straight" or digit string ("1", "2", ...)
        distance: float     — distance into current lap (meters)
        position: int       — race position (1..20, 0 if unknown)
        compound: str|None  — SOFT, MEDIUM, HARD, INTERMEDIATE, WET
        tyre_life: int|None — laps on current tyre set
        in_pit: bool        — True when car is in pit lane
        track_status: str   — raw status code ("1".."7")
        timestamp: float    — session elapsed time in seconds (monotonic)
    """

    @abstractmethod
    def frames(self) -> Iterator[dict]:
        """Yield telemetry frames and optional control envelopes."""
        ...

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Human-readable label for logging."""
        ...


def safe_cast(val, cast_type, default):
    """Cast a value, returning *default* if the value is NaN or the cast fails."""
    try:
        if val is None:
            return default
        if isinstance(val, float) and math.isnan(val):
            return default
        return cast_type(val)
    except (ValueError, TypeError):
        return default


def normalize_drs(raw_drs) -> int:
    """Convert raw F1 DRS integer into 0 (OFF), 1 (AVAIL), or 2 (ACTIVE)."""
    val = safe_cast(raw_drs, int, 0)
    if val >= 10:
        return 2
    if val == 8:
        return 1
    return 0


def map_track_status(raw_status) -> tuple[str, str]:
    """Return (status_code, human_label) for a FastF1/OpenF1 track status."""
    code = str(raw_status).strip() if raw_status is not None else "1"
    if not code or code.lower() == "nan":
        code = "1"
    # FastF1 sometimes concatenates active statuses like "12" or "26"
    primary = code[0]
    return primary, TRACK_STATUS_MAP.get(primary, "GREEN")


def get_current_turn(car_distance, corners) -> str:
    """Return the corner number string if within 100 m of a corner, else 'Straight'.

    *corners* may be a DataFrame (FastF1 circuit_info.corners) or a list of
    dicts with ``distance`` and ``number`` keys (JSON lookup).
    """
    if corners is None or car_distance is None:
        return "Straight"
    if isinstance(car_distance, float) and math.isnan(car_distance):
        return "Straight"

    if hasattr(corners, "iterrows"):
        for _, corner in corners.iterrows():
            if abs(corner["Distance"] - car_distance) < 100:
                return str(int(corner["Number"]))
    else:
        for corner in corners:
            if abs(corner["distance"] - car_distance) < 100:
                return str(int(corner["number"]))

    return "Straight"


def compute_bounds(xs: Iterable[float], ys: Iterable[float], padding_pct: float = 0.03) -> dict:
    """Compute a padded bounding box dict from raw X/Y coordinate iterables."""
    x_list = [float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    y_list = [float(y) for y in ys if y is not None and not (isinstance(y, float) and math.isnan(y))]
    if not x_list or not y_list:
        return {"min_x": 0.0, "max_x": 1.0, "min_y": 0.0, "max_y": 1.0}

    min_x, max_x = min(x_list), max(x_list)
    min_y, max_y = min(y_list), max(y_list)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    pad = span * padding_pct
    return {
        "min_x": min_x - pad,
        "max_x": max_x + pad,
        "min_y": min_y - pad,
        "max_y": max_y + pad,
    }


def normalise_coords(raw_x: float, raw_y: float, bounds: dict) -> tuple[float, float]:
    """Normalise raw track coordinates to 0–1 using shared circuit bounds.

    Aspect ratio is preserved (square mapping) to avoid canvas stretching.
    """
    min_x = bounds["min_x"]
    max_x = bounds["max_x"]
    min_y = bounds["min_y"]
    max_y = bounds["max_y"]

    track_width = max_x - min_x
    track_height = max_y - min_y
    max_dim = max(track_width, track_height)

    if max_dim <= 0:
        return 0.0, 0.0

    offset_x = (max_dim - track_width) / 2.0
    offset_y = (max_dim - track_height) / 2.0

    norm_x = (raw_x - min_x + offset_x) / max_dim
    norm_y = (raw_y - min_y + offset_y) / max_dim
    return norm_x, norm_y
