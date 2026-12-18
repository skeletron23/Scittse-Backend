from backend.sources.base import TelemetrySource, safe_cast, get_current_turn, normalise_coords
from backend.sources.compact_replay import CompactReplaySource, find_compact_replay, list_compact_replays

# Lazy import — fastf1 is optional in slim cloud runtime images
try:
    from backend.sources.fastf1_replay import FastF1ReplaySource
except ImportError:
    FastF1ReplaySource = None  # type: ignore

# Lazy import — websocket-client is only needed for the live source
try:
    from backend.sources.openf1_live import OpenF1LiveSource
except ImportError:
    OpenF1LiveSource = None  # type: ignore

__all__ = [
    "TelemetrySource",
    "CompactReplaySource",
    "FastF1ReplaySource",
    "OpenF1LiveSource",
    "find_compact_replay",
    "list_compact_replays",
    "safe_cast",
    "get_current_turn",
    "normalise_coords",
]
