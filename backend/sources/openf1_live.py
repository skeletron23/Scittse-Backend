import json
import queue
import threading
import time
from pathlib import Path

from websocket import create_connection

from backend.sources.base import (
    TelemetrySource,
    get_current_turn,
    normalise_coords,
    normalize_drs,
)


DEFAULT_WS_URL = "wss://api.openf1.org/v1/ws"

FALLBACK_COLOURS = [
    "#e10600", "#ff8700", "#f7e300", "#00e676", "#00d4ff",
    "#2979ff", "#651fff", "#ff00ff", "#ff1744", "#ff6d00",
    "#aeea00", "#00e5ff", "#448aff", "#ea80fc", "#ff5252",
    "#e040fb", "#69f0ae", "#40c4ff", "#b2ff59", "#ff4081",
]

_HERE = Path(__file__).resolve().parent
_BOUNDS_PATH = _HERE / "circuit_bounds.json"
_CORNERS_PATH = _HERE / "circuit_corners.json"


class OpenF1LiveSource(TelemetrySource):
    """Live telemetry source backed by the OpenF1 WebSocket feed."""

    def __init__(
        self,
        ws_url: str = DEFAULT_WS_URL,
        drivers_filter: set[int] | None = None,
        stop_event: threading.Event | None = None,
    ):
        self.ws_url = ws_url
        self.drivers_filter = drivers_filter
        self.stop_event = stop_event or threading.Event()
        self._bounds: dict[str, dict] = {}
        self._corners: dict[str, list[dict]] = {}

        self._prev_speed: dict[int, float] = {}
        self._prev_time: dict[int, float] = {}
        self._car_state: dict[int, dict] = {}

        self._circuit: str | None = None
        self._circuit_resolved = False
        self._adaptive_bounds: dict | None = None
        self.session_init_payload: dict | None = None

        self._load_lookups()

    @property
    def source_name(self) -> str:
        return "OpenF1 Live"

    def frames(self):
        frame_queue: queue.Queue = queue.Queue(maxsize=2048)

        # Emit initial session envelope so frontend clears stale demo/previous state
        self.session_init_payload = {
            "type": "session_init",
            "session": {
                "id": f"openf1-live-{int(time.time())}",
                "source": "openf1",
                "year": time.gmtime().tm_year,
                "track": "OpenF1 Live Session",
                "session_type": "LIVE",
                "session_name": "Live Telemetry",
                "total_laps": 0,
                "track_outline": [],
                "corners": [],
                "drivers": [],
            },
        }
        yield self.session_init_payload

        def _run_ws():
            ws = None
            try:
                ws = create_connection(self.ws_url, timeout=10)
                ws.send(json.dumps({"subscribe": ["car_data", "position", "lap_count"]}))
                print(f"[WS] Connected to OpenF1: {self.ws_url}")

                while not self.stop_event.is_set():
                    try:
                        ws.settimeout(0.5)
                        raw = ws.recv()
                    except Exception:
                        continue

                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    frame = self._process_message(msg)
                    if frame is not None:
                        try:
                            frame_queue.put(frame, timeout=1)
                        except queue.Full:
                            pass
            except Exception as e:
                print(f"[ERR] OpenF1 WebSocket error: {e}")
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass
                self.stop_event.set()
                try:
                    frame_queue.put(None, timeout=1)
                except queue.Full:
                    pass

        thread = threading.Thread(target=_run_ws, daemon=True)
        thread.start()

        while not self.stop_event.is_set():
            try:
                frame = frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if frame is None:
                break
            yield frame

        thread.join(timeout=2)

    def _load_lookups(self):
        if _BOUNDS_PATH.exists():
            self._bounds = json.loads(_BOUNDS_PATH.read_text(encoding="utf-8"))
        if _CORNERS_PATH.exists():
            self._corners = json.loads(_CORNERS_PATH.read_text(encoding="utf-8"))

    def _resolve_circuit(self, driver_state: dict) -> str | None:
        x = driver_state.get("x")
        y = driver_state.get("y")
        if x is None or y is None:
            return None
        for name, b in self._bounds.items():
            if b["min_x"] <= x <= b["max_x"] and b["min_y"] <= y <= b["max_y"]:
                return name
        return None

    def _process_message(self, msg: dict) -> dict | None:
        msg_type = msg.get("type", "")
        if msg_type == "car_data":
            return self._on_car_data(msg)
        if msg_type == "position":
            self._on_position(msg)
        elif msg_type == "lap_count":
            self._on_lap_count(msg)
        return None

    def _on_car_data(self, msg: dict) -> dict | None:
        driver = msg.get("driver_number")
        if driver is None:
            return None
        dnum = int(driver)
        if self.drivers_filter is not None and dnum not in self.drivers_filter:
            return None

        state = self._car_state.setdefault(dnum, {})
        state["rpm"] = msg.get("rpm", 0)
        state["speed"] = msg.get("speed", 0)
        state["gear"] = msg.get("n_gear", 0)
        state["throttle"] = msg.get("throttle", 0)
        state["brake"] = msg.get("brake", 0)
        state["drs"] = msg.get("drs", 0)

        now = time.time()
        prev_speed = self._prev_speed.get(dnum)
        prev_time = self._prev_time.get(dnum)
        g_force = 0.0

        if prev_speed is not None and prev_time is not None:
            dt = now - prev_time
            if 0 < dt < 1.0:
                accel_ms2 = ((state["speed"] / 3.6) - (prev_speed / 3.6)) / dt
                g_force = accel_ms2 / 9.81

        self._prev_speed[dnum] = state["speed"]
        self._prev_time[dnum] = now

        if not self._circuit_resolved and state.get("x") is not None:
            candidate = self._resolve_circuit(state)
            if candidate:
                self._circuit = candidate
                self._circuit_resolved = True
            else:
                self._circuit_resolved = True
                self._adaptive_bounds = {
                    "min_x": state.get("x", 0),
                    "max_x": state.get("x", 0) + 1,
                    "min_y": state.get("y", 0),
                    "max_y": state.get("y", 0) + 1,
                }
                self._circuit = "__adaptive__"

        raw_x = state.get("x", 0)
        raw_y = state.get("y", 0)
        if self._circuit == "__adaptive__" and self._adaptive_bounds is not None:
            self._adaptive_bounds["min_x"] = min(self._adaptive_bounds["min_x"], raw_x)
            self._adaptive_bounds["max_x"] = max(self._adaptive_bounds["max_x"], raw_x)
            self._adaptive_bounds["min_y"] = min(self._adaptive_bounds["min_y"], raw_y)
            self._adaptive_bounds["max_y"] = max(self._adaptive_bounds["max_y"], raw_y)

        bounds = self._get_bounds()
        norm_x, norm_y = normalise_coords(raw_x, raw_y, bounds)

        car_distance = state.get("distance", 0)
        corners = self._corners.get(self._circuit or "")
        turn = get_current_turn(car_distance, corners)

        return {
            "type": "telemetry",
            "driver": dnum,
            "colour": FALLBACK_COLOURS[(dnum - 1) % len(FALLBACK_COLOURS)],
            "abbreviation": str(dnum),
            "rpm": int(state.get("rpm", 0)),
            "speed": int(state.get("speed", 0)),
            "gear": int(state.get("gear", 0)),
            "throttle": int(state.get("throttle", 0)),
            "brake": int(state.get("brake", 0)),
            "drs": normalize_drs(state.get("drs", 0)),
            "g_force": round(g_force, 2),
            "x": round(norm_x, 5),
            "y": round(norm_y, 5),
            "lap": int(state.get("lap", 1)),
            "turn": turn,
            "distance": float(car_distance),
            "position": int(state.get("position", 0)),
            "compound": None,
            "tyre_life": None,
            "in_pit": False,
            "track_status": "1",
            "timestamp": round(now, 4),
        }

    def _on_position(self, msg: dict):
        driver = msg.get("driver_number")
        if driver is None:
            return
        state = self._car_state.setdefault(int(driver), {})
        state["x"] = msg.get("x", 0)
        state["y"] = msg.get("y", 0)
        state["date"] = msg.get("date", "")
        if "position" in msg:
            state["position"] = msg["position"]

    def _on_lap_count(self, msg: dict):
        driver = msg.get("driver_number")
        if driver is None:
            return
        state = self._car_state.setdefault(int(driver), {})
        state["lap"] = msg.get("current_lap", 1)

    def _get_bounds(self) -> dict:
        if self._circuit and self._circuit in self._bounds:
            return self._bounds[self._circuit]
        if self._circuit == "__adaptive__" and self._adaptive_bounds is not None:
            return self._adaptive_bounds
        return {"min_x": 0.0, "max_x": 1.0, "min_y": 0.0, "max_y": 1.0}
