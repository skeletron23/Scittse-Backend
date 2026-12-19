"""Strictly causal in-memory RaceState accumulator for real-time Pit Wall analysis."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any


class RaceState:
    """Tracks live session state using ONLY frames/events observed so far."""

    def __init__(self, trace_laps_kept: int = 2) -> None:
        self.trace_laps_kept = trace_laps_kept
        self.session_meta: dict[str, Any] = {}
        self.drivers_meta: dict[int, dict[str, Any]] = {}
        self.corners: list[dict[str, Any]] = []
        self.total_laps: int = 52
        self.track_name: str = ""
        self.year: int = 2024
        self.session_id: str = ""

        self.track_status: str = "1"
        self.track_status_label: str = "GREEN"
        self.status_history: list[dict[str, Any]] = []

        self.current_lap: int = 1
        self.leader_last_ts: float | None = None

        # Per-driver live telemetry & history
        self.latest_frame: dict[int, dict[str, Any]] = {}
        self.completed_laps: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.seen_lap_nums: dict[int, set[int]] = defaultdict(set)
        self.stint_history: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.pit_stops: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self.compounds_used: dict[int, set[str]] = defaultdict(set)

        # In-lap edge tracking
        self._prev_in_pit: dict[int, bool] = {}
        self._prev_compound: dict[int, str] = {}

        # Per-driver distance-indexed telemetry trace for the last `trace_laps_kept` laps
        # { driver: { lap_num: [ {distance, speed, throttle, brake, gear, rpm, drs, g_force, turn, timestamp} ] } }
        self.lap_traces: dict[int, dict[int, list[dict[str, Any]]]] = defaultdict(dict)

        # Rolling lap-end timestamps for gap calculation
        self.lap_crossing_ts: dict[int, dict[int, float]] = defaultdict(dict)  # { lap: { driver: ts } }

        # Radio / alert dedup memory
        self.last_trigger_lap: dict[str, int] = {}

    def on_session_init(self, envelope: dict[str, Any]) -> None:
        s = envelope.get("session", envelope)
        self.session_meta = s
        self.session_id = str(s.get("id", ""))
        self.track_name = str(s.get("track", ""))
        self.year = int(s.get("year", 2024))
        self.total_laps = max(1, int(s.get("total_laps", 52)))
        self.corners = sorted(
            [c for c in (s.get("corners") or []) if c.get("distance") is not None],
            key=lambda c: float(c["distance"]),
        )
        self.drivers_meta = {
            int(d["driver"]): d for d in (s.get("drivers") or []) if d.get("driver") is not None
        }

    def on_track_status(self, envelope: dict[str, Any]) -> None:
        code = str(envelope.get("status", "1"))
        label = str(envelope.get("label", "GREEN"))
        self.track_status = code
        self.track_status_label = label
        self.status_history.append({
            "status": code,
            "label": label,
            "timestamp": float(envelope.get("timestamp", 0.0)),
            "lap": self.current_lap,
        })

    def on_lap_complete(self, msg: dict[str, Any]) -> None:
        d = int(msg.get("driver", -1))
        lap = int(msg.get("lap", 0))
        if d < 0 or lap <= 0 or lap in self.seen_lap_nums[d]:
            return
        self.seen_lap_nums[d].add(lap)
        comp = str(msg.get("compound")).upper() if msg.get("compound") else self._prev_compound.get(d)
        if comp:
            self.compounds_used[d].add(comp)
        rec = {
            "lap": lap,
            "time": float(msg["time"]) if msg.get("time") is not None else None,
            "s1": float(msg["s1"]) if msg.get("s1") is not None else None,
            "s2": float(msg["s2"]) if msg.get("s2") is not None else None,
            "s3": float(msg["s3"]) if msg.get("s3") is not None else None,
            "compound": comp,
            "is_pb": bool(msg.get("is_pb", False)),
            "track_status": self.track_status,
        }
        self.completed_laps[d].append(rec)
        self.completed_laps[d].sort(key=lambda x: x["lap"])

        # Update stint history
        if comp:
            stints = self.stint_history[d]
            if not stints or stints[-1]["compound"] != comp:
                stints.append({
                    "stint": len(stints) + 1,
                    "compound": comp,
                    "start_lap": lap,
                    "end_lap": lap,
                })
            else:
                stints[-1]["end_lap"] = lap

    def on_telemetry(self, frame: dict[str, Any]) -> None:
        d = int(frame.get("driver", -1))
        if d < 0:
            return
        lap = max(1, int(frame.get("lap", 1)))
        ts = float(frame.get("timestamp", 0.0))
        prev = self.latest_frame.get(d)
        if prev is not None and int(prev.get("lap", 1)) < lap:
            self.lap_crossing_ts[lap - 1][d] = ts

        self.latest_frame[d] = frame
        if lap > self.current_lap:
            self.current_lap = lap
        if self.leader_last_ts is None or ts > self.leader_last_ts:
            self.leader_last_ts = ts

        # Track pit entry and compound change edges
        in_pit = bool(frame.get("in_pit", False))
        comp = str(frame["compound"]).upper() if frame.get("compound") else None
        if comp:
            self.compounds_used[d].add(comp)

        if d in self._prev_in_pit and not self._prev_in_pit[d] and in_pit:
            self.pit_stops[d].append({
                "lap": lap,
                "in_compound": self._prev_compound.get(d) or comp,
                "out_compound": None,
                "timestamp": ts,
            })
        if d in self._prev_compound and comp and comp != self._prev_compound[d]:
            if self.pit_stops[d] and self.pit_stops[d][-1]["out_compound"] is None:
                self.pit_stops[d][-1]["out_compound"] = comp

        self._prev_in_pit[d] = in_pit
        if comp:
            self._prev_compound[d] = comp

        # Keep compact per-lap trace (skip pit lane samples)
        traces = self.lap_traces[d]
        bucket = traces.get(lap)
        if bucket is None:
            bucket = []
            traces[lap] = bucket
            # Evict oldest laps beyond window
            if len(traces) > self.trace_laps_kept + 1:
                for old_lap in sorted(traces.keys())[:-self.trace_laps_kept - 1]:
                    traces.pop(old_lap, None)
        bucket.append({
            "distance": float(frame.get("distance", 0.0)),
            "speed": float(frame.get("speed", 0.0)),
            "throttle": float(frame.get("throttle", 0.0)),
            "brake": float(frame.get("brake", 0.0)),
            "gear": int(frame.get("gear", 0)),
            "rpm": int(frame.get("rpm", 0)),
            "drs": int(frame.get("drs", 0)),
            "g_force": float(frame.get("g_force", 0.0)),
            "turn": str(frame.get("turn", "Straight")),
            "timestamp": ts,
        })

    def get_standings(self) -> list[dict[str, Any]]:
        """Compute current race order & gap estimates using causal telemetry."""
        if not self.latest_frame:
            return []
        entries = list(self.latest_frame.values())
        entries.sort(
            key=lambda f: (
                int(f.get("lap", 1)),
                float(f.get("distance", 0.0)),
                -int(f.get("position", 99) or 99),
            ),
            reverse=True,
        )
        # Compute approximate gap to leader using progress & rolling avg lap pace (stable!)
        track_len_m = self._estimate_track_length_m()
        ref_speed_ms = self._estimate_avg_speed_ms()
        leader = entries[0]
        leader_prog = int(leader.get("lap", 1)) * track_len_m + float(leader.get("distance", 0.0))

        rows = []
        for idx, f in enumerate(entries):
            d = int(f["driver"])
            prog = int(f.get("lap", 1)) * track_len_m + float(f.get("distance", 0.0))
            dist_behind = max(0.0, leader_prog - prog)
            gap_s = 0.0 if idx == 0 else dist_behind / ref_speed_ms
            rows.append({
                "pos": idx + 1,
                "driver": d,
                "abbreviation": f.get("abbreviation", str(d)),
                "lap": int(f.get("lap", 1)),
                "distance": float(f.get("distance", 0.0)),
                "gap_to_leader_s": round(gap_s, 3),
                "compound": f.get("compound"),
                "tyre_life": f.get("tyre_life"),
                "in_pit": bool(f.get("in_pit", False)),
                "drs": int(f.get("drs", 0)),
                "speed": int(f.get("speed", 0)),
            })
        return rows

    def _estimate_track_length_m(self) -> float:
        max_d = 0.0
        for traces in self.lap_traces.values():
            for samples in traces.values():
                if samples and samples[-1]["distance"] > max_d:
                    max_d = samples[-1]["distance"]
        if max_d > 2500.0:
            return max_d
        if self.corners:
            return float(self.corners[-1]["distance"]) + 600.0
        return 5500.0

    def _estimate_avg_speed_ms(self) -> float:
        times = []
        for laps in self.completed_laps.values():
            for l in laps[-5:]:
                t = l.get("time")
                if t and 45.0 <= t <= 160.0:
                    times.append(t)
        if times:
            med_lap = sorted(times)[len(times) // 2]
            return max(30.0, self._estimate_track_length_m() / med_lap)
        return 58.0

    def get_driver_stint_summary(self, driver: int) -> dict[str, Any]:
        frame = self.latest_frame.get(driver, {})
        laps = self.completed_laps.get(driver, [])
        stints = self.stint_history.get(driver, [])
        comp = str(frame.get("compound") or (stints[-1]["compound"] if stints else "MEDIUM")).upper()
        tyre_life = frame.get("tyre_life")
        if tyre_life is None and stints:
            tyre_life = max(1, int(frame.get("lap", self.current_lap)) - stints[-1]["start_lap"] + 1)
        return {
            "driver": driver,
            "abbreviation": frame.get("abbreviation", self.drivers_meta.get(driver, {}).get("abbreviation", str(driver))),
            "team": self.drivers_meta.get(driver, {}).get("team", "Unknown"),
            "stint_number": len(stints) if stints else 1,
            "compound": comp,
            "tyre_life": max(1, int(tyre_life or 1)),
            "compounds_used": sorted(self.compounds_used.get(driver, set())),
            "pit_count": len(self.pit_stops.get(driver, [])),
            "completed_laps_count": len(laps),
            "last_lap_time_s": laps[-1]["time"] if laps else None,
        }

    def get_last_complete_trace(self, driver: int, max_lap: int | None = None) -> tuple[int | None, list[dict[str, Any]]]:
        traces = self.lap_traces.get(driver, {})
        candidates = [
            ln for ln, pts in traces.items()
            if len(pts) >= 40 and (max_lap is None or ln <= max_lap)
        ]
        if not candidates:
            return None, []
        best_lap = max(candidates)
        return best_lap, sorted(traces[best_lap], key=lambda p: p["distance"])
