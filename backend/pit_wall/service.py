"""Singleton PitWallService coordinating live RaceState, LangGraph agent & WS fan-out."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any

from backend.pit_wall.config import get_config
from backend.pit_wall.gcp_clients import get_firestore_client
from backend.pit_wall.graph import get_checkpointer, run_pitwall_agent
from backend.pit_wall.ops_monitor import get_ops_snapshot
from backend.pit_wall.rag import rag_store
from backend.pit_wall.replay_loader import load_causal_state
from backend.pit_wall.state import RaceState
from backend.pit_wall.strategy import optimize_pit_strategy
from backend.pit_wall.telemetry_coach import analyze_driver_corners
from backend.pit_wall.tyre_model import tyre_engine
from backend.pit_wall.validator import validate_replay_for_driver
from trainer.pirelli_compounds import estimate_fuel_burn_s_per_lap


class PitWallService:
    """Thread-safe service hooked lightly into StreamManager & serving /api/pitwall/*."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: set[asyncio.Queue] = set()

        self.state = RaceState()
        self.active_driver: int | None = None
        self.reference_driver: int | None = None
        self.plan_holder: dict[str, Any] = {"active_plan": "PLAN A", "notes": {}}
        self.radio_log: deque[dict[str, Any]] = deque(maxlen=100)
        self._last_trigger_key_lap: dict[str, int] = {}
        self._busy_radio = False

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=128)
        self._clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._clients.discard(q)

    def _broadcast_async(self, payload: dict[str, Any]) -> None:
        for q in list(self._clients):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _broadcast(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._broadcast_async, payload)

    # ── Lightweight StreamManager Hooks (never block 20 Hz telemetry!) ──
    def on_session_init(self, envelope: dict[str, Any]) -> None:
        with self._lock:
            self.state = RaceState()
            self.state.on_session_init(envelope)
            self.plan_holder = {"active_plan": "PLAN A", "notes": {}}
            self.radio_log.clear()
            self._last_trigger_key_lap.clear()
            drivers = list(self.state.drivers_meta.keys())
            if self.active_driver not in self.state.drivers_meta:
                self.active_driver = drivers[0] if drivers else None

    def on_track_status(self, envelope: dict[str, Any]) -> None:
        self.state.on_track_status(envelope)
        status = str(envelope.get("status", "1"))
        if status in ("4", "5", "6") and self.active_driver is not None:
            self._maybe_emit_proactive_async({"type": f"STATUS_{status}", "urgency": "CRITICAL", "detail": f"Track status changed to {envelope.get('label', status)}."})

    def on_lap_complete(self, msg: dict[str, Any]) -> None:
        self.state.on_lap_complete(msg)
        d = int(msg.get("driver", -1))
        if self.active_driver is not None and d == self.active_driver:
            self._maybe_emit_proactive_async(None)

    def on_telemetry(self, frame: dict[str, Any]) -> None:
        self.state.on_telemetry(frame)

    def _maybe_emit_proactive_async(self, forced_trigger: dict[str, str] | None) -> None:
        if self._busy_radio or self.active_driver is None:
            return
        self._busy_radio = True
        drv = self.active_driver
        ref = self.reference_driver

        def _worker():
            try:
                briefing = self._compute_briefing(self.state, drv, ref)
                self._broadcast({"type": "pitwall_update", "driver": drv, "lap": self.state.current_lap, "tyre_health_pct": briefing["tyres"]["tyre_health_pct"], "cliff_lap_est": briefing["tyres"]["cliff_lap_estimate"], "pit_window": briefing["strategy"]["pit_window"], "recommended_action": briefing["strategy"]["recommended_action"], "active_plan": self.plan_holder["active_plan"], "top_loss_corners": briefing["coaching"].get("top_loss_corners", [])[:3]})

                triggers = briefing["ops"].get("triggers", [])
                chosen = forced_trigger or (triggers[0] if triggers else None)
                if not chosen:
                    return
                key = f"{drv}:{chosen['type']}"
                if self._last_trigger_key_lap.get(key) == self.state.current_lap:
                    return
                self._last_trigger_key_lap[key] = self.state.current_lap

                tx = run_pitwall_agent(
                    state=self.state,
                    driver=drv,
                    reference_driver=ref,
                    plan_holder=self.plan_holder,
                    mode="proactive",
                    trigger=chosen,
                )
                self._record_radio(drv, tx.model_dump(), mode="proactive", trigger_type=chosen.get("type", ""))
            except Exception:
                pass
            finally:
                self._busy_radio = False

        threading.Thread(target=_worker, daemon=True).start()

    def _record_radio(self, driver: int, tx_dict: dict[str, Any], mode: str, trigger_type: str = "") -> dict[str, Any]:
        entry = {
            "id": str(uuid.uuid4())[:12],
            "session_id": self.state.session_id,
            "driver": driver,
            "lap": self.state.current_lap,
            "mode": mode,
            "trigger_type": trigger_type,
            "timestamp": round(time.time(), 3),
            **tx_dict,
        }
        self.radio_log.append(entry)
        self._broadcast({"type": "pitwall_radio", **entry})
        # Best-effort Firestore log (non-blocking)
        self._persist_radio_async(entry)
        return entry

    def _persist_radio_async(self, entry: dict[str, Any]) -> None:
        cfg = get_config()
        if not cfg.gcp_project_id:
            return

        def _write():
            client = get_firestore_client()
            if client is None:
                return
            try:
                client.collection("radio_transmissions").document(entry["id"]).set({
                    **entry,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                })
            except Exception as exc:
                print(f"[PITWALL_WARN] Failed to persist radio_transmissions/{entry['id']} ({type(exc).__name__}: {exc}).")

        threading.Thread(target=_write, daemon=True).start()

    # ── Core Operations ──
    def get_status(self) -> dict[str, Any]:
        cfg = get_config()
        tyre_engine.ensure_loaded()
        _, ck_mode = get_checkpointer()
        return {
            "session_id": self.state.session_id or None,
            "track": self.state.track_name or None,
            "current_lap": self.state.current_lap if self.state.session_id else 0,
            "total_laps": self.state.total_laps if self.state.session_id else 0,
            "active_driver": self.active_driver,
            "reference_driver": self.reference_driver,
            "active_plan": self.plan_holder.get("active_plan", "PLAN A"),
            "model_version": tyre_engine.meta.get("version", "fallback"),
            "llm_model": cfg.llm_model,
            "llm_provider": "google_genai" if cfg.gemini_api_key else ("vertexai" if cfg.gcp_project_id else "none"),
            "llm_location": cfg.llm_location,
            "llm_enabled": bool(cfg.gemini_api_key or cfg.gcp_project_id),
            "checkpointer": ck_mode,
            "radio_count": len(self.radio_log),
            "connected_clients": len(self._clients),
        }

    def select_driver(self, driver: int, reference_driver: int | None = None) -> dict[str, Any]:
        with self._lock:
            self.active_driver = int(driver)
            self.reference_driver = int(reference_driver) if reference_driver is not None else None
        self._broadcast({
            "type": "pitwall_plan_change",
            "driver": self.active_driver,
            "active_plan": self.plan_holder.get("active_plan", "PLAN A"),
        })
        return {
            "active_driver": self.active_driver,
            "reference_driver": self.reference_driver,
            "active_plan": self.plan_holder.get("active_plan", "PLAN A"),
            "session_id": self.state.session_id or None,
        }

    def _compute_briefing(self, state: RaceState, driver: int, ref_driver: int | None) -> dict[str, Any]:
        stint = state.get_driver_stint_summary(driver)
        stint_times = [
            l["time"] for l in state.completed_laps.get(driver, [])
            if l.get("compound") == stint["compound"] and l.get("time")
        ]
        tyres = tyre_engine.analyze_stint(
            year=state.year,
            track_name=state.track_name,
            compound=stint["compound"],
            tyre_life=stint["tyre_life"],
            stint_number=stint["stint_number"],
            current_lap=state.current_lap,
            total_laps=state.total_laps,
            stint_lap_times=stint_times,
            fuel_burn_s_per_lap=estimate_fuel_burn_s_per_lap(state.total_laps),
        )
        strategy = optimize_pit_strategy(state, driver, tyre_engine, tyres)
        coaching = analyze_driver_corners(state, driver, reference_driver=ref_driver)
        ops = get_ops_snapshot(state, driver, tyres, strategy, coaching)
        return {
            "session_id": state.session_id,
            "track": state.track_name,
            "year": state.year,
            "current_lap": state.current_lap,
            "total_laps": state.total_laps,
            "active_plan": self.plan_holder.get("active_plan", "PLAN A"),
            "driver": stint,
            "tyres": tyres,
            "strategy": strategy,
            "coaching": coaching,
            "ops": ops,
        }

    def get_briefing(self, driver: int | None = None, replay_file: str | None = None, lap: int | None = None) -> dict[str, Any]:
        target = driver or self.active_driver
        if replay_file and lap and target:
            st = load_causal_state(replay_file, up_to_lap=lap)
            return self._compute_briefing(st, target, self.reference_driver)
        if not self.state.session_id or target is None:
            return {"available": False, "reason": "No active replay session or driver selected."}
        data = self._compute_briefing(self.state, target, self.reference_driver)
        data["available"] = True
        data["radio_recent"] = list(self.radio_log)[-10:]
        return data

    def chat(
        self,
        question: str,
        driver: int | None = None,
        reference_driver: int | None = None,
        replay_file: str | None = None,
        lap: int | None = None,
    ) -> dict[str, Any]:
        target = driver or self.active_driver or 1
        ref = reference_driver if reference_driver is not None else self.reference_driver
        if replay_file and lap:
            st = load_causal_state(replay_file, up_to_lap=lap)
            plan_holder = {"active_plan": "PLAN A", "notes": {}}
        else:
            st = self.state
            plan_holder = self.plan_holder

        if not st.session_id:
            return {
                "urgency": "INFO",
                "category": "OPS",
                "message": "Start a replay stream (or pass replay_file and lap) so I can pull live telemetry for your driver.",
                "recommended_action": "NONE",
                "active_plan": plan_holder.get("active_plan", "PLAN A"),
                "confidence": 1.0,
                "evidence_used": [],
                "fallback": True,
            }

        prev_plan = plan_holder.get("active_plan")
        tx = run_pitwall_agent(
            state=st,
            driver=target,
            reference_driver=ref,
            plan_holder=plan_holder,
            mode="chat",
            question=question,
            replay_file=replay_file,
        )
        tx_dict = tx.model_dump()
        if replay_file is None:
            self._record_radio(target, tx_dict, mode="chat", trigger_type="USER_CHAT")
            if plan_holder.get("active_plan") != prev_plan:
                self._broadcast({
                    "type": "pitwall_plan_change",
                    "driver": target,
                    "active_plan": plan_holder.get("active_plan"),
                })
        return tx_dict

    def validate(
        self,
        replay_file: str,
        driver: int,
        reference_driver: int | None = None,
        start_lap: int = 5,
        end_lap: int | None = None,
        step_laps: int = 2,
        persist_firestore: bool = True,
    ) -> dict[str, Any]:
        return validate_replay_for_driver(
            replay_file=replay_file,
            driver=driver,
            reference_driver=reference_driver,
            start_lap=start_lap,
            end_lap=end_lap,
            step_laps=step_laps,
            persist_firestore=persist_firestore,
        )

    def create_debrief(
        self,
        replay_file: str,
        driver: int,
        reference_driver: int | None = None,
        index_to_rag: bool = True,
        persist_firestore: bool = True,
    ) -> dict[str, Any]:
        """Generate a structured post-race engineering debrief & optionally index into RAG."""
        val = validate_replay_for_driver(
            replay_file=replay_file,
            driver=driver,
            reference_driver=reference_driver,
            start_lap=5,
            end_lap=None,
            step_laps=4,
            persist_firestore=persist_firestore,
        )
        m = val["metrics"]
        stints_txt = ", ".join(
            f"S{s['stint']}:{s['compound']}(L{s['start_lap']}-{s['end_lap']})"
            for s in val["actual_stints"]
        ) or "none"
        pits_txt = ", ".join(
            f"L{p['lap']} {p.get('in_compound', '?')}->{p.get('out_compound', '?')}"
            for p in val["actual_pit_stops"]
        ) or "none"
        summary = (
            f"[Post-Race Debrief — {val['session_id']} Driver #{driver}]\n"
            f"Model: {val['model_version']} | Laps evaluated: {val['laps_evaluated']}\n"
            f"Actual stints: {stints_txt}\n"
            f"Actual pit stops: {pits_txt}\n"
            f"ML deg MAE: {m['ml_deg_mae_s']}s (RMSE {m['ml_deg_rmse_s']}s, n={m['ml_samples']})\n"
            f"Pit timing MAE: {m['pit_timing_mae_laps']} laps "
            f"(within ±2L: {m['pit_within_2_laps_rate']}, compound match: {m['compound_match_rate']})."
        )
        indexed = False
        if index_to_rag:
            indexed = rag_store.index_debrief(
                session_id=val["session_id"],
                driver=driver,
                summary=summary,
                metadata={
                    "eval_id": val["eval_id"],
                    "model_version": val["model_version"],
                    "replay_file": replay_file,
                },
            )
        return {
            "eval_id": val["eval_id"],
            "session_id": val["session_id"],
            "driver": driver,
            "summary": summary,
            "metrics": m,
            "actual_stints": val["actual_stints"],
            "actual_pit_stops": val["actual_pit_stops"],
            "indexed_to_rag": indexed,
            "persisted_firestore": val.get("persisted_firestore", False),
        }

    def get_model_metrics(self) -> dict[str, Any]:
        tyre_engine.ensure_loaded()
        return tyre_engine.meta or {"available": False, "reason": "No model metadata loaded."}

    def list_eval_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        client = get_firestore_client()
        if client is None:
            return []
        try:
            from google.cloud import firestore

            docs = client.collection("eval_runs").order_by("created_at", direction=firestore.Query.DESCENDING).limit(limit).stream()
            return [d.to_dict() for d in docs]
        except Exception as exc:
            print(f"[PITWALL_WARN] Failed to list eval_runs ({type(exc).__name__}: {exc}).")
            return []


pit_wall_service = PitWallService()
