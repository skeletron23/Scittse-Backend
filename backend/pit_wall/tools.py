"""LangChain @tool suite (10 grounded tools) for the Pit Wall Race Engineer."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.pit_wall.ops_monitor import get_ops_snapshot
from backend.pit_wall.rag import rag_store
from backend.pit_wall.replay_loader import load_ground_truth
from backend.pit_wall.state import RaceState
from backend.pit_wall.strategy import detect_crossover_conditions, optimize_pit_strategy as run_pit_strategy
from backend.pit_wall.telemetry_coach import analyze_driver_corners, pick_reference_driver
from backend.pit_wall.tyre_model import TyreDegradationEngine, tyre_engine
from trainer.pirelli_compounds import estimate_fuel_burn_s_per_lap


def build_pitwall_tools(
    state: RaceState,
    driver: int,
    reference_driver: int | None,
    plan_holder: dict[str, Any],
    replay_file: str | None = None,
    audit_mode_allowed: bool = False,
    engine: TyreDegradationEngine = tyre_engine,
) -> list:
    """Build strictly causal LangChain tools bound to the active driver's RaceState."""

    def _compute_tyre() -> dict[str, Any]:
        stint = state.get_driver_stint_summary(driver)
        cur_comp = stint["compound"]
        stint_times = [
            l["time"] for l in state.completed_laps.get(driver, [])
            if l.get("compound") == cur_comp and l.get("time")
        ]
        fuel_rate = estimate_fuel_burn_s_per_lap(state.total_laps)
        return engine.analyze_stint(
            year=state.year,
            track_name=state.track_name,
            compound=cur_comp,
            tyre_life=stint["tyre_life"],
            stint_number=stint["stint_number"],
            current_lap=state.current_lap,
            total_laps=state.total_laps,
            stint_lap_times=stint_times,
            fuel_burn_s_per_lap=fuel_rate,
        )

    @tool
    def get_race_context() -> dict[str, Any]:
        """Get live position, gaps ahead/behind, closing rate, DRS window, track status, and active triggers."""
        tyre_res = _compute_tyre()
        strat_res = run_pit_strategy(state, driver, engine, tyre_res)
        ops = get_ops_snapshot(state, driver, tyre_res, strat_res)
        stint = state.get_driver_stint_summary(driver)
        return {
            "session": state.session_id,
            "track": state.track_name,
            "current_lap": state.current_lap,
            "total_laps": state.total_laps,
            "active_plan": plan_holder.get("active_plan", "PLAN A"),
            "driver": stint,
            "ops": ops,
        }

    @tool
    def analyze_corner_deltas(top_n: int = 5) -> dict[str, Any]:
        """Compare the driver's latest lap corner by corner against the reference driver to find time loss and root causes."""
        res = analyze_driver_corners(state, driver, reference_driver=reference_driver, top_n=max(1, min(10, top_n)))
        # Trim full list slightly for compact LLM context
        return {k: v for k, v in res.items() if k != "all_corners"}

    @tool
    def get_corner_telemetry_trace(corner_number: int) -> dict[str, Any]:
        """Inspect braking onset, apex speed, exit speed, and throttle pickup for a single corner number."""
        res = analyze_driver_corners(state, driver, reference_driver=reference_driver, top_n=20)
        if not res.get("available"):
            return res
        match = next((c for c in res.get("all_corners", []) if c["corner"] == int(corner_number)), None)
        if match is None:
            return {"found": False, "corner": corner_number, "reason": "Corner number not found in current lap."}
        return {"found": True, "driver_lap": res["driver_lap"], "reference": res["reference_abbrev"], **match}

    @tool
    def predict_tyre_degradation() -> dict[str, Any]:
        """Run the cloud-trained ML tyre degradation models (P10/P50/P90, cliff probability, health %, forward curve)."""
        res = _compute_tyre()
        return {
            **res,
            "forward_curve": res["forward_curve"][:10],  # compact 10-lap horizon for LLM
        }

    @tool
    def optimize_pit_strategy() -> dict[str, Any]:
        """Evaluate pit now vs stay out, optimal pit window, compound choice (2-compound dry rule), SC/VSC, undercut, and rejoin traffic."""
        tyre_res = _compute_tyre()
        return run_pit_strategy(state, driver, engine, tyre_res)

    @tool
    def check_crossover_conditions() -> dict[str, Any]:
        """Detect wet/dry crossover shifts across the field even when track status remains GREEN."""
        return detect_crossover_conditions(state)

    @tool
    def get_car_management_advisories() -> dict[str, Any]:
        """Return telemetry-inferred fuel lift-and-coast, ERS clipping proxy, and out-lap warm-up advisories."""
        ops = get_ops_snapshot(state, driver)
        return {
            "note": "Inferred proxies from speed/throttle/gap telemetry (no raw fuel/ERS/brake-temp sensors in replay).",
            "advisories": ops["car_mgmt_proxies"],
        }

    @tool
    def query_race_handbook(question: str) -> dict[str, Any]:
        """Search the RAG race handbook (FIA sporting rules, tyre playbook, radio protocol, circuit guides, past debriefs)."""
        return rag_store.search(question, k=3)

    @tool
    def update_strategy_plan(plan: str, target_lap: int | None = None, target_compound: str | None = None, reason: str = "") -> dict[str, Any]:
        """Update the driver's active race strategy plan (PLAN A, PLAN B, or PLAN C)."""
        norm = plan.strip().upper()
        if norm not in ("PLAN A", "PLAN B", "PLAN C"):
            norm = "PLAN B"
        plan_holder["active_plan"] = norm
        plan_holder["notes"] = {
            "target_lap": target_lap,
            "target_compound": target_compound.upper() if target_compound else None,
            "reason": reason,
            "updated_at_lap": state.current_lap,
        }
        return {"updated": True, "active_plan": norm, **plan_holder["notes"]}

    @tool
    def compare_with_actual_outcome() -> dict[str, Any]:
        """Post-hoc audit tool comparing current recommendation against actual race pit stops. Blocked in causal mode."""
        if not audit_mode_allowed:
            return {"blocked": True, "reason": "Causal replay mode forbids accessing future race outcomes."}
        if not replay_file:
            return {"blocked": True, "reason": "No replay_file specified for ground-truth lookup."}
        gt = load_ground_truth(replay_file)
        return {
            "driver": driver,
            "actual_pit_stops": gt["pit_stops_by_driver"].get(driver, []),
            "actual_stints": [
                {"stint": s["stint"], "compound": s["compound"], "start_lap": s["start_lap"], "end_lap": s["end_lap"]}
                for s in gt["stints_by_driver"].get(driver, [])
            ],
        }

    return [
        get_race_context,
        analyze_corner_deltas,
        get_corner_telemetry_trace,
        predict_tyre_degradation,
        optimize_pit_strategy,
        check_crossover_conditions,
        get_car_management_advisories,
        query_race_handbook,
        update_strategy_plan,
        compare_with_actual_outcome,
    ]
