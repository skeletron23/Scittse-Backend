"""Phase 6: Strict causal replay backtester & accuracy validator."""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any

from backend.pit_wall.config import get_config
from backend.pit_wall.gcp_clients import get_firestore_client
from backend.pit_wall.ops_monitor import get_ops_snapshot
from backend.pit_wall.replay_loader import load_causal_state, load_ground_truth
from backend.pit_wall.strategy import optimize_pit_strategy
from backend.pit_wall.telemetry_coach import analyze_driver_corners
from backend.pit_wall.tyre_model import TyreDegradationEngine, tyre_engine
from trainer.pirelli_compounds import estimate_fuel_burn_s_per_lap


def _persist_eval_to_firestore(eval_id: str, payload: dict[str, Any]) -> bool:
    client = get_firestore_client()
    if client is None:
        return False
    try:
        # Keep Firestore doc compact (summary + sampled timeline)
        client.collection("eval_runs").document(eval_id).set(payload)
        return True
    except Exception as exc:
        print(f"[PITWALL_WARN] Failed to persist eval_runs/{eval_id} ({type(exc).__name__}: {exc}).")
        return False


def validate_replay_for_driver(
    replay_file: str,
    driver: int,
    reference_driver: int | None = None,
    start_lap: int = 5,
    end_lap: int | None = None,
    step_laps: int = 3,
    persist_firestore: bool = True,
    engine: TyreDegradationEngine = tyre_engine,
) -> dict[str, Any]:
    """Run a strict causal replay evaluation comparing ML & strategy calls against real race truth."""
    t0 = time.perf_counter()
    engine.ensure_loaded()
    gt = load_ground_truth(replay_file)
    total_laps = int(gt["session"].get("total_laps", 52))
    actual_laps = sorted(gt["laps_by_driver"].get(driver, []), key=lambda x: int(x["lap"]))
    actual_by_lap = {int(l["lap"]): l for l in actual_laps}
    actual_pits = gt["pit_stops_by_driver"].get(driver, [])
    actual_stints = gt["stints_by_driver"].get(driver, [])
    fuel_rate = estimate_fuel_burn_s_per_lap(total_laps)

    last_lap = min(end_lap or total_laps, max(actual_by_lap.keys()) if actual_by_lap else total_laps)
    eval_laps = list(range(max(2, start_lap), max(2, last_lap) + 1, max(1, step_laps)))

    # Compute actual fuel-corrected deg relative to each stint's clean green baseline
    actual_deg_by_lap: dict[int, float] = {}
    for st in actual_stints:
        raw_slaps = [
            l for l in st["laps"]
            if l.get("time") and 45.0 <= l["time"] <= 180.0 and str(l.get("track_status", "1")) == "1"
        ]
        if len(raw_slaps) < 2:
            continue
        med_t = sorted(l["time"] for l in raw_slaps)[len(raw_slaps) // 2]
        slaps = [l for l in raw_slaps if abs(l["time"] - med_t) <= 5.0]
        if len(slaps) < 2:
            continue
        fc = [l["time"] - fuel_rate * max(0, total_laps - int(l["lap"])) for l in slaps]
        open_slice = sorted(fc[: min(5, len(fc))])
        base = open_slice[min(1, len(open_slice) - 1)] if len(open_slice) >= 3 else open_slice[0]
        for l, v in zip(slaps, fc):
            actual_deg_by_lap[int(l["lap"])] = max(-0.5, min(3.5, v - base))

    timeline: list[dict[str, Any]] = []
    sq_errs: list[float] = []
    abs_errs: list[float] = []
    pit_lap_errors: list[int] = []
    compound_matches = 0
    compound_checked = 0

    for lap in eval_laps:
        state = load_causal_state(replay_file, up_to_lap=lap)
        stint = state.get_driver_stint_summary(driver)
        stint_times = [
            l["time"] for l in state.completed_laps.get(driver, [])
            if l.get("compound") == stint["compound"] and l.get("time")
        ]
        tyre = engine.analyze_stint(
            state.year, state.track_name, stint["compound"], stint["tyre_life"],
            stint["stint_number"], lap, total_laps, stint_times,
            fuel_burn_s_per_lap=fuel_rate,
        )
        strat = optimize_pit_strategy(state, driver, engine, tyre)
        coach = analyze_driver_corners(state, driver, reference_driver=reference_driver, top_n=3)
        ops = get_ops_snapshot(state, driver, tyre, strat, coach)

        # ML error against actual lap degradation if clean next lap exists
        actual_deg = actual_deg_by_lap.get(lap)
        pred_deg = tyre["deg_now_s"]["p50"]
        if actual_deg is not None and abs(actual_deg) <= 3.5:
            err = pred_deg - actual_deg
            abs_errs.append(abs(err))
            sq_errs.append(err * err)

        # Strategy comparison against next actual pit stop
        next_actual = next((p for p in actual_pits if p["lap"] >= lap - 1), None)
        pit_err = None
        comp_match = None
        if next_actual and strat.get("optimal_pit_lap") is not None:
            pit_err = int(strat["optimal_pit_lap"]) - int(next_actual["lap"])
            if abs(next_actual["lap"] - lap) <= 6:
                pit_lap_errors.append(abs(pit_err))
                if next_actual.get("out_compound"):
                    compound_checked += 1
                    comp_match = strat["target_compound"] == next_actual["out_compound"]
                    if comp_match:
                        compound_matches += 1

        timeline.append({
            "lap": lap,
            "compound": stint["compound"],
            "tyre_life": stint["tyre_life"],
            "tyre_health_pct": tyre["tyre_health_pct"],
            "pred_deg_s": pred_deg,
            "actual_deg_s": round(actual_deg, 3) if actual_deg is not None else None,
            "cliff_prob": tyre["cliff_probability_next_2l"],
            "rec_action": strat["recommended_action"],
            "rec_pit_lap": strat["optimal_pit_lap"],
            "rec_compound": strat["target_compound"],
            "crossover": strat["crossover"]["signal"],
            "actual_next_pit_lap": next_actual["lap"] if next_actual else None,
            "actual_next_compound": next_actual.get("out_compound") if next_actual else None,
            "pit_lap_error": pit_err,
            "compound_match": comp_match,
            "top_loss_corner": coach["top_loss_corners"][0]["label"] if coach.get("top_loss_corners") else None,
            "triggers": [t["type"] for t in ops["triggers"]],
        })

    ml_mae = round(sum(abs_errs) / len(abs_errs), 4) if abs_errs else None
    ml_rmse = round(math.sqrt(sum(sq_errs) / len(sq_errs)), 4) if sq_errs else None
    pit_mae = round(sum(pit_lap_errors) / len(pit_lap_errors), 2) if pit_lap_errors else None
    pit_within_2 = (
        round(sum(1 for e in pit_lap_errors if e <= 2) / len(pit_lap_errors), 3)
        if pit_lap_errors
        else None
    )
    comp_match_rate = round(compound_matches / compound_checked, 3) if compound_checked else None

    eval_id = f"{replay_file.replace('.jsonl.gz', '')}_d{driver}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    report = {
        "eval_id": eval_id,
        "session_id": gt["session"].get("id", replay_file),
        "driver": driver,
        "model_version": engine.meta.get("version", "fallback"),
        "laps_evaluated": len(timeline),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "metrics": {
            "ml_deg_mae_s": ml_mae,
            "ml_deg_rmse_s": ml_rmse,
            "ml_samples": len(abs_errs),
            "pit_timing_mae_laps": pit_mae,
            "pit_within_2_laps_rate": pit_within_2,
            "compound_match_rate": comp_match_rate,
            "actual_pit_stops_count": len(actual_pits),
        },
        "actual_pit_stops": actual_pits,
        "actual_stints": [
            {"stint": s["stint"], "compound": s["compound"], "start_lap": s["start_lap"], "end_lap": s["end_lap"]}
            for s in actual_stints
        ],
        "timeline": timeline,
    }

    if persist_firestore:
        fs_summary = {k: v for k, v in report.items() if k != "timeline"}
        fs_summary["created_at"] = datetime.now(timezone.utc).isoformat()
        report["persisted_firestore"] = _persist_eval_to_firestore(eval_id, fs_summary)

    return report
