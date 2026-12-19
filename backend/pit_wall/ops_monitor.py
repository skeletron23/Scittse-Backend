"""Race Engineer operations monitor: gaps, DRS, traffic, PU/fuel proxies & radio triggers."""

from __future__ import annotations

from typing import Any

from backend.pit_wall.state import RaceState


def _closing_rate(state: RaceState, d_behind: int, d_ahead: int) -> tuple[float | None, float | None]:
    """Return (closing_rate_s_per_lap, est_laps_to_catch) using last 3 completed laps."""
    la = state.completed_laps.get(d_ahead, [])[-3:]
    lb = state.completed_laps.get(d_behind, [])[-3:]
    if len(la) < 2 or len(lb) < 2:
        return None, None
    ta = [l["time"] for l in la if l.get("time") and 45.0 <= l["time"] <= 160.0]
    tb = [l["time"] for l in lb if l.get("time") and 45.0 <= l["time"] <= 160.0]
    if not ta or not tb:
        return None, None
    rate = (sum(ta) / len(ta)) - (sum(tb) / len(tb))  # positive = behind is faster/closing
    return round(rate, 3), None


def _car_management_proxies(state: RaceState, driver: int) -> list[dict[str, str]]:
    """Telemetry-inferred PU / fuel / balance advisories (clearly labeled as proxies!)."""
    advisories: list[dict[str, str]] = []
    lap, trace = state.get_last_complete_trace(driver)
    if not trace or len(trace) < 40:
        return advisories

    # 1. ERS clipping proxy: sustained full throttle (>=95%) with flat/dropping speed above 285 km/h
    clip_count = 0
    for a, b in zip(trace, trace[1:]):
        if a["throttle"] >= 95 and b["throttle"] >= 95 and a["speed"] >= 285 and b["speed"] <= a["speed"] - 1.5 and b["brake"] < 5:
            clip_count += 1
    if clip_count >= 3:
        advisories.append({
            "type": "ERS_CLIP_PROXY",
            "note": "Inferred energy clipping on full-throttle straights — consider adjusting deploy mode / harvest zones.",
        })

    # 2. Lift-and-coast fuel management proxy: when comfortably clear (>4s gap both ways)
    stint = state.get_driver_stint_summary(driver)
    standings = state.get_standings()
    idx = next((i for i, r in enumerate(standings) if r["driver"] == driver), None)
    if idx is not None and stint["completed_laps_count"] >= 5:
        gap_ahead = (standings[idx]["gap_to_leader_s"] - standings[idx - 1]["gap_to_leader_s"]) if idx > 0 else 99.0
        gap_behind = (standings[idx + 1]["gap_to_leader_s"] - standings[idx]["gap_to_leader_s"]) if idx < len(standings) - 1 else 99.0
        if gap_ahead > 5.0 and gap_behind > 5.0:
            advisories.append({
                "type": "FUEL_LIFT_COAST_WINDOW",
                "note": "Clear air (>5s both sides) — good window for inferred lift-and-coast fuel/thermal management.",
            })

    # 3. Out-lap warm-up reminder
    if stint["tyre_life"] <= 1 and stint["stint_number"] > 1:
        advisories.append({
            "type": "OUTLAP_WARMUP",
            "note": f"Fresh {stint['compound']} out-lap — build tyre temperature progressively through braking and lateral load.",
        })

    return advisories


def get_ops_snapshot(
    state: RaceState,
    driver: int,
    tyre_analysis: dict[str, Any] | None = None,
    strategy: dict[str, Any] | None = None,
    coaching: dict[str, Any] | None = None,
) -> dict[str, Any]:
    standings = state.get_standings()
    idx = next((i for i, r in enumerate(standings) if r["driver"] == driver), None)

    pos = standings[idx]["pos"] if idx is not None else 0
    gap_leader = standings[idx]["gap_to_leader_s"] if idx is not None else 0.0
    ahead = None
    behind = None
    drs_window = False

    if idx is not None and idx > 0:
        row_a = standings[idx - 1]
        gap_a = round(gap_leader - row_a["gap_to_leader_s"], 2)
        rate_a, _ = _closing_rate(state, driver, row_a["driver"])
        laps_catch = round(gap_a / rate_a, 1) if (rate_a and rate_a > 0.05) else None
        drs_window = 0.0 <= gap_a <= 1.0 and state.track_status == "1"
        ahead = {
            "driver": row_a["driver"],
            "abbreviation": row_a["abbreviation"],
            "gap_s": gap_a,
            "closing_rate_s_per_lap": rate_a,
            "est_laps_to_catch": laps_catch,
            "compound": row_a["compound"],
            "tyre_life": row_a["tyre_life"],
        }

    if idx is not None and idx < len(standings) - 1:
        row_b = standings[idx + 1]
        gap_b = round(row_b["gap_to_leader_s"] - gap_leader, 2)
        rate_b, _ = _closing_rate(state, row_b["driver"], driver)
        laps_caught = round(gap_b / rate_b, 1) if (rate_b and rate_b > 0.05) else None
        behind = {
            "driver": row_b["driver"],
            "abbreviation": row_b["abbreviation"],
            "gap_s": gap_b,
            "closing_rate_s_per_lap": rate_b,
            "est_laps_to_be_caught": laps_caught,
            "compound": row_b["compound"],
            "tyre_life": row_b["tyre_life"],
        }

    # Detect proactive radio triggers
    triggers: list[dict[str, str]] = []
    if state.track_status == "5":
        triggers.append({"type": "RED_FLAG", "urgency": "CRITICAL", "detail": "Red flag — free tyre change allowed under Parc Ferme."})
    elif state.track_status == "4":
        triggers.append({"type": "SC_DEPLOYED", "urgency": "CRITICAL", "detail": "Safety Car deployed — evaluate cheap pit stop."})
    elif state.track_status == "6":
        triggers.append({"type": "VSC_DEPLOYED", "urgency": "CRITICAL", "detail": "VSC active — hold minimum delta; cheap stop window."})

    if strategy:
        act = strategy.get("recommended_action", "")
        if act in ("BOX_CROSSOVER_INTER", "BOX_CROSSOVER_SLICK"):
            triggers.append({"type": "CROSSOVER_DETECTED", "urgency": "CRITICAL", "detail": strategy.get("reason", "")})
        elif act == "BOX_THIS_LAP":
            triggers.append({"type": "BOX_NOW", "urgency": "CRITICAL", "detail": strategy.get("reason", "")})
        elif act == "COVER_UNDERCUT":
            triggers.append({"type": "UNDERCUT_THREAT", "urgency": "WARNING", "detail": strategy.get("reason", "")})
        elif act == "PREPARE_TO_BOX":
            triggers.append({"type": "PIT_WINDOW_OPEN", "urgency": "WARNING", "detail": strategy.get("reason", "")})

    if tyre_analysis and tyre_analysis.get("compound_warning") == "HIGH_CLIFF_RISK":
        triggers.append({
            "type": "TYRE_CLIFF_RISK",
            "urgency": "WARNING",
            "detail": f"Cliff probability {tyre_analysis['cliff_probability_next_2l']*100:.0f}% (health {tyre_analysis['tyre_health_pct']:.0f}%).",
        })

    if coaching and coaching.get("available") and coaching.get("top_loss_corners"):
        worst = coaching["top_loss_corners"][0]
        if worst["delta_s"] >= 0.18:
            triggers.append({
                "type": "CORNER_LOSS_SPIKE",
                "urgency": "ADVISORY",
                "detail": worst["advice"],
            })

    if drs_window and ahead:
        triggers.append({
            "type": "DRS_WINDOW",
            "urgency": "ADVISORY",
            "detail": f"Within DRS range of {ahead['abbreviation']} ({ahead['gap_s']:.2f}s).",
        })

    return {
        "position": pos,
        "gap_to_leader_s": round(gap_leader, 2),
        "track_status": state.track_status,
        "track_status_label": state.track_status_label,
        "drs_window": drs_window,
        "car_ahead": ahead,
        "car_behind": behind,
        "car_mgmt_proxies": _car_management_proxies(state, driver),
        "triggers": triggers,
    }
