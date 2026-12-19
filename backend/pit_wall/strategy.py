"""Pit strategy optimizer, SC/VSC detector, undercut/overcut & wet/dry crossover."""

from __future__ import annotations

from typing import Any

from backend.pit_wall.state import RaceState
from backend.pit_wall.tyre_model import TyreDegradationEngine, tyre_engine
from trainer.pirelli_compounds import estimate_fuel_burn_s_per_lap, get_circuit_profile

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")


def detect_crossover_conditions(state: RaceState) -> dict[str, Any]:
    """Detect rain / drying crossovers from green-flag field lap-time shifts & compound switches.

    Crucial because races like `2024 British Grand Prix` kept `track_status == GREEN`
    even during the wet crossover! Filters out SC/VSC laps so slow neutralization laps
    are never mistaken for rain.
    """
    recent_dry_times: list[float] = []
    recent_inter_times: list[float] = []
    prev_inter_times: list[float] = []
    early_dry_times: list[float] = []
    active_compounds: dict[str, int] = {}

    for d, laps in state.completed_laps.items():
        for l in laps:
            t = l.get("time")
            c = str(l.get("compound") or "").upper()
            lnum = int(l.get("lap", 0))
            ts_code = str(l.get("track_status", "1"))
            if not t or t < 45.0 or t > 200.0 or ts_code != "1":
                continue
            if 2 <= lnum <= min(12, state.current_lap - 2) and c in DRY_COMPOUNDS:
                early_dry_times.append(t)
            if lnum >= max(2, state.current_lap - 1):
                active_compounds[c] = active_compounds.get(c, 0) + 1
                if c in DRY_COMPOUNDS:
                    recent_dry_times.append(t)
                elif c in ("INTERMEDIATE", "WET"):
                    recent_inter_times.append(t)
            elif lnum >= max(2, state.current_lap - 4) and c in ("INTERMEDIATE", "WET"):
                prev_inter_times.append(t)

    # Also check latest telemetry compounds (catches pit-ins immediately!)
    live_inter_count = sum(
        1 for f in state.latest_frame.values()
        if str(f.get("compound") or "").upper() in ("INTERMEDIATE", "WET")
    )
    live_slick_count = sum(
        1 for f in state.latest_frame.values()
        if str(f.get("compound") or "").upper() in DRY_COMPOUNDS
    )

    dry_baseline = sorted(early_dry_times)[len(early_dry_times) // 4] if len(early_dry_times) >= 6 else None
    recent_dry_med = sorted(recent_dry_times)[len(recent_dry_times) // 2] if recent_dry_times else None
    recent_inter_med = sorted(recent_inter_times)[len(recent_inter_times) // 2] if recent_inter_times else None
    prev_inter_med = sorted(prev_inter_times)[len(prev_inter_times) // 2] if prev_inter_times else None

    slowdown_vs_dry_s = (
        round(recent_dry_med - dry_baseline, 2)
        if (recent_dry_med is not None and dry_baseline is not None)
        else 0.0
    )
    inter_drying_trend_s = (
        round(prev_inter_med - recent_inter_med, 2)
        if (prev_inter_med is not None and recent_inter_med is not None)
        else 0.0
    )

    # Never call rain solely from a SC/VSC lap
    signal = "DRY_STABLE"
    reason = "Field pace stable on slick tyres."
    if state.track_status != "1":
        reason = f"Track under {state.track_status_label} — crossover detection paused for neutralised laps."
    elif live_inter_count >= 2 and dry_baseline and (
        (recent_dry_med is not None and recent_dry_med < dry_baseline + 4.5 and live_slick_count >= 2)
        or (recent_inter_med is not None and recent_inter_med <= dry_baseline * 1.06 and inter_drying_trend_s >= 1.5)
    ):
        signal = "BOX_SLICK_NOW"
        reason = f"Track drying rapidly (Inter pace improving {inter_drying_trend_s:+.1f}s/lap, within 8.5% of dry baseline)."
    elif live_inter_count >= 2 and recent_inter_med and recent_dry_med and recent_inter_med < recent_dry_med - 1.5:
        signal = "BOX_INTER_NOW"
        reason = f"Inter runners {recent_dry_med - recent_inter_med:.1f}s/lap faster than slicks ({live_inter_count} cars on Inters)."
    elif slowdown_vs_dry_s >= 4.0 and live_slick_count >= 3:
        signal = "WET_CROSSOVER_WARNING"
        reason = f"Field slick pace dropped +{slowdown_vs_dry_s:.1f}s/lap vs. dry baseline (possible rain despite {state.track_status_label} status)."
    elif live_inter_count > live_slick_count:
        signal = "WET_INTER_CONDITIONS"
        reason = f"Majority of field on Intermediate/Wet tyres ({live_inter_count} wet vs. {live_slick_count} slick)."

    return {
        "signal": signal,
        "reason": reason,
        "dry_baseline_s": round(dry_baseline, 2) if dry_baseline else None,
        "recent_dry_median_s": round(recent_dry_med, 2) if recent_dry_med else None,
        "recent_inter_median_s": round(recent_inter_med, 2) if recent_inter_med else None,
        "slowdown_vs_dry_s": slowdown_vs_dry_s,
        "inter_drying_trend_s": inter_drying_trend_s,
        "live_inter_cars": live_inter_count,
        "live_slick_cars": live_slick_count,
    }


def _estimate_rejoin_pos(standings: list[dict[str, Any]], driver: int, pit_loss_s: float) -> tuple[int, str | None]:
    idx = next((i for i, r in enumerate(standings) if r["driver"] == driver), None)
    if idx is None:
        return 0, None
    drv_gap = standings[idx]["gap_to_leader_s"]
    rejoin_gap = drv_gap + pit_loss_s
    rejoin_pos = 1
    traffic_car = None
    for r in standings:
        if r["driver"] == driver:
            continue
        if r["gap_to_leader_s"] < rejoin_gap:
            rejoin_pos += 1
        elif traffic_car is None and (r["gap_to_leader_s"] - rejoin_gap) <= 2.5:
            traffic_car = f"{r['abbreviation']} (+{r['gap_to_leader_s'] - rejoin_gap:.1f}s)"
    return rejoin_pos, traffic_car


def optimize_pit_strategy(
    state: RaceState,
    driver: int,
    engine: TyreDegradationEngine = tyre_engine,
    tyre_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rolling-horizon pit window, compound selector, SC/VSC, undercut & rejoin analysis."""
    profile = get_circuit_profile(state.year, state.track_name)
    stint = state.get_driver_stint_summary(driver)
    standings = state.get_standings()
    crossover = detect_crossover_conditions(state)

    cur_lap = max(1, state.current_lap)
    total_laps = max(cur_lap + 1, state.total_laps)
    remaining_laps = max(1, total_laps - cur_lap)
    fuel_rate = estimate_fuel_burn_s_per_lap(total_laps)
    cur_comp = stint["compound"]
    used_dry = {c for c in stint["compounds_used"] if c in DRY_COMPOUNDS}
    used_wet = any(c in ("INTERMEDIATE", "WET") for c in stint["compounds_used"])

    # Dynamic pit lane loss (cheap stop under SC / VSC!)
    green_pit_loss = profile.pit_loss_s
    if state.track_status == "4":  # SC
        pit_loss_s = round(green_pit_loss * 0.52, 1)
        status_note = "SC_CHEAP_STOP"
    elif state.track_status in ("6", "7"):  # VSC
        pit_loss_s = round(green_pit_loss * 0.58, 1)
        status_note = "VSC_CHEAP_STOP"
    else:
        pit_loss_s = green_pit_loss
        status_note = "GREEN_PIT_LOSS"

    # Compute current stint analysis if not passed
    if tyre_analysis is None:
        stint_laps = [
            l["time"] for l in state.completed_laps.get(driver, [])
            if l.get("compound") == cur_comp and l.get("time")
        ]
        tyre_analysis = engine.analyze_stint(
            year=state.year,
            track_name=state.track_name,
            compound=cur_comp,
            tyre_life=stint["tyre_life"],
            stint_number=stint["stint_number"],
            current_lap=cur_lap,
            total_laps=total_laps,
            stint_lap_times=stint_laps,
            fuel_burn_s_per_lap=fuel_rate,
        )

    # Immediate crossover override
    if crossover["signal"] in ("BOX_INTER_NOW", "WET_CROSSOVER_WARNING") and cur_comp not in ("INTERMEDIATE", "WET"):
        rejoin_pos, traffic = _estimate_rejoin_pos(standings, driver, pit_loss_s)
        is_now = crossover["signal"] == "BOX_INTER_NOW" or tyre_analysis["tyre_health_pct"] <= 35.0
        return {
            "recommended_action": "BOX_CROSSOVER_INTER" if is_now else "PREPARE_INTERMEDIATE",
            "box_this_lap": is_now,
            "target_compound": "INTERMEDIATE",
            "optimal_pit_lap": cur_lap if is_now else cur_lap + 1,
            "pit_window": [cur_lap, cur_lap if is_now else cur_lap + 1, cur_lap + 2],
            "pit_loss_s": pit_loss_s,
            "status_note": status_note,
            "rejoin_position_est": rejoin_pos,
            "rejoin_traffic_note": traffic,
            "two_compound_rule_satisfied": True,
            "crossover": crossover,
            "reason": crossover["reason"],
            "undercut_opportunity": None,
            "options_compared": [],
        }
    if crossover["signal"] == "BOX_SLICK_NOW" and cur_comp in ("INTERMEDIATE", "WET"):
        target = "SOFT" if remaining_laps <= 18 else "MEDIUM"
        rejoin_pos, traffic = _estimate_rejoin_pos(standings, driver, pit_loss_s)
        return {
            "recommended_action": "BOX_CROSSOVER_SLICK",
            "box_this_lap": True,
            "target_compound": target,
            "optimal_pit_lap": cur_lap,
            "pit_window": [cur_lap, cur_lap, cur_lap + 1],
            "pit_loss_s": pit_loss_s,
            "status_note": status_note,
            "rejoin_position_est": rejoin_pos,
            "rejoin_traffic_note": traffic,
            "two_compound_rule_satisfied": True,
            "crossover": crossover,
            "reason": crossover["reason"],
            "undercut_opportunity": None,
            "options_compared": [],
        }

    # Allowed next dry compounds (enforce FIA two-compound dry rule)
    must_switch_compound = (not used_wet) and len(used_dry) < 2
    candidate_compounds = [c for c in DRY_COMPOUNDS if c != cur_comp] if must_switch_compound else list(DRY_COMPOUNDS)

    # Extrapolate tail cliff penalty beyond max observed compound stint age
    # (prevents tree saturation from recommending 50+ laps on a single SOFT set!)
    tail_cliff_lap = {"SOFT": 20, "MEDIUM": 28, "HARD": 38, "INTERMEDIATE": 32, "WET": 24}
    tail_cliff_slope = {"SOFT": 0.14, "MEDIUM": 0.08, "HARD": 0.05, "INTERMEDIATE": 0.07, "WET": 0.07}

    def _wear_with_tail(comp: str, age: int, p50: float, shift: float) -> float:
        limit = tail_cliff_lap.get(comp, 28)
        slope = tail_cliff_slope.get(comp, 0.08)
        extra = max(0, age - limit) * slope
        return max(0.0, p50 + shift) + extra

    # Simulate "Stay out (no stop)" vs. "Pit on lap L+d for compound C" over remaining race
    def _simulate_stay_out() -> float:
        total = 0.0
        cur_offset = engine.get_compound_offset_s(cur_comp)
        shift = tyre_analysis["online_calibration"]["shift_s"]
        for k in range(remaining_laps):
            age = stint["tyre_life"] + k + 1
            p = engine.predict_structural(state.year, state.track_name, cur_comp, float(age), stint["stint_number"], cur_lap + k + 1, total_laps)
            total += cur_offset + _wear_with_tail(cur_comp, age, p["p50"], shift)
        return total

    def _simulate_pit_at(pit_offset: int, next_comp: str) -> float:
        total = 0.0
        cur_offset = engine.get_compound_offset_s(cur_comp)
        nxt_offset = engine.get_compound_offset_s(next_comp)
        shift = tyre_analysis["online_calibration"]["shift_s"]
        for k in range(remaining_laps):
            if k < pit_offset:
                age = stint["tyre_life"] + k + 1
                p = engine.predict_structural(state.year, state.track_name, cur_comp, float(age), stint["stint_number"], cur_lap + k + 1, total_laps)
                total += cur_offset + _wear_with_tail(cur_comp, age, p["p50"], shift)
            else:
                if k == pit_offset:
                    total += pit_loss_s
                age = (k - pit_offset) + 1
                p = engine.predict_structural(state.year, state.track_name, next_comp, float(age), stint["stint_number"] + 1, cur_lap + k + 1, total_laps)
                total += nxt_offset + _wear_with_tail(next_comp, age, p["p50"], 0.0)
        return total

    stay_out_cost = _simulate_stay_out()
    options = []
    max_search = min(remaining_laps - 1, 22)
    for d_lap in range(0, max(1, max_search + 1)):
        for comp in candidate_compounds:
            # Avoid putting a fragile SOFT on for >18 laps remaining
            if comp == "SOFT" and (remaining_laps - d_lap) > 18:
                continue
            cost = _simulate_pit_at(d_lap, comp)
            options.append({
                "pit_lap": cur_lap + d_lap,
                "compound": comp,
                "sim_delta_vs_stay_out_s": round(cost - stay_out_cost, 2),
                "total_cost_s": round(cost, 2),
            })

    if not must_switch_compound:
        options.append({
            "pit_lap": None,
            "compound": cur_comp,
            "sim_delta_vs_stay_out_s": 0.0,
            "total_cost_s": round(stay_out_cost, 2),
        })

    options.sort(key=lambda o: o["total_cost_s"])
    best = options[0]
    best_lap = best["pit_lap"]
    rejoin_pos, traffic = _estimate_rejoin_pos(standings, driver, pit_loss_s)

    # Undercut / overcut check against car ahead
    idx = next((i for i, r in enumerate(standings) if r["driver"] == driver), None)
    undercut = None
    if idx is not None and idx > 0:
        ahead = standings[idx - 1]
        gap_ahead = standings[idx]["gap_to_leader_s"] - ahead["gap_to_leader_s"]
        if 0.0 <= gap_ahead <= 3.5:
            fresh_gain_est = max(0.0, tyre_analysis["deg_now_s"]["p50"] - 0.15)
            undercut = {
                "target_driver": ahead["abbreviation"],
                "gap_ahead_s": round(gap_ahead, 2),
                "est_outlap_gain_s": round(fresh_gain_est * 1.4, 2),
                "viable": (fresh_gain_est * 1.4) >= gap_ahead * 0.8 and traffic is None,
            }

    # Action determination
    if best_lap is None:
        action = "STAY_OUT_TO_END"
        window = [total_laps, total_laps, total_laps]
        box_now = False
        reason = f"Already satisfied 2-compound rule; staying out on {cur_comp} saves pit loss."
    elif status_note in ("SC_CHEAP_STOP", "VSC_CHEAP_STOP") and stint["tyre_life"] >= 8 and remaining_laps >= 6:
        action = "FREE_STOP_SC_VSC"
        window = [cur_lap, cur_lap, cur_lap + 1]
        best_lap = cur_lap
        box_now = True
        reason = f"{state.track_status_label} active — pit loss drops to ~{pit_loss_s:.1f}s (saves ~{green_pit_loss - pit_loss_s:.1f}s)."
    elif best_lap <= cur_lap and (tyre_analysis["cliff_probability_next_2l"] >= 0.45 or remaining_laps <= 22 or best["sim_delta_vs_stay_out_s"] < -1.0):
        action = "BOX_THIS_LAP"
        window = [cur_lap, cur_lap, min(total_laps - 1, cur_lap + 2)]
        box_now = True
        reason = f"Optimal stop window reached (L{best_lap} → {best['compound']}); tyre health {tyre_analysis['tyre_health_pct']:.0f}%."
    elif undercut and undercut["viable"] and stint["tyre_life"] >= 12 and (must_switch_compound or best_lap <= cur_lap + 5) and best_lap <= cur_lap + 6:
        action = "COVER_UNDERCUT"
        window = [cur_lap, cur_lap + 1, min(total_laps - 1, cur_lap + 3)]
        box_now = False
        reason = f"Undercut window open on {undercut['target_driver']} (+{undercut['gap_ahead_s']:.1f}s ahead)."
    elif best_lap <= cur_lap + 3:
        action = "PREPARE_TO_BOX"
        window = [max(cur_lap, best_lap - 1), best_lap, min(total_laps - 1, best_lap + 2)]
        box_now = False
        reason = f"Pit window opens in {max(0, best_lap - cur_lap)} lap(s) for {best['compound']}."
    else:
        action = "STAY_OUT"
        window = [max(cur_lap, best_lap - 2), best_lap, min(total_laps - 1, best_lap + 2)]
        box_now = False
        reason = f"Extend stint on {cur_comp}; ideal stop projected at L{best_lap} for {best['compound']}."

    return {
        "recommended_action": action,
        "box_this_lap": box_now,
        "target_compound": best["compound"],
        "optimal_pit_lap": best_lap,
        "pit_window": window,
        "pit_loss_s": pit_loss_s,
        "status_note": status_note,
        "rejoin_position_est": rejoin_pos,
        "rejoin_traffic_note": traffic,
        "two_compound_rule_satisfied": not must_switch_compound,
        "crossover": crossover,
        "undercut_opportunity": undercut,
        "reason": reason,
        "options_compared": options[:5],
    }
