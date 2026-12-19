"""Corner-by-corner telemetry micro-sector coach & root-cause diagnostics."""

from __future__ import annotations

from typing import Any

from backend.pit_wall.state import RaceState


def _build_corner_segments(corners: list[dict[str, Any]], track_len_m: float) -> list[dict[str, Any]]:
    """Create non-overlapping Voronoi-style corner segments (fixes overlapping 100m chicanes)."""
    if not corners:
        # Fallback: divide track into 3 equal sectors
        third = track_len_m / 3.0
        return [
            {"number": i + 1, "label": f"S{i + 1}", "center_m": third * (i + 0.5), "start_m": third * i, "end_m": third * (i + 1)}
            for i in range(3)
        ]

    ordered = sorted(corners, key=lambda c: float(c["distance"]))
    segs: list[dict[str, Any]] = []
    for i, c in enumerate(ordered):
        d = float(c["distance"])
        prev_d = float(ordered[i - 1]["distance"]) if i > 0 else max(0.0, d - 250.0)
        next_d = float(ordered[i + 1]["distance"]) if i < len(ordered) - 1 else min(track_len_m, d + 250.0)
        start_m = max(0.0, d - min(140.0, (d - prev_d) * 0.5))
        end_m = min(track_len_m, d + min(180.0, (next_d - d) * 0.5))
        if end_m <= start_m + 15.0:
            end_m = min(track_len_m, start_m + 40.0)
        segs.append({
            "number": int(c["number"]),
            "label": f"T{int(c['number'])}",
            "center_m": d,
            "start_m": round(start_m, 1),
            "end_m": round(end_m, 1),
        })
    return segs


def _segment_metrics(trace: list[dict[str, Any]], start_m: float, end_m: float) -> dict[str, Any] | None:
    pts = [p for p in trace if start_m <= p["distance"] <= end_m]
    if len(pts) < 2:
        return None
    # Segment elapsed time via distance/speed integration (causal, smooth)
    seg_time = 0.0
    for a, b in zip(pts, pts[1:]):
        ds = max(0.0, b["distance"] - a["distance"])
        avg_v = max(12.0, ((a["speed"] + b["speed"]) * 0.5) / 3.6)
        seg_time += ds / avg_v
    if seg_time <= 0.05 or seg_time > 25.0:
        return None

    min_pt = min(pts, key=lambda p: p["speed"])
    max_spd = max(p["speed"] for p in pts)
    peak_brk = max(p["brake"] for p in pts)
    brk_pts = [p["distance"] for p in pts if p["brake"] >= 15.0]
    brake_onset = brk_pts[0] if brk_pts else None
    post_apex_thr = [p["distance"] for p in pts if p["distance"] >= min_pt["distance"] and p["throttle"] >= 80.0]
    thr_pickup = post_apex_thr[0] if post_apex_thr else None
    drs_open = any(p["drs"] == 2 for p in pts)

    return {
        "seg_time_s": seg_time,
        "entry_speed_kmh": pts[0]["speed"],
        "apex_speed_kmh": min_pt["speed"],
        "apex_dist_m": min_pt["distance"],
        "exit_speed_kmh": pts[-1]["speed"],
        "max_speed_kmh": max_spd,
        "peak_brake_pct": peak_brk,
        "brake_onset_m": brake_onset,
        "throttle_pickup_m": thr_pickup,
        "drs_open": drs_open,
        "min_gear": min(p["gear"] for p in pts if p["gear"] > 0) if any(p["gear"] > 0 for p in pts) else 0,
    }


def _classify_cause(
    dm: dict[str, Any],
    rm: dict[str, Any],
    delta_s: float,
    tyre_life: int,
    label: str,
) -> tuple[str, str]:
    """Identify primary physical reason for corner time loss and produce actionable advice."""
    apex_diff = dm["apex_speed_kmh"] - rm["apex_speed_kmh"]
    exit_diff = dm["exit_speed_kmh"] - rm["exit_speed_kmh"]
    max_diff = dm["max_speed_kmh"] - rm["max_speed_kmh"]

    # Check DRS / straight deficit first if big top-speed shortfall
    if not dm["drs_open"] and rm["drs_open"] and max_diff <= -8.0:
        return (
            "STRAIGHT_DRS_DEFICIT",
            f"{label}: losing {delta_s:.2f}s — no DRS vs. ref ({max_diff:.0f} km/h top speed). Focus exit speed to get within 1.0s at detection.",
        )

    # Brake onset comparison
    if dm["brake_onset_m"] is not None and rm["brake_onset_m"] is not None:
        brk_delta = dm["brake_onset_m"] - rm["brake_onset_m"]  # negative = braked earlier
        if brk_delta <= -12.0:
            return (
                "EARLY_BRAKING",
                f"{label}: losing {delta_s:.2f}s — braking {abs(brk_delta):.0f}m earlier than ref (apex {apex_diff:+.0f} km/h). Brake deeper and release cleanly toward apex.",
            )

    # Throttle pickup comparison
    if dm["throttle_pickup_m"] is not None and rm["throttle_pickup_m"] is not None:
        thr_delta = dm["throttle_pickup_m"] - rm["throttle_pickup_m"]  # positive = later throttle
        if thr_delta >= 12.0 and exit_diff <= -3.0:
            cause = "TYRE_DEGRADATION_SYMPTOM" if tyre_life >= 16 else "LATE_THROTTLE_EXIT"
            hint = (
                "rear grip fading on worn tyres — open steering earlier or protect exit."
                if cause == "TYRE_DEGRADATION_SYMPTOM"
                else "straighten the wheel slightly earlier to commit to throttle."
            )
            return (
                cause,
                f"{label}: losing {delta_s:.2f}s — throttle pickup {thr_delta:.0f}m later (exit {exit_diff:+.0f} km/h); {hint}",
            )

    # Apex speed deficit
    if apex_diff <= -4.5:
        cause = "TYRE_DEGRADATION_SYMPTOM" if tyre_life >= 18 else "OVERSLOWING_APEX"
        hint = (
            "front-end/mid-corner grip dropping on older tyres."
            if cause == "TYRE_DEGRADATION_SYMPTOM"
            else "carry slightly more minimum speed off the brakes."
        )
        return (
            cause,
            f"{label}: losing {delta_s:.2f}s — minimum apex speed {apex_diff:+.0f} km/h vs. ref; {hint}",
        )

    # Pure straight/exit speed deficit
    if exit_diff <= -5.0:
        return (
            "ERS_CLIP_OR_EXIT_PROXY",
            f"{label}: losing {delta_s:.2f}s — exit speed {exit_diff:+.0f} km/h down (check traction / inferred ERS deploy).",
        )

    return (
        "DRIVER_EXECUTION",
        f"{label}: losing {delta_s:.2f}s — slight line/phase loss vs. ref (apex {apex_diff:+.0f}, exit {exit_diff:+.0f} km/h).",
    )


def pick_reference_driver(state: RaceState, target_driver: int, explicit_ref: int | None = None) -> int | None:
    if explicit_ref is not None and explicit_ref != target_driver and explicit_ref in state.lap_traces:
        return explicit_ref
    # Prefer fastest recent clean lap among drivers on track (excluding target)
    best_drv = None
    best_time = 9999.0
    for d, laps in state.completed_laps.items():
        if d == target_driver or not laps:
            continue
        valid = [l["time"] for l in laps[-3:] if l.get("time") and 45.0 <= l["time"] <= 160.0]
        if valid and min(valid) < best_time:
            best_time = min(valid)
            best_drv = d
    if best_drv is not None:
        return best_drv
    # Fallback to any other driver with trace
    for d in state.lap_traces:
        if d != target_driver:
            return d
    return None


def analyze_driver_corners(
    state: RaceState,
    driver: int,
    reference_driver: int | None = None,
    top_n: int = 5,
) -> dict[str, Any]:
    """Compare target driver's latest complete lap trace vs. reference driver corner by corner."""
    drv_lap, drv_trace = state.get_last_complete_trace(driver)
    if drv_lap is None or not drv_trace:
        return {"available": False, "reason": "Insufficient completed lap telemetry for driver.", "corners": []}

    ref_drv = pick_reference_driver(state, driver, reference_driver)
    if ref_drv is None:
        return {"available": False, "reason": "No reference driver telemetry available.", "corners": []}

    ref_lap, ref_trace = state.get_last_complete_trace(ref_drv, max_lap=drv_lap + 1)
    if ref_lap is None or not ref_trace:
        return {"available": False, "reason": "Insufficient reference lap telemetry.", "corners": []}

    stint = state.get_driver_stint_summary(driver)
    track_len = max(drv_trace[-1]["distance"], ref_trace[-1]["distance"], state._estimate_track_length_m())
    segments = _build_corner_segments(state.corners, track_len)

    corners_out: list[dict[str, Any]] = []
    total_delta = 0.0
    for seg in segments:
        dm = _segment_metrics(drv_trace, seg["start_m"], seg["end_m"])
        rm = _segment_metrics(ref_trace, seg["start_m"], seg["end_m"])
        if dm is None or rm is None:
            continue
        delta_s = dm["seg_time_s"] - rm["seg_time_s"]
        total_delta += delta_s
        if delta_s > 0.02:
            cause, advice = _classify_cause(dm, rm, delta_s, stint["tyre_life"], seg["label"])
        else:
            cause = "ON_PACE_OR_FASTER"
            advice = f"{seg['label']}: {delta_s:+.2f}s vs. ref — holding pace cleanly."

        corners_out.append({
            "corner": seg["number"],
            "label": seg["label"],
            "start_m": seg["start_m"],
            "end_m": seg["end_m"],
            "delta_s": round(delta_s, 3),
            "cause": cause,
            "advice": advice,
            "driver_apex_kmh": round(dm["apex_speed_kmh"], 1),
            "ref_apex_kmh": round(rm["apex_speed_kmh"], 1),
            "driver_exit_kmh": round(dm["exit_speed_kmh"], 1),
            "ref_exit_kmh": round(rm["exit_speed_kmh"], 1),
            "driver_brake_onset_m": round(dm["brake_onset_m"], 1) if dm["brake_onset_m"] is not None else None,
            "ref_brake_onset_m": round(rm["brake_onset_m"], 1) if rm["brake_onset_m"] is not None else None,
            "driver_throttle_pickup_m": round(dm["throttle_pickup_m"], 1) if dm["throttle_pickup_m"] is not None else None,
            "ref_throttle_pickup_m": round(rm["throttle_pickup_m"], 1) if rm["throttle_pickup_m"] is not None else None,
            "drs_driver": dm["drs_open"],
            "drs_ref": rm["drs_open"],
        })

    worst = sorted(corners_out, key=lambda c: c["delta_s"], reverse=True)[:top_n]
    ref_meta = state.drivers_meta.get(ref_drv, {})
    return {
        "available": True,
        "driver": driver,
        "driver_abbrev": stint["abbreviation"],
        "driver_lap": drv_lap,
        "reference_driver": ref_drv,
        "reference_abbrev": ref_meta.get("abbreviation", str(ref_drv)),
        "reference_lap": ref_lap,
        "tyre_life": stint["tyre_life"],
        "compound": stint["compound"],
        "total_corner_delta_s": round(total_delta, 3),
        "top_loss_corners": worst,
        "all_corners": corners_out,
    }
