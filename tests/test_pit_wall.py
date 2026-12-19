"""Automated unit & regression tests for S.C.I.T.T.S.E. Pit Wall backend."""

from __future__ import annotations

import ast
from pathlib import Path

from backend.pit_wall.rag import PitWallRAG
from backend.pit_wall.state import RaceState
from backend.pit_wall.strategy import detect_crossover_conditions, optimize_pit_strategy
from backend.pit_wall.tyre_model import TyreDegradationEngine, tyre_engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_dry_state(
    track_name: str = "British Grand Prix",
    year: int = 2025,
    lap: int = 18,
    total_laps: int = 52,
    compound: str = "MEDIUM",
    tyre_life: int = 18,
    compounds_used: list[str] | None = None,
    track_status: str = "1",
    gap_ahead: float = 1.8,
) -> RaceState:
    st = RaceState()
    st.on_session_init({
        "session": {"id": f"{year}-{track_name}-R", "year": year, "track": track_name, "total_laps": total_laps},
        "drivers": [
            {"number": 1, "abbreviation": "VER", "team": "Red Bull"},
            {"number": 44, "abbreviation": "HAM", "team": "Ferrari"},
        ],
    })
    st.current_lap = lap
    st.track_status = track_status
    st.track_status_label = {"1": "GREEN", "4": "SC", "6": "VSC"}.get(track_status, "GREEN")
    # Populate clean green lap history
    for lnum in range(2, lap + 1):
        base = 88.0 + (lnum * 0.03)
        st.completed_laps[1].append({"lap": lnum, "time": base, "compound": compound, "track_status": "1", "tyre_life": lnum})
        st.completed_laps[44].append({"lap": lnum, "time": base + 0.05, "compound": compound, "track_status": "1", "tyre_life": lnum})
    st.latest_frame[1] = {"driver": 1, "lap": lap, "compound": compound, "tyre_life": tyre_life, "position": 1, "gap_to_leader": 0.0, "timestamp": 1600.0}
    st.latest_frame[44] = {"driver": 44, "lap": lap, "compound": compound, "tyre_life": tyre_life, "position": 2, "gap_to_leader": gap_ahead, "timestamp": 1600.0}
    if compounds_used:
        st.compounds_used[44] = list(compounds_used)
    else:
        st.compounds_used[44] = [compound]
    st.compounds_used[1] = [compound]
    return st


def test_tyre_engine_quantiles_and_monotonicity() -> None:
    tyre_engine.ensure_loaded()
    for comp in ("SOFT", "MEDIUM", "HARD"):
        prev = -1.0
        for age in (1, 5, 10, 15, 20, 25, 30, 35):
            pred = tyre_engine.predict_structural(2025, "Spanish Grand Prix", comp, float(age), 1, age, 66)
            assert pred["p10"] <= pred["p50"] <= pred["p90"]
            assert pred["p50"] + 1e-6 >= prev, f"{comp} age {age} decreased: {pred['p50']} < {prev}"
            prev = pred["p50"]


def test_tyre_engine_ignores_sc_outlier_in_baseline() -> None:
    engine = TyreDegradationEngine()
    engine.ensure_loaded()
    # Inject a 130s SC lap at the start of the stint — must NOT yield huge negative deg!
    laps = [130.0, 90.0, 90.1, 90.2, 90.3, 90.5, 90.6]
    res = engine.analyze_stint(2025, "British Grand Prix", "MEDIUM", 7, 1, 7, 52, laps)
    assert res["online_calibration"]["shift_s"] >= -0.35
    assert res["deg_now_s"]["p50"] > -0.6


def test_strategy_enforces_two_compound_dry_rule() -> None:
    st = _make_dry_state(compound="MEDIUM", tyre_life=22, lap=22, compounds_used=["MEDIUM"])
    res = optimize_pit_strategy(st, 44, tyre_engine)
    assert res["two_compound_rule_satisfied"] is False
    assert res["target_compound"] != "MEDIUM"


def test_strategy_sc_triggers_free_stop() -> None:
    st = _make_dry_state(compound="MEDIUM", tyre_life=16, lap=20, track_status="4")
    res = optimize_pit_strategy(st, 44, tyre_engine)
    assert res["recommended_action"] == "FREE_STOP_SC_VSC"
    assert res["box_this_lap"] is True
    assert res["status_note"] == "SC_CHEAP_STOP"


def test_crossover_ignores_vsc_slow_laps() -> None:
    st = _make_dry_state(compound="MEDIUM", tyre_life=15, lap=15, track_status="6")
    # Inject very slow VSC laps — must remain DRY_STABLE (paused for neutralised laps)
    for lnum in (14, 15):
        st.completed_laps[1].append({"lap": lnum, "time": 118.0, "compound": "MEDIUM", "track_status": "6"})
        st.completed_laps[44].append({"lap": lnum, "time": 118.5, "compound": "MEDIUM", "track_status": "6"})
    cx = detect_crossover_conditions(st)
    assert cx["signal"] == "DRY_STABLE"


def test_rag_local_fallback_citations() -> None:
    rag = PitWallRAG(prefer_firestore=False)
    out = rag.search("mandatory two compound rule dry race", k=2)
    assert out["backend"] == "local_markdown_fallback"
    assert out["results"]
    top = out["results"][0]
    assert top["source"] == "fia_sporting_regs.md"
    assert "Compound" in top["section"]


def test_tools_module_has_no_optimize_pit_strategy_shadowing() -> None:
    src = (PROJECT_ROOT / "backend" / "pit_wall" / "tools.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Imported symbol must be aliased so `@tool def optimize_pit_strategy()` never shadows it
    strategy_imports = [
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "backend.pit_wall.strategy"
        for alias in node.names
        if alias.name == "optimize_pit_strategy"
    ]
    assert strategy_imports and strategy_imports[0] != "optimize_pit_strategy"


def test_invalid_replay_file_raises_file_not_found() -> None:
    from backend.pit_wall.replay_loader import load_causal_state

    try:
        load_causal_state("does_not_exist_replay.jsonl.gz", up_to_lap=10)
    except FileNotFoundError:
        return
    raise AssertionError("Expected FileNotFoundError for missing replay file")


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)} UNIT TESTS PASSED")
