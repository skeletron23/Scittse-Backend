"""Phase 6 multi-race causal evaluation suite (no local ML training).

Runs strict causal replay backtests across all available local/GCS replays,
computes aggregate ML deg MAE/RMSE, pit-timing MAE, compound match rate, and
crossover accuracy, and writes a JSON report to `docs/eval_summary.json` (plus
optional markdown report).

Usage:
    python -m evals.run_evals
    python -m evals.run_evals --persist-firestore
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.pit_wall.tyre_model import tyre_engine
from backend.pit_wall.validator import validate_replay_for_driver

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SCENARIOS: list[tuple[str, int, int, int, int]] = [
    ("2023_dutch_grand_prix_r.jsonl.gz", 1, 5, 40, 5),
    ("2024_british_grand_prix_r.jsonl.gz", 44, 15, 45, 5),
    ("2025_british_grand_prix_r.jsonl.gz", 4, 5, 40, 5),
    ("2026_australian_grand_prix_r.jsonl.gz", 16, 5, 35, 5),
    ("2026_british_grand_prix_r.jsonl.gz", 31, 5, 35, 5),
]


def run_suite(persist_firestore: bool = False, step_override: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    tyre_engine.ensure_loaded()
    runs: list[dict[str, Any]] = []
    replays_dir = PROJECT_ROOT / "replays"

    for rf, drv, sl, el, step in DEFAULT_SCENARIOS:
        if not (replays_dir / rf).exists():
            print(f"[EVAL] Skipping missing local replay: {rf}")
            continue
        use_step = step_override or step
        res = validate_replay_for_driver(
            replay_file=rf,
            driver=drv,
            start_lap=sl,
            end_lap=el,
            step_laps=use_step,
            persist_firestore=persist_firestore,
        )
        m = res["metrics"]
        print(
            f"[EVAL] {rf} #{drv:02d} | ML MAE={m['ml_deg_mae_s']}s "
            f"| Pit MAE={m['pit_timing_mae_laps']}L "
            f"| ±2L={m['pit_within_2_laps_rate']} "
            f"| CompMatch={m['compound_match_rate']} "
            f"| {res['elapsed_s']}s"
        )
        runs.append({
            "replay_file": rf,
            "session_id": res["session_id"],
            "driver": drv,
            "metrics": m,
            "actual_pit_stops": res["actual_pit_stops"],
            "elapsed_s": res["elapsed_s"],
            "persisted_firestore": res.get("persisted_firestore", False),
        })

    ml_maes = [r["metrics"]["ml_deg_mae_s"] for r in runs if r["metrics"]["ml_deg_mae_s"] is not None]
    pit_maes = [r["metrics"]["pit_timing_mae_laps"] for r in runs if r["metrics"]["pit_timing_mae_laps"] is not None]
    comp_rates = [r["metrics"]["compound_match_rate"] for r in runs if r["metrics"]["compound_match_rate"] is not None]
    within2 = [r["metrics"]["pit_within_2_laps_rate"] for r in runs if r["metrics"]["pit_within_2_laps_rate"] is not None]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": tyre_engine.meta.get("version", "fallback"),
        "scenarios_run": len(runs),
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "aggregate": {
            "mean_ml_deg_mae_s": round(sum(ml_maes) / len(ml_maes), 4) if ml_maes else None,
            "mean_pit_timing_mae_laps": round(sum(pit_maes) / len(pit_maes), 2) if pit_maes else None,
            "mean_pit_within_2_laps_rate": round(sum(within2) / len(within2), 3) if within2 else None,
            "mean_compound_match_rate": round(sum(comp_rates) / len(comp_rates), 3) if comp_rates else None,
        },
        "runs": runs,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-race causal Pit Wall evaluation suite.")
    parser.add_argument("--persist-firestore", action="store_true")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--out", type=str, default=str(PROJECT_ROOT / "docs" / "eval_summary.json"))
    args = parser.parse_args(argv)

    summary = run_suite(persist_firestore=args.persist_firestore, step_override=args.step)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[EVAL] Aggregate: {summary['aggregate']}")
    print(f"[EVAL] Saved report -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
