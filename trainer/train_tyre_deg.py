"""Phase 2: Clean-slate cloud ML training, tuning, and 6-layer evaluation.

Reads clean 2023-2026 lap data directly from BigQuery (`scittse.race_laps`),
engineers fuel- & evolution-corrected degradation targets via `trainer.features`,
runs 3 anti-leakage CV strategies:
  1. Leave-One-Race-Out (LORO) GroupKFold by `session_id`
  2. GroupKFold by `stint_id` (prevents adjacent-lap autocorrelation leakage)
  3. Chronological Season-Forward split (train <= 2024, val/test >= 2025)

Trains:
  - Model A (Structural): Monotonic XGBoost + Quantile P10 / P50 / P90
  - Model B (Live):       Next-lap XGBoost + Ridge / RandomForest benchmark
  - Cliff Classifier:     XGBClassifier predicting >= +0.45s jump in next 1-2 laps

Exports native JSON artifacts -> GCS (`models/tyre_deg/{version}/` & `latest/`),
logs full metrics (including per-circuit R^2 proving the legacy bug is fixed!)
to Firestore `model_runs/{version}`.

Usage:
    python -m trainer.train_tyre_deg --tune-trials 15
    python -m trainer.train_tyre_deg --no-upload --parquet-path ./sample.parquet
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from trainer.features import (
    LIVE_FEATURES,
    STRUCTURAL_FEATURES,
    STRUCTURAL_MONOTONE_CONSTRAINTS,
    build_training_dataset,
)


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.var(y_true) > 1e-8 else 0.0
    return {
        "mae_s": round(mae, 4),
        "rmse_s": round(rmse, 4),
        "rmse_minus_mae_s": round(rmse - mae, 4),
        "r2": round(r2, 4),
        "n": int(len(y_true)),
    }


def _eval_group_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_factory,
    n_splits: int = 5,
) -> tuple[dict[str, float], np.ndarray]:
    unique_g = np.unique(groups)
    k = max(2, min(n_splits, len(unique_g)))
    gkf = GroupKFold(n_splits=k)
    oof = np.zeros_like(y, dtype=np.float64)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        m = model_factory()
        m.fit(X[tr_idx], y[tr_idx])
        oof[va_idx] = m.predict(X[va_idx])
    return _reg_metrics(y, oof), oof


def _load_from_bigquery(project_id: str, dataset_id: str) -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=project_id)
    query = f"SELECT * FROM `{project_id}.{dataset_id}.race_laps` WHERE year >= 2023"
    return client.query(query).result().to_arrow().to_pandas()


def _upload_dir_to_gcs(bucket_name: str, local_dir: Path, gcs_prefix: str) -> list[str]:
    from google.cloud import storage

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    uris = []
    for p in sorted(local_dir.iterdir()):
        if not p.is_file():
            continue
        blob_name = f"{gcs_prefix.strip('/')}/{p.name}"
        bucket.blob(blob_name).upload_from_filename(str(p))
        uris.append(f"gs://{bucket_name}/{blob_name}")
    return uris


def _log_run_to_firestore(
    project_id: str,
    database: str,
    run_id: str,
    payload: dict[str, Any],
) -> None:
    from google.cloud import firestore

    client = firestore.Client(project=project_id, database=database)
    client.collection("model_runs").document(run_id).set(payload)


def _tune_structural_xgb(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_trials: int,
) -> dict[str, Any]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    gkf = GroupKFold(n_splits=max(2, min(5, len(np.unique(groups)))))
    splits = list(gkf.split(X, y, groups))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 360),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 0.95),
            "min_child_weight": trial.suggest_int("min_child_weight", 6, 30),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 15.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 3.0, log=True),
        }
        oof = np.zeros_like(y, dtype=np.float64)
        for tr, va in splits:
            m = xgb.XGBRegressor(
                **params,
                monotone_constraints=STRUCTURAL_MONOTONE_CONSTRAINTS,
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
            )
            m.fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
        return float(mean_absolute_error(y, oof))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    print(f"[HPT] Best LORO MAE={study.best_value:.4f}s | params={study.best_params}")
    return dict(study.best_params)


def _compound_mean_oof(df: pd.DataFrame, groups: np.ndarray) -> dict[str, float]:
    y = df["deg_penalty_s"].to_numpy(dtype=np.float64)
    comps = df["compound"].to_numpy()
    gkf = GroupKFold(n_splits=max(2, min(5, len(np.unique(groups)))))
    oof = np.zeros_like(y)
    for tr, va in gkf.split(y, y, groups):
        gmean = float(np.mean(y[tr]))
        cmap = {c: float(np.mean(y[tr][comps[tr] == c])) for c in ("SOFT", "MEDIUM", "HARD") if np.any(comps[tr] == c)}
        oof[va] = np.array([cmap.get(c, gmean) for c in comps[va]])
    return _reg_metrics(y, oof)


def _per_circuit_r2(df: pd.DataFrame, oof_pred: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    y = df["deg_penalty_s"].to_numpy(dtype=np.float64)
    tracks = df["track_name"].astype(str).to_numpy()
    for t in sorted(np.unique(tracks)):
        mask = tracks == t
        if mask.sum() >= 30:
            out[t] = _reg_metrics(y[mask], oof_pred[mask])
    return out


def train_and_evaluate(
    raw_df: pd.DataFrame,
    version: str,
    tune_trials: int = 0,
    bucket_name: str = "scittse-backend-replays",
    project_id: str = "scittse-backend",
    firestore_db: str = "(default)",
    upload_gcs: bool = True,
    log_firestore: bool = True,
) -> dict[str, Any]:
    df, data_stats = build_training_dataset(raw_df)
    if df.empty or len(df) < 100:
        raise RuntimeError(f"Insufficient clean rows for training: {len(df)}")

    print(f"[DATA] clean_rows={len(df):,} races={data_stats['clean_races']} stints={data_stats['clean_stints']} years={data_stats['years_present']}")

    X_struct = df[STRUCTURAL_FEATURES].to_numpy(dtype=np.float64)
    X_live = df[LIVE_FEATURES].to_numpy(dtype=np.float64)
    y = df["deg_penalty_s"].to_numpy(dtype=np.float64)
    y_cliff = df["is_cliff_next"].to_numpy(dtype=np.int32)
    race_groups = df["session_id"].astype(str).to_numpy()
    stint_groups = df["stint_id"].astype(str).to_numpy()

    # Optional Optuna tuning in the cloud
    best_params = {
        "n_estimators": 220,
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 12,
        "reg_lambda": 6.0,
        "reg_alpha": 0.5,
    }
    if tune_trials > 0:
        print(f"[HPT] Running {tune_trials} Optuna trials (LORO CV objective)...")
        best_params = _tune_structural_xgb(X_struct, y, race_groups, tune_trials)

    # Factories
    ridge_factory = lambda: make_pipeline(StandardScaler(), Ridge(alpha=15.0))
    rf_live_factory = lambda: RandomForestRegressor(n_estimators=180, max_depth=9, min_samples_leaf=8, random_state=42, n_jobs=-1)
    struct_xgb_factory = lambda: xgb.XGBRegressor(
        **best_params,
        monotone_constraints=STRUCTURAL_MONOTONE_CONSTRAINTS,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    live_xgb_factory = lambda: xgb.XGBRegressor(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=0.3,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )

    # 1. Leave-One-Race-Out CV
    print("\n--- LORO CV (Unseen Races) ---")
    loro_mean = _compound_mean_oof(df, race_groups)
    loro_struct_ridge, _ = _eval_group_cv(X_struct, y, race_groups, ridge_factory)
    loro_struct_xgb, oof_struct_race = _eval_group_cv(X_struct, y, race_groups, struct_xgb_factory)
    loro_live_ridge, _ = _eval_group_cv(X_live, y, race_groups, ridge_factory)
    loro_live_rf, _ = _eval_group_cv(X_live, y, race_groups, rf_live_factory)
    loro_live_xgb, oof_live_race = _eval_group_cv(X_live, y, race_groups, live_xgb_factory)

    print(f"  compound_mean       MAE={loro_mean['mae_s']:.4f}s RMSE={loro_mean['rmse_s']:.4f}s R2={loro_mean['r2']:.4f}")
    print(f"  structural_ridge    MAE={loro_struct_ridge['mae_s']:.4f}s RMSE={loro_struct_ridge['rmse_s']:.4f}s R2={loro_struct_ridge['r2']:.4f}")
    print(f"  structural_xgb_mono MAE={loro_struct_xgb['mae_s']:.4f}s RMSE={loro_struct_xgb['rmse_s']:.4f}s R2={loro_struct_xgb['r2']:.4f}")
    print(f"  live_ridge          MAE={loro_live_ridge['mae_s']:.4f}s RMSE={loro_live_ridge['rmse_s']:.4f}s R2={loro_live_ridge['r2']:.4f}")
    print(f"  live_rf             MAE={loro_live_rf['mae_s']:.4f}s RMSE={loro_live_rf['rmse_s']:.4f}s R2={loro_live_rf['r2']:.4f}")
    print(f"  live_xgb            MAE={loro_live_xgb['mae_s']:.4f}s RMSE={loro_live_xgb['rmse_s']:.4f}s R2={loro_live_xgb['r2']:.4f}")

    # 2. GroupKFold-by-Stint CV
    print("\n--- GroupKFold-by-Stint CV ---")
    stint_struct_xgb, _ = _eval_group_cv(X_struct, y, stint_groups, struct_xgb_factory)
    stint_live_xgb, _ = _eval_group_cv(X_live, y, stint_groups, live_xgb_factory)
    print(f"  structural_xgb_mono MAE={stint_struct_xgb['mae_s']:.4f}s R2={stint_struct_xgb['r2']:.4f}")
    print(f"  live_xgb            MAE={stint_live_xgb['mae_s']:.4f}s R2={stint_live_xgb['r2']:.4f}")

    # 3. Chronological Season-Forward Split (train <= 2024, test >= 2025)
    years = df["year"].to_numpy()
    season_forward: dict[str, Any] = {}
    if np.any(years <= 2024) and np.any(years >= 2025):
        print("\n--- Season-Forward Split (train <= 2024 -> test >= 2025) ---")
        tr = years <= 2024
        te = years >= 2025
        m_s = struct_xgb_factory().fit(X_struct[tr], y[tr])
        m_l = live_xgb_factory().fit(X_live[tr], y[tr])
        season_forward = {
            "train_years": sorted(int(v) for v in np.unique(years[tr])),
            "test_years": sorted(int(v) for v in np.unique(years[te])),
            "structural_xgb_mono": _reg_metrics(y[te], m_s.predict(X_struct[te])),
            "live_xgb": _reg_metrics(y[te], m_l.predict(X_live[te])),
        }
        print(f"  structural_xgb_mono MAE={season_forward['structural_xgb_mono']['mae_s']:.4f}s R2={season_forward['structural_xgb_mono']['r2']:.4f}")
        print(f"  live_xgb            MAE={season_forward['live_xgb']['mae_s']:.4f}s R2={season_forward['live_xgb']['r2']:.4f}")

    # 4. Probabilistic Quantile P10 / P50 / P90 (LORO CV coverage + pinball loss)
    print("\n--- Quantile Uncertainty (P10 / P50 / P90, LORO CV) ---")
    gkf = GroupKFold(n_splits=max(2, min(5, len(np.unique(race_groups)))))
    oof_q: dict[float, np.ndarray] = {0.1: np.zeros_like(y), 0.5: np.zeros_like(y), 0.9: np.zeros_like(y)}
    for alpha in (0.1, 0.5, 0.9):
        for tr, va in gkf.split(X_struct, y, race_groups):
            qm = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=12,
                reg_lambda=6.0,
                monotone_constraints=STRUCTURAL_MONOTONE_CONSTRAINTS,
                objective="reg:quantileerror",
                quantile_alpha=alpha,
                random_state=42,
                n_jobs=-1,
            )
            qm.fit(X_struct[tr], y[tr])
            oof_q[alpha][va] = qm.predict(X_struct[va])
    coverage_80 = float(np.mean((y >= oof_q[0.1]) & (y <= oof_q[0.9])))
    quantile_metrics = {
        "pinball_p10": round(float(mean_pinball_loss(y, oof_q[0.1], alpha=0.1)), 4),
        "pinball_p50": round(float(mean_pinball_loss(y, oof_q[0.5], alpha=0.5)), 4),
        "pinball_p90": round(float(mean_pinball_loss(y, oof_q[0.9], alpha=0.9)), 4),
        "interval_80_coverage": round(coverage_80, 4),
    }
    print(f"  Pinball P10={quantile_metrics['pinball_p10']:.4f} P50={quantile_metrics['pinball_p50']:.4f} P90={quantile_metrics['pinball_p90']:.4f} | 80% coverage={coverage_80:.3f}")

    # 5. Cliff-Onset Binary Classifier (LORO CV)
    cliff_metrics: dict[str, Any] = {}
    if y_cliff.sum() >= 20:
        oof_prob = np.zeros_like(y, dtype=np.float64)
        for tr, va in gkf.split(X_live, y_cliff, race_groups):
            pos = max(1, int(y_cliff[tr].sum()))
            neg = max(1, int(len(tr) - pos))
            clf = xgb.XGBClassifier(
                n_estimators=180,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=min(10.0, neg / pos),
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_live[tr], y_cliff[tr])
            oof_prob[va] = clf.predict_proba(X_live[va])[:, 1]
        pred_bin = (oof_prob >= 0.5).astype(int)
        cliff_metrics = {
            "roc_auc": round(float(roc_auc_score(y_cliff, oof_prob)), 4),
            "recall_at_050": round(float(recall_score(y_cliff, pred_bin, zero_division=0)), 4),
            "precision_at_050": round(float(precision_score(y_cliff, pred_bin, zero_division=0)), 4),
            "positive_rate": round(float(y_cliff.mean()), 4),
        }
        print(f"  Cliff Classifier: AUC={cliff_metrics['roc_auc']:.4f} Recall={cliff_metrics['recall_at_050']:.4f} Prec={cliff_metrics['precision_at_050']:.4f}")

    # Per-circuit R^2 verification (directly audits against the legacy model failure!)
    per_circuit_live = _per_circuit_r2(df, oof_live_race)
    positive_circuits = sum(1 for v in per_circuit_live.values() if v["r2"] > 0)
    print(f"  Per-circuit live R^2 > 0: {positive_circuits}/{len(per_circuit_live)} circuits")

    # Fit final models on full dataset & export native JSON (zero-dep pure-Python serving!)
    final_struct_p50 = struct_xgb_factory().fit(X_struct, y)
    final_struct_p10 = xgb.XGBRegressor(
        **best_params, monotone_constraints=STRUCTURAL_MONOTONE_CONSTRAINTS,
        objective="reg:quantileerror", quantile_alpha=0.1, random_state=42, n_jobs=-1,
    ).fit(X_struct, y)
    final_struct_p90 = xgb.XGBRegressor(
        **best_params, monotone_constraints=STRUCTURAL_MONOTONE_CONSTRAINTS,
        objective="reg:quantileerror", quantile_alpha=0.9, random_state=42, n_jobs=-1,
    ).fit(X_struct, y)
    final_live = live_xgb_factory().fit(X_live, y)

    final_cliff = None
    if y_cliff.sum() >= 20:
        pos = max(1, int(y_cliff.sum()))
        neg = max(1, int(len(y_cliff) - pos))
        final_cliff = xgb.XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.85,
            colsample_bytree=0.85, scale_pos_weight=min(10.0, neg / pos),
            eval_metric="logloss", random_state=42, n_jobs=-1,
        ).fit(X_live, y_cliff)

    ridge_pipe = ridge_factory().fit(X_struct, y)
    scaler: StandardScaler = ridge_pipe.named_steps["standardscaler"]
    ridge_m: Ridge = ridge_pipe.named_steps["ridge"]

    meta = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_stats": data_stats,
        "structural_features": STRUCTURAL_FEATURES,
        "structural_monotone_constraints": list(STRUCTURAL_MONOTONE_CONSTRAINTS),
        "live_features": LIVE_FEATURES,
        "best_structural_params": best_params,
        "loro_cv": {
            "compound_mean_baseline": loro_mean,
            "structural_ridge": loro_struct_ridge,
            "structural_xgb_mono": loro_struct_xgb,
            "live_ridge": loro_live_ridge,
            "live_rf": loro_live_rf,
            "live_xgb": loro_live_xgb,
        },
        "stint_group_cv": {
            "structural_xgb_mono": stint_struct_xgb,
            "live_xgb": stint_live_xgb,
        },
        "season_forward": season_forward,
        "quantile_metrics": quantile_metrics,
        "cliff_metrics": cliff_metrics,
        "per_circuit_positive_r2_count": positive_circuits,
        "per_circuit_total_count": len(per_circuit_live),
        "per_circuit_live_loro": per_circuit_live,
        "feature_importance_structural": {
            f: round(float(v), 4) for f, v in zip(STRUCTURAL_FEATURES, final_struct_p50.feature_importances_)
        },
        "feature_importance_live": {
            f: round(float(v), 4) for f, v in zip(LIVE_FEATURES, final_live.feature_importances_)
        },
        "ridge_fallback": {
            "features": STRUCTURAL_FEATURES,
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "scale": [round(float(v if v != 0 else 1.0), 6) for v in scaler.scale_],
            "coef": [round(float(v), 6) for v in ridge_m.coef_],
            "intercept": round(float(ridge_m.intercept_), 6),
        },
        "compound_pace_offsets_s": data_stats["compound_pace_offsets_s"],
        "empirical_curves": data_stats["empirical_curves"],
    }

    with tempfile.TemporaryDirectory(prefix="scittse_mdl_") as td:
        out_dir = Path(td)
        final_struct_p10.save_model(str(out_dir / "structural_p10.json"))
        final_struct_p50.save_model(str(out_dir / "structural_p50.json"))
        final_struct_p90.save_model(str(out_dir / "structural_p90.json"))
        final_live.save_model(str(out_dir / "live_p50.json"))
        if final_cliff is not None:
            final_cliff.save_model(str(out_dir / "cliff_clf.json"))
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if upload_gcs:
            ver_uris = _upload_dir_to_gcs(bucket_name, out_dir, f"models/tyre_deg/{version}")
            latest_uris = _upload_dir_to_gcs(bucket_name, out_dir, "models/tyre_deg/latest")
            meta["gcs_artifact_uri"] = f"gs://{bucket_name}/models/tyre_deg/{version}/"
            print(f"[GCS] Uploaded {len(ver_uris)} artifacts to models/tyre_deg/{version}/ and latest/")

    if log_firestore:
        fs_payload = {
            "model_name": "tyre_deg",
            "version": version,
            "is_promoted": True,
            "created_at": meta["created_at"],
            "gcs_artifact_uri": meta.get("gcs_artifact_uri", ""),
            "clean_rows": data_stats["clean_rows"],
            "clean_races": data_stats["clean_races"],
            "years_present": data_stats["years_present"],
            "loro_live_xgb": loro_live_xgb,
            "loro_struct_xgb": loro_struct_xgb,
            "loro_baseline": loro_mean,
            "quantile_metrics": quantile_metrics,
            "cliff_metrics": cliff_metrics,
            "per_circuit_positive_r2": f"{positive_circuits}/{len(per_circuit_live)}",
        }
        _log_run_to_firestore(project_id, firestore_db, version, fs_payload)
        print(f"[FIRESTORE] Logged model_runs/{version}")

    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train clean-slate tyre degradation ML models in the cloud.")
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--tune-trials", type=int, default=0, help="Optuna Bayesian HPT trials (0 = use defaults).")
    parser.add_argument("--project", type=str, default=os.getenv("GCP_PROJECT_ID", "scittse-backend"))
    parser.add_argument("--dataset", type=str, default=os.getenv("BIGQUERY_DATASET", "scittse"))
    parser.add_argument("--bucket", type=str, default=os.getenv("REPLAYS_GCS_BUCKET", "scittse-backend-replays"))
    parser.add_argument("--firestore-db", type=str, default=os.getenv("FIRESTORE_DATABASE", "(default)"))
    parser.add_argument("--parquet-path", type=str, default=None, help="Optional local Parquet path instead of BigQuery.")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--no-firestore", action="store_true")
    args = parser.parse_args(argv)

    version = args.version or f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    if args.parquet_path:
        raw_df = pd.read_parquet(args.parquet_path)
    else:
        raw_df = _load_from_bigquery(args.project, args.dataset)

    train_and_evaluate(
        raw_df=raw_df,
        version=version,
        tune_trials=args.tune_trials,
        bucket_name=args.bucket,
        project_id=args.project,
        firestore_db=args.firestore_db,
        upload_gcs=not args.no_upload,
        log_firestore=not args.no_firestore,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
