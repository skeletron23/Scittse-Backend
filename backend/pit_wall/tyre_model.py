"""Pure-Python runtime inference for cloud-trained XGBoost tyre degradation models.

Loads native JSON tree artifacts exported by `trainer/train_tyre_deg.py` from
local cache or `gs://<bucket>/models/tyre_deg/latest/` — requiring ZERO
`xgboost`, `scikit-learn`, or `pandas` packages inside the slim Cloud Run image.

Includes:
  - Exact XGBoost 3.x JSON tree walker (handles bracketed `base_score` & logistic)
  - Structural monotonic P10 / P50 / P90 degradation forecast (`L+1..L+20`)
  - Live next-lap residual prediction (lag-1/2 stint state + slope + accel)
  - Cliff-onset probability (`>= +0.45s` jump in next 1-2 laps)
  - Online Bayesian/EMA stint calibrator blending global prior with live stint slope
  - Ridge linear fallback if tree files are unavailable
"""

from __future__ import annotations

import json
import math
import os
import struct
import threading
from pathlib import Path
from typing import Any

from backend.pit_wall.config import get_config
from trainer.pirelli_compounds import get_circuit_profile, map_to_c_compound

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / "backend" / "pit_wall" / "models_cache"
_ARTIFACT_FILES = (
    "model_meta.json",
    "structural_p10.json",
    "structural_p50.json",
    "structural_p90.json",
    "live_p50.json",
    "cliff_clf.json",
)


def _parse_base_score(raw: Any, default: float = 0.0) -> float:
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().strip("[]").split(",")[0].strip()
    try:
        return float(s)
    except ValueError:
        return default


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 50.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -50.0))
    return z / (1.0 + z)


class _XGBJsonModel:
    """Zero-dependency pure-Python evaluator for XGBoost `save_model('*.json')`."""

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        learner = data["learner"]
        self.objective = str(learner.get("objective", {}).get("name", "reg:squarederror"))
        raw_base = _parse_base_score(learner.get("learner_model_param", {}).get("base_score"), 0.0)
        if "logistic" in self.objective:
            p = max(1e-6, min(1.0 - 1e-6, raw_base))
            self.base_margin = math.log(p / (1.0 - p))
        else:
            self.base_margin = raw_base

        trees = learner["gradient_booster"]["model"]["trees"]
        # Store compact tuples per tree for ultra-fast traversal
        self._trees = [
            (
                t["left_children"],
                t["right_children"],
                t["split_indices"],
                t["split_conditions"],
                t["default_left"],
            )
            for t in trees
        ]

    def predict(self, row: list[float]) -> float:
        # Cast inputs to float32 to match XGBoost's internal C++ split precision exactly
        f32 = [struct.unpack("f", struct.pack("f", float(x)))[0] if not math.isnan(x) else x for x in row]
        margin = self.base_margin
        for left_c, right_c, s_idx, s_cond, def_l in self._trees:
            node = 0
            while left_c[node] != -1:
                fval = f32[s_idx[node]]
                if math.isnan(fval):
                    node = left_c[node] if def_l[node] else right_c[node]
                elif fval < s_cond[node]:
                    node = left_c[node]
                else:
                    node = right_c[node]
            margin += s_cond[node]
        if "logistic" in self.objective:
            return _sigmoid(margin)
        return margin


class TyreDegradationEngine:
    """Thread-safe lazy loader & predictor for promoted cloud tyre degradation models."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._cache_dir = cache_dir or Path(os.getenv("PITWALL_MODEL_CACHE_DIR", str(_DEFAULT_CACHE_DIR)))
        self._loaded = False
        self.meta: dict[str, Any] = {}
        self._struct_p10: _XGBJsonModel | None = None
        self._struct_p50: _XGBJsonModel | None = None
        self._struct_p90: _XGBJsonModel | None = None
        self._live_p50: _XGBJsonModel | None = None
        self._cliff_clf: _XGBJsonModel | None = None

    def _download_from_gcs(self) -> None:
        cfg = get_config()
        if not cfg.gcs_bucket:
            return
        try:
            from google.cloud import storage

            client = storage.Client()
            bucket = client.bucket(cfg.gcs_bucket)
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"{cfg.models_prefix}/tyre_deg/latest"
            for fname in _ARTIFACT_FILES:
                dest = self._cache_dir / fname
                if dest.exists():
                    continue
                blob = bucket.blob(f"{prefix}/{fname}")
                if blob.exists():
                    blob.download_to_filename(str(dest))
        except Exception:
            pass

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self.meta)
        with self._lock:
            if self._loaded:
                return bool(self.meta)
            self._loaded = True
            meta_path = self._cache_dir / "model_meta.json"
            if not meta_path.exists():
                self._download_from_gcs()
            if not meta_path.exists():
                return False
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for attr, fname in (
                ("_struct_p10", "structural_p10.json"),
                ("_struct_p50", "structural_p50.json"),
                ("_struct_p90", "structural_p90.json"),
                ("_live_p50", "live_p50.json"),
                ("_cliff_clf", "cliff_clf.json"),
            ):
                p = self._cache_dir / fname
                if p.exists():
                    setattr(self, attr, _XGBJsonModel(p))
            return True

    def _ridge_predict(self, feat_vec: list[float]) -> float:
        rf = self.meta.get("ridge_fallback")
        if not rf:
            return 0.0
        mean = rf["mean"]
        scale = rf["scale"]
        coef = rf["coef"]
        val = float(rf["intercept"])
        for x, m, s, c in zip(feat_vec, mean, scale, coef):
            val += ((x - m) / (s if s != 0 else 1.0)) * c
        return val

    def _build_structural_vec(
        self,
        year: int,
        track_name: str,
        compound: str,
        tyre_life: float,
        stint_number: int,
        lap: int,
        total_laps: int,
        fresh_tyre: bool = True,
        track_temp_c: float = 32.0,
        air_temp_c: float = 23.0,
        humidity_pct: float = 50.0,
        track_temp_delta_c: float = 0.0,
    ) -> list[float]:
        comp = compound.upper()
        # Handle wet/inter compounds conservatively via SOFT-equivalent proxy when needed
        eff_comp = comp if comp in ("SOFT", "MEDIUM", "HARD") else "MEDIUM"
        _, c_hard = map_to_c_compound(year, track_name, eff_comp)
        profile = get_circuit_profile(year, track_name)
        ord_map = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0}
        return [
            float(c_hard if c_hard is not None else 3),
            ord_map[eff_comp],
            1.0 if eff_comp == "SOFT" else 0.0,
            1.0 if eff_comp == "MEDIUM" else 0.0,
            1.0 if eff_comp == "HARD" else 0.0,
            float(tyre_life),
            float(tyre_life * tyre_life) / 100.0,
            math.log1p(max(0.0, float(tyre_life))),
            float(max(1, stint_number)),
            1.0 if fresh_tyre else 0.0,
            1.0 if year >= 2026 else 0.0,
            float(profile.abrasiveness),
            float(track_temp_c),
            float(air_temp_c),
            float(humidity_pct),
            float(track_temp_delta_c),
            max(0.0, min(1.0, float(lap) / float(max(1, total_laps)))),
        ]

    def get_compound_offset_s(self, compound: str) -> float:
        offsets = self.meta.get("compound_pace_offsets_s") or {"SOFT": 0.0, "MEDIUM": 0.15, "HARD": 0.45}
        return float(offsets.get(compound.upper(), 0.25))

    def predict_structural(
        self,
        year: int,
        track_name: str,
        compound: str,
        tyre_life: float,
        stint_number: int,
        lap: int,
        total_laps: int,
        fresh_tyre: bool = True,
        track_temp_c: float = 32.0,
        air_temp_c: float = 23.0,
        humidity_pct: float = 50.0,
    ) -> dict[str, float]:
        has_model = self.ensure_loaded()
        vec = self._build_structural_vec(
            year, track_name, compound, tyre_life, stint_number, lap, total_laps,
            fresh_tyre=fresh_tyre, track_temp_c=track_temp_c, air_temp_c=air_temp_c,
            humidity_pct=humidity_pct,
        )
        if not has_model:
            base_rate = {"SOFT": 0.055, "MEDIUM": 0.032, "HARD": 0.020, "INTERMEDIATE": 0.045, "WET": 0.040}.get(compound.upper(), 0.035)
            p50 = max(0.0, base_rate * max(0.0, tyre_life - 1))
            return {"p10": round(p50 * 0.6, 4), "p50": round(p50, 4), "p90": round(p50 * 1.6 + 0.25, 4)}

        p50 = self._struct_p50.predict(vec) if self._struct_p50 else self._ridge_predict(vec)
        p10 = self._struct_p10.predict(vec) if self._struct_p10 else p50 - 0.35
        p90 = self._struct_p90.predict(vec) if self._struct_p90 else p50 + 0.55
        # Keep quantile ordering valid
        p10 = min(p10, p50)
        p90 = max(p90, p50)
        return {"p10": round(p10, 4), "p50": round(p50, 4), "p90": round(p90, 4)}

    def _calibrate_online_shift(
        self,
        observed_deg_series: list[float],
        prior_p50_at_now: float,
    ) -> tuple[float, float]:
        """Bayesian/EMA shrinkage between cloud prior and live driver stint observations."""
        if not observed_deg_series:
            return 0.0, 0.0
        n = len(observed_deg_series)
        recent = observed_deg_series[-3:]
        obs_mean = sum(recent) / len(recent)
        # Shrinkage weight grows smoothly as more clean laps accumulate in the stint
        weight = min(0.55, n / (n + 6.0))
        shift = (obs_mean - prior_p50_at_now) * weight
        # Estimate observed slope over recent clean laps
        if len(observed_deg_series) >= 3:
            slope = (observed_deg_series[-1] - observed_deg_series[max(0, n - 4)]) / float(min(3, n - 1))
        else:
            slope = 0.0
        return round(max(-0.35, min(1.2, shift)), 4), round(max(-0.2, min(0.6, slope)), 4)

    def analyze_stint(
        self,
        year: int,
        track_name: str,
        compound: str,
        tyre_life: int,
        stint_number: int,
        current_lap: int,
        total_laps: int,
        stint_lap_times: list[float],
        fuel_burn_s_per_lap: float = 0.036,
        track_temp_c: float = 32.0,
        air_temp_c: float = 23.0,
        humidity_pct: float = 50.0,
        speed_ratios: tuple[float, float, float] = (1.0, 1.0, 1.0),
        horizon: int = 18,
    ) -> dict[str, Any]:
        """Complete live stint degradation, cliff probability, health %, and forward curve."""
        self.ensure_loaded()
        comp = compound.upper()

        # Compute causal fuel-corrected observed deg series in this stint,
        # filtering out SC/VSC/out-lap/Lap-1 slow outliers so the baseline is true green pace.
        observed_deg: list[float] = []
        raw_times = [t for t in stint_lap_times if t and 45.0 <= t <= 180.0]
        if len(raw_times) >= 2:
            raw_med = sorted(raw_times)[len(raw_times) // 2]
            valid_times = [t for t in raw_times if abs(t - raw_med) <= 5.0]
            if len(valid_times) < 2:
                valid_times = raw_times
            fc = [
                t - fuel_burn_s_per_lap * max(0, total_laps - (current_lap - len(valid_times) + i + 1))
                for i, t in enumerate(valid_times)
            ]
            # Anchor baseline on the fast opening clean pace (exclude lap 1/out-lap spikes)
            open_slice = sorted(fc[: min(5, len(fc))])
            stint_base = open_slice[min(1, len(open_slice) - 1)] if len(open_slice) >= 3 else open_slice[0]
            observed_deg = [max(-0.5, min(3.5, x - stint_base)) for x in fc]

        prior_now = self.predict_structural(
            year, track_name, comp, float(tyre_life), stint_number,
            current_lap, total_laps, track_temp_c=track_temp_c,
            air_temp_c=air_temp_c, humidity_pct=humidity_pct,
        )
        online_shift, obs_slope = self._calibrate_online_shift(observed_deg, prior_now["p50"])

        # Live next-lap XGBoost + cliff classifier
        prev_deg = observed_deg[-1] if observed_deg else prior_now["p50"]
        lag2_deg = observed_deg[-2] if len(observed_deg) >= 2 else prev_deg
        roll_mean = sum(observed_deg[-3:]) / len(observed_deg[-3:]) if observed_deg else prev_deg
        roll_slope = max(-1.5, min(1.5, prev_deg - lag2_deg))
        prev_slope = (lag2_deg - observed_deg[-3]) if len(observed_deg) >= 3 else 0.0
        roll_accel = max(-1.5, min(1.5, roll_slope - prev_slope))

        struct_vec = self._build_structural_vec(
            year, track_name, comp, float(tyre_life), stint_number,
            current_lap, total_laps, track_temp_c=track_temp_c,
            air_temp_c=air_temp_c, humidity_pct=humidity_pct,
        )
        live_vec = struct_vec + [
            float(prev_deg), float(lag2_deg), float(roll_mean),
            float(roll_slope), float(roll_accel),
            float(speed_ratios[0]), float(speed_ratios[1]), float(speed_ratios[2]),
        ]

        live_next_deg = self._live_p50.predict(live_vec) if self._live_p50 else (prior_now["p50"] + online_shift)
        cliff_prob = self._cliff_clf.predict(live_vec) if self._cliff_clf else min(0.95, max(0.05, (prev_deg - 0.5) * 0.45))

        # Build calibrated forward curve (L+0..L+horizon)
        remaining = max(1, min(horizon, total_laps - current_lap))
        curve = []
        cliff_lap_est = None
        for step in range(0, remaining + 1):
            fut_lap = current_lap + step
            fut_age = tyre_life + step
            p = self.predict_structural(
                year, track_name, comp, float(fut_age), stint_number,
                fut_lap, total_laps, track_temp_c=track_temp_c,
                air_temp_c=air_temp_c, humidity_pct=humidity_pct,
            )
            cal_p50 = max(0.0, p["p50"] + online_shift + max(0.0, obs_slope) * step * 0.15)
            cal_p10 = max(0.0, p["p10"] + online_shift * 0.7)
            cal_p90 = max(cal_p50, p["p90"] + online_shift + max(0.0, obs_slope) * step * 0.25)
            if cliff_lap_est is None and (cal_p90 >= 1.55 or cal_p50 >= 1.05):
                cliff_lap_est = fut_lap
            curve.append({
                "lap": fut_lap,
                "tyre_life": fut_age,
                "p10_s": round(cal_p10, 3),
                "p50_s": round(cal_p50, 3),
                "p90_s": round(cal_p90, 3),
            })

        # Fallback compound-life cliff heuristic if curve stays flat inside horizon
        max_typical_life = {"SOFT": 19, "MEDIUM": 26, "HARD": 36, "INTERMEDIATE": 30, "WET": 22}.get(comp, 26)
        if cliff_lap_est is None:
            cliff_lap_est = current_lap + max(1, max_typical_life - tyre_life)

        # Tyre health % (combines calibrated wear + remaining life vs typical cliff)
        deg_eff = max(0.0, live_next_deg if observed_deg else prior_now["p50"])
        health_from_deg = 100.0 - (deg_eff / 1.8) * 100.0
        health_from_life = 100.0 * max(0.0, 1.0 - (float(tyre_life) / float(max(1, max_typical_life + 4))))
        tyre_health_pct = round(max(5.0, min(100.0, 0.55 * health_from_deg + 0.45 * health_from_life)), 1)

        return {
            "model_version": self.meta.get("version", "fallback"),
            "runtime_engine": "pure_python_xgb_json" if self._struct_p50 else "ridge_or_heuristic",
            "compound": comp,
            "tyre_life": tyre_life,
            "deg_now_s": {
                "p10": curve[0]["p10_s"],
                "p50": round(live_next_deg, 3),
                "p90": curve[0]["p90_s"],
                "structural_prior_p50": prior_now["p50"],
            },
            "online_calibration": {
                "observations": len(observed_deg),
                "shift_s": online_shift,
                "observed_slope_s_per_lap": obs_slope,
            },
            "cliff_probability_next_2l": round(float(cliff_prob), 4),
            "cliff_lap_estimate": int(cliff_lap_est),
            "tyre_health_pct": tyre_health_pct,
            "forward_curve": curve,
            "compound_warning": (
                "HIGH_CLIFF_RISK" if cliff_prob >= 0.55 or tyre_health_pct <= 28.0
                else ("MONITOR_WEAR" if cliff_prob >= 0.35 or tyre_health_pct <= 50.0 else "HEALTHY")
            ),
        }


tyre_engine = TyreDegradationEngine()
