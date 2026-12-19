# S.C.I.T.T.S.E. Evaluation & Backend Performance Report (Phases 0–4)

> **Generated:** `2026-12-19 08:59 UTC` | **Model Version:** `v_20261219_104914` | **Live Backend:** `https://scittse-backend-60837534640.us-central1.run.app`

## 1. Executive Scorecard

| Component | Result | Rating |
| :--- | :--- | :---: |
| **ML Tyre Model (Unseen Races, LORO)** | `MAE = 0.3196s`, `R² = 0.6668` (baseline `0.6453s`) | **A** |
| **ML Per-Circuit Generalization** | **`22/22` circuits positive `R²`** (legacy was `1/23`) | **A+** |
| **Pure-Python XGB JSON Parity** | Max abs diff vs. native `xgboost`: **`0.00400331`** (zero runtime bloat!) | **A+** |
| **Structural Monotonicity (`tyre_life`)** | Violations across `L1–L35` (S/M/H): **`0`** (`PASS`) | **A+** |
| **ML Inference Speed (Pure Python)** | `analyze_stint` **`p50 = 6.08 ms`**, `p95 = 9.55 ms` | **A+** |
| **RAG Handbook Retrieval (Local check)** | `15` compact chunks, **`Recall@1 = 5/5`** | **A** |
| **Cloud Run `/api/health`** | `5/5` OK, `p50 = 512.6 ms` | **A** |
| **Cloud Run `/api/sessions/cached`** | `5/5` OK, `p50 = 399.5 ms` | **A** |

---

## 2. ML Tyre Degradation Model Verification (`v_20261219_104914`)

- **Dataset:** `35,563` clean dry laps across **`60` races** and **`2,197` stints** (`2023–2026`).
- **Season-Forward (`2023–2024 → 2025–2026`):** `MAE = 0.3483s`, `R² = 0.6302` (~8× lower error than legacy `2.815s`).
- **Structural Monotonic `P50` (no lag):** `LORO MAE = 0.5822s`, `R² = 0.1269`.
- **Quantile `P10 / P50 / P90`:** `Pinball P10=0.1316, P50=0.2884, P90=0.1584` · **`80%` coverage = `74.4%`**.
- **Cliff-Onset Classifier (`>= +0.45s` next 1–2L):** `ROC-AUC = 0.7015`, `Recall = 66.6%`, `Precision = 20.5%`.

### Pure-Python XGBoost JSON Parity vs. Native `xgboost`
| Model File | Max `|native - pure_python|` |
| :--- | :---: |
| `structural_p10.json` | `1e-08` |
| `structural_p50.json` | `0.00400331` |
| `structural_p90.json` | `8.3e-07` |
| `live_p50.json` | `5e-08` |
| `cliff_clf.json` | `7e-08` |

### Sample Monotonic Wear Curves (`Silverstone`, `deg_penalty_s`)
| Compound | L1 | L10 | L20 | L30 | Monotonic Violations |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SOFT** | `-0.072s` | `0.212s` | `0.390s` | `0.446s` | `0` |
| **MEDIUM** | `-0.110s` | `0.174s` | `0.335s` | `0.374s` | `0` |
| **HARD** | `-0.079s` | `0.205s` | `0.407s` | `0.446s` | `0` |

---

## 3. Phase 3 RAG Retrieval Verification

Chunks prepared from `knowledge/**/*.md`: **`15`** (~1–2 Firestore reads per kNN search once indexed via `trainer/index_knowledge.py`).

| Query | Expected Source | Top Match | Latency | Pass |
| :--- | :--- | :--- | :---: | :---: |
| Can we change tyres during a red flag? | `fia_sporting_regs.md` | `fia_sporting_regs.md :: Red Flag (Race Suspension) Tyre Change Rule` | `1.98 ms` | `PASS` |
| What is the two-compound dry race rule? | `fia_sporting_regs.md` | `fia_sporting_regs.md :: Mandatory Tyre Compound Rule (Dry Races)` | `0.23 ms` | `PASS` |
| Which corners at Silverstone cause front tyre load? | `priority_circuits.md` | `circuits/priority_circuits.md :: Silverstone — British Grand Prix` | `0.23 ms` | `PASS` |
| How do you tell graining apart from blistering? | `tyre_engineering_playbook.md` | `tyre_engineering_playbook.md :: Degradation Mechanisms & Diagnostics` | `0.24 ms` | `PASS` |
| How short should a CRITICAL team radio call be? | `radio_protocol.md` | `radio_protocol.md :: Communication Discipline` | `0.24 ms` | `PASS` |

---

## 4. Phase 4 Real-Replay Engine Tests (Causal, Zero Future Leakage)

| Replay & Scenario | Driver / Lap | Tyre State | AI Recommendation | Actual Next Pit | Crossover | Top Loss Corner | Bundle Latency |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **Wet crossover under GREEN (HAM actual pit L27 MED->INTER)** | #44 HAM L27 | `MEDIUM` age 27 (5.0%, cliff 48%) | `BOX_CROSSOVER_INTER` → L27 `INTERMEDIATE` | L27 (MEDIUM->INTERMEDIATE) | `WET_CROSSOVER_WARNING` | T9 (+0.82s, DRIVER_EXECUTION) | `9.54 ms` |
| **Drying crossover (HAM actual pit L38 INTER->SOFT)** | #44 HAM L38 | `INTERMEDIATE` age 11 (85.4%, cliff 28%) | `BOX_CROSSOVER_SLICK` → L38 `SOFT` | L38 (INTERMEDIATE->SOFT) | `BOX_SLICK_NOW` | T13 (+0.38s, LATE_THROTTLE_EXIT) | `8.47 ms` |
| **Dry Silverstone stint (OCO actual pit L21 MED->HARD)** | #31 OCO L18 | `MEDIUM` age 18 (59.4%, cliff 31%) | `COVER_UNDERCUT` → L31 `SOFT` | L21 (MEDIUM->HARD) | `DRY_STABLE` | T4 (+1.06s, DRIVER_EXECUTION) | `285.66 ms` |
| **Dry Albert Park stint (LEC actual pit L25 MED->HARD)** | #16 LEC L20 | `MEDIUM` age 20 (5.0%, cliff 52%) | `BOX_THIS_LAP` → L20 `HARD` | L25 (MEDIUM->HARD) | `DRY_STABLE` | T3 (+2.24s, TYRE_DEGRADATION_SYMPTOM) | `271.63 ms` |
| **Mixed Zandvoort strategy check (VER)** | #1 VER L15 | `SOFT` age 4 (92.2%, cliff 34%) | `STAY_OUT` → L33 `MEDIUM` | L50 (SOFT->None) | `DRY_STABLE` | T14 (+0.53s, OVERSLOWING_APEX) | `681.58 ms` |

---

## 5. Live Cloud Run Backend Latency (`us-central1`)

| Endpoint | Success | p50 | Min | Max | Payload |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `/api/health` | `5/5` | `512.6 ms` | `449.9 ms` | `561.5 ms` | `19550 B` |
| `/api/sessions/cached` | `5/5` | `399.5 ms` | `381.7 ms` | `557.3 ms` | `939 B` |

---

## 6. Known Gaps & Planned Improvements (Phases 5–6)
- **Firestore vector indexing:** Run `trainer/index_knowledge.py` inside a Cloud Run Job (IAM-authenticated) to push the 20+ chunks into live `FirestoreVectorStore`.
- **LangGraph AI Race Engineer & API (`Phase 5`):** Wire `tools.py`, `graph.py` (`ChatVertexAI` + `FirestoreSaver`), `service.py`, `routes/pit_wall.py`, and `WS /ws/pitwall`.
- **Full-Race Counterfactual DP-Oracle & Vertex AI `EvalTask` (`Phase 6`):** Score full-race strategy regret and LLM numeric grounding.
