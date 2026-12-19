# S.C.I.T.T.S.E. Pit Wall AI Race Engineer — Implementation Plan

> **TL;DR:** We are building an F1 **Race Engineer AI Agent** powered by **LangChain + LangGraph** and **Google Cloud** for any selected driver in a race replay.
>
> - **Free storage stack (no PostgreSQL cost):** **Firestore** (memory + RAG + logs), **BigQuery** (analytics & ML dataset), and **Cloud Storage** (replays + models).
> - **Cloud-only compute:** All data extraction, ML training, tuning, and evals run on **GCP** — zero local compute needed.
> - **Full dataset:** **2023–2026 F1 seasons (96 race sessions, ~100K+ laps)** via **OpenF1 free historical REST API** (zero F1TV credentials needed; 2020–2021 discarded and live streaming deferred to focus on replays + AI agent + ML).
> - **Automatic cache cleanup:** Every cloud ingestion job uses an automatic tool (`trainer/cache_cleanup.py`) + a **GCS Lifecycle Rule** (`deploy/gcs_lifecycle_cleanup.json`) to delete raw FastF1 `.ff1pkl` cache files immediately after upload so storage stays well under the 5 GB free cap.

---

## Quick Overview

### What the Agent Will Do
1. **Driver Coaching:** Pinpoint which corners are losing time, explain *why* (early braking, slow apex, late throttle, dirty air, or worn tyres), and give concrete fixes.
2. **Tyre Degradation & Pit Strategy:** Predict wear curves (with uncertainty bounds `P10 / P50 / P90`), warn before the tyre cliff, pick compounds (respecting the 2-compound dry rule), and call SC/VSC/undercut/overcut pit windows.
3. **Full Race Engineer Duties:** Track gaps, closing rates, DRS windows, traffic/pit-exit rejoin positions, wet/dry crossover shifts, inferred fuel/ERS/brake-balance tips, and concise team-radio discipline.
4. **Real-Race Validation:** Replay races causally (no peeking at future laps) and compare ML predictions, strategy calls, and radio outputs against what actually happened.

### Tech Stack at a Glance

| Part | Tool / Service | Cost Tier |
| :--- | :--- | :--- |
| **Agent Orchestration** | LangChain + LangGraph | Open source |
| **LLM & Embeddings** | Vertex AI Gemini (`gemini-2.5-flash` / `pro`) + `text-embedding-005` | Pay-per-use (low cost) |
| **Memory, RAG & Logs** | Cloud Firestore (Native Mode, `(default)` DB) | Always Free (`1 GiB`, `50K` reads/day) |
| **ML Dataset & Analytics** | BigQuery (`scittse` dataset) | Always Free (`10 GiB` + `1 TiB` query/mo) |
| **Replays & Model Files** | Cloud Storage (`us-central1`) | Always Free (`5 GB`) |
| **API & Jobs** | Cloud Run + Cloud Run Jobs | Always Free monthly allowance |
| **Training & Tuning** | Vertex AI Custom Training & HPT (`e2-standard-4`) | Pay-per-use (pennies/run) |
| **CI/CD & Images** | Cloud Build + Artifact Registry | Free tier (`120 min/day`, `0.5 GB`) |

---

## 1. Why We Replaced PostgreSQL (and How We Stay Free)

Cloud SQL for PostgreSQL costs ~\$7–\$10/month even on the smallest instance. Replacing it with three GCP Always-Free services removes that bill completely:

### Cloud Firestore (`(default)` DB, Native Mode)
- **Free quota:** `1 GiB` storage, `50,000` reads/day, `20,000` writes/day, `20,000` deletes/day, `10 GiB/mo` egress.
- **Used for:**
  - **LangGraph memory** (`langgraph-checkpoint-firestore` / `FirestoreSaver`) — persists conversations and active Plan A / B / C per driver.
  - **RAG vector store** (`langchain-google-firestore` / `FirestoreVectorStore`) — stores FIA rules, circuit guides, tyre playbook, and past race debriefs.
  - **App logs:** `sessions`, `model_runs`, `radio_transmissions`, and `eval_runs`.
- **Billing note:** Vector kNN searches bill 1 read per 100 vector index entries scanned (vs. 1,000 for regular indexes). Keeping the handbook concise (~300–600 chunks) keeps each RAG search to ~3–6 reads. Always use the `(default)` database name to keep the free tier.

### BigQuery (`scittse` dataset)
- **Free quota:** `10 GiB` active storage/month and `1 TiB` of queries/month.
- **Used for:**
  - All ~167,000 driver-laps (`2020–2026`), pit stops, weather samples, and per-lap evaluation results (~25–50 MB total — under `0.5%` of free quota).
- **Billing note:** Link a billing account with a **\$1–\$5 budget alert** instead of staying on the unbilled Sandbox (Sandbox deletes tables after 60 days and disables updates/deletes).

### Cloud Storage (`us-central1`)
- **Free quota:** `5 GB-months` storage, `5,000` Class A ops/mo, `50,000` Class B ops/mo.
- **Used for:**
  - Compact `.jsonl.gz` replays: **~1.68 GB** across all 154 races (based on your current average of `10.9 MB/race`).
  - Parquet ML datasets: **~30 MB**.
  - Versioned XGBoost JSON model artifacts & eval reports: **~20–50 MB**.
  - **Total: ~1.75–1.9 GB** (~36% of the 5 GB free cap).

### Automatic Raw Cache Cleanup (Why Storage Stays Small)
Raw FastF1 `.ff1pkl` caches are huge and would quickly blow past the 5 GB limit. We protect against this in **two automatic layers**:
1. **Python context manager & CLI tool** — [trainer/cache_cleanup.py](file:///c:/Users/agarw/OneDrive/Documents/GitHub/Scittse-Backend/trainer/cache_cleanup.py) automatically isolates FastF1 cache per race in a temp folder and wipes it inside a `finally:` block even if a job crashes. It can also purge stray raw cache folders in GCS safely while refusing to delete `.jsonl.gz`, `.parquet`, or `.json` artifacts.
2. **GCS Object Lifecycle Rule** — [deploy/gcs_lifecycle_cleanup.json](file:///c:/Users/agarw/OneDrive/Documents/GitHub/Scittse-Backend/deploy/gcs_lifecycle_cleanup.json) automatically deletes anything accidentally uploaded under `fastf1_cache/` or `tmp/` after 1 day.

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph Ingest["1. Cloud Ingestion (2020-2026)"]
        FF1["FastF1 API (Cloud Run Job)"]
        CLN["Auto Cache Cleanup (trainer/cache_cleanup.py)"]
        GCS_R["GCS: Compact Replays (~1.68 GB)"]
        GCS_D["GCS: Parquet Datasets (~30 MB)"]
        BQ["BigQuery: Laps, Pits, Weather, Eval Rows"]
    end

    subgraph ML["2. Cloud ML Training (Vertex AI)"]
        VTR["Vertex AI Custom Training & HPT"]
        GCS_M["GCS: XGBoost JSON Models"]
        VMR["Vertex AI Model Registry"]
    end

    subgraph FS["3. Firestore Native (Always Free)"]
        FS_CK["FirestoreSaver (Agent Memory)"]
        FS_VEC["FirestoreVectorStore (RAG Handbook)"]
        FS_META["Metadata: Sessions, Models, Radio, Evals"]
    end

    subgraph Serve["4. Cloud Run Gateway (FastAPI)"]
        SM["StreamManager (20 Hz Telemetry)"]
        RS["Causal RaceState (Current Lap Only)"]
        ENG["Engines: Tyre ML, Coach, Strategy, Ops"]
        LG["LangGraph Race Engineer (Gemini + Tools)"]
        API["REST /api/pitwall/* and WS /ws/pitwall"]
    end

    subgraph Eval["5. 6-Layer Evaluation"]
        BT["Causal Backtester (DP Oracle + Monte Carlo)"]
        VE["Vertex AI Gen AI Evaluation"]
    end

    FF1 --> GCS_R
    FF1 --> GCS_D
    FF1 --> BQ
    FF1 --> CLN
    GCS_D --> VTR
    BQ --> VTR
    VTR --> GCS_M
    VTR --> VMR
    VTR --> FS_META
    GCS_M --> ENG
    GCS_R --> SM
    SM --> RS
    RS --> ENG
    ENG --> LG
    FS_CK <--> LG
    FS_VEC <--> LG
    LG --> FS_META
    LG --> API
    RS --> BT
    ENG --> BT
    LG --> BT
    BT --> VE
    VE --> FS_META
    VE --> BQ
```

---

## 3. Dataset Plan: 2020–2026 F1 Seasons (154 Races)

| Season | Races | Era Tag | Est. Driver-Laps | Est. Replay Size |
| :---: | :---: | :--- | :---: | :---: |
| 2020 | 17 | `HYBRID_13IN` | ~18,000 | ~185 MB |
| 2021 | 22 | `HYBRID_13IN` | ~23,500 | ~240 MB |
| 2022 | 22 | `GROUND_EFFECT_18IN` | ~23,000 | ~240 MB |
| 2023 | 22 | `GROUND_EFFECT_18IN` | ~24,000 | ~240 MB |
| 2024 | 24 | `GROUND_EFFECT_18IN` | ~26,500 | ~262 MB |
| 2025 | 24 | `GROUND_EFFECT_18IN` | ~26,500 | ~262 MB |
| 2026 | 23 | `ACTIVE_AERO_2026` | ~25,500 | ~250 MB |
| **Total** | **154** | **3 Regulation Eras** | **~167,000** | **~1.68 GB** |

### Extra Features Extracted per Lap
- **Timing & tyres:** `LapTime`, `S1/S2/S3`, `Position`, `Compound` (S/M/H/I/W), Pirelli **`c_compound` (`C1–C6`)**, `TyreLife`, `FreshTyre`, `Stint`, `PitInTime`, `PitOutTime`, `pit_loss_s`.
- **Weather (new):** `TrackTemp`, `AirTemp`, `Humidity`, `WindSpeed`, `Rainfall`, and `track_temp_delta_from_start` from `session.weather_data`.
- **Traffic / dirty air (new):** `gap_to_car_ahead_s`, `in_dirty_air` (`gap < 1.5s`), `drs_active_pct`.
- **Telemetry summary:** `avg_speed`, `max_speed`, `pct_full_throttle`, `pct_braking`, `brake_events`, peak braking `g_force`.
- **Context:** `reg_era`, `track_id`, `track_abrasiveness_prior`, `track_status`, `regime` (`DRY` / `CROSSOVER` / `WET`).

> **Important data note:** In `2024_british_grand_prix_r`, `track_status` stayed `GREEN` even during the rain crossover. Our `regime` detector will use **field-wide lap-time shifts + rainfall**, not just track status flags.

---

## 4. Tyre Degradation Model & Research Upgrades

We are **rebuilding the ML model from scratch** in `trainer/` (removing the old 5-race local baseline).

### Key Ideas From Academic & Open-Source Benchmarks
- **Cappello** — *A State-Space Approach to Modeling Tire Degradation in F1* ([F1_SSM_Paper](https://github.com/colecappello12/F1_SSM_Paper)): fuel + latent tire pace + pit stops as state resets.
- **Méndez & Thraves** — *AI-Assisted Decision Support for F1 Pit-Stop Strategy*: evaluates RL/ML policies against exact **QMIP / Dynamic Programming** benchmarks.
- **Avella et al.** — *Simulation Framework for F1 Race Strategy*: joint tyre, fuel, and ERS simulation.
- **Open-source FastF1 labs:** [f1-tyre-strategy](https://github.com/kylekapoor/f1-tyre-strategy) and [f1-strategy-lab](https://github.com/pyyroo-a/f1-strategy-lab).

### What We Fixed vs. Our First 5-Race Test
Earlier, our quick live model worked well (`MAE 0.569s`, `R² 0.555`), but the no-lag structural model overfit because of only 5 races (3 wet/mixed). The rebuild fixes every root cause:

1. **More data:** `5` races → **`154` races** (2020–2026).
2. **Absolute compounds:** Map FastF1's generic `SOFT/MED/HARD` to Pirelli's actual **`C1–C6`** per circuit.
3. **Fuel + track evolution:** Explicitly subtract fuel burn (`0.03–0.05 s/lap`) **and** smooth field-wide track evolution.
4. **Weather & traffic:** Add `TrackTemp`, `AirTemp`, `Rainfall`, and filter dirty-air laps (`gap < 1.5s`).
5. **Era awareness:** Tag `HYBRID_13IN`, `GROUND_EFFECT_18IN`, and `ACTIVE_AERO_2026`.
6. **Monotonic physics:** Enforce `monotone_constraints` on `tyre_life` so wear never decreases artificially with age.
7. **Uncertainty bands:** Predict **`P10 / P50 / P90` quantiles** instead of only an average line.
8. **Online stint calibration:** Reset latent tyre state at every pit stop and blend the global curve with the driver's live stint slope.

### The 3 Models Working Together
- **Model A (Structural Curve):** Monotonic XGBoost + Quantile `P10 / P50 / P90` for forward projections (`L+1..L+25`) and compound comparisons.
- **Model B (Live Residual & Cliff Detector):** Adds lag-1/lag-2 deg, rolling slope, 2nd-derivative acceleration, and lap telemetry for 1–3 lap ahead cliff warnings.
- **Model C (Online Stint Calibrator):** Lightweight Bayesian/EMA update running in pure Python inside Cloud Run.

---

## 5. How We Test & Prove Accuracy (6-Layer Evals)

| Layer | Method / Metrics | What It Proves |
| :--- | :--- | :--- |
| **1. Leakage-Free Splits** | Leave-One-Race-Out (LORO), GroupKFold-by-Stint, Season-Forward (`2020–2024 → 2025 → 2026`) | Model generalizes to unseen tracks and future seasons (never uses random K-Fold). |
| **2. Point Accuracy** | `MAE`, `RMSE`, `RMSE - MAE` gap, `R²` vs. compound-mean & linear baselines | Low typical error; small `RMSE - MAE` gap means fewer missed blowouts. Target dry `R²: 0.60–0.85`. |
| **3. Tail Risk / Uncertainty** | Pinball Loss (`P10/P50/P90`), CRPS, 80% interval coverage | Honest confidence bands around high-wear laps. |
| **4. Cliff Detection** | Absolute cliff-lap error, 1–3L warning recall, false alarm rate | Catches sudden late-stint drop-offs early enough to box. |
| **5. Counterfactual Strategy** | `±2 lap` hit rate vs. real stops, compound match %, Monte Carlo delta, **regret vs. exact DP oracle** | Strategies actually save race time, not just good regression scores. |
| **6. LangGraph Agent Evals** | Vertex AI `EvalTask` + grounding checks: numeric grounding, 2-compound rule, weakest-corner Recall@3, conciseness | Radio calls never hallucinate numbers or violate FIA rules. |

---

## 6. LangGraph Agent Design

### Flow
`ingest_context` → `trigger_router` → `engineer_agent` (Gemini) ⇄ `ToolNode` (max 4 hops) → `format_radio` (Pydantic JSON) → `persist_and_emit` (Firestore + `WS /ws/pitwall`)

- **Memory:** `FirestoreSaver` keyed by `session_id:driver_number`.
- **Anti-spam routing:** Routine green-flag laps exit at `trigger_router` (saves tokens and mimics real F1 radio discipline). LLM runs on real triggers (`SC`, `VSC`, `RED`, `BOX_NOW`, `PIT_WINDOW_OPEN`, `TYRE_CLIFF_RISK`, `UNDERCUT_THREAT`, `CROSSOVER`, `CORNER_LOSS_SPIKE`, `OUTLAP_WARMUP`, `DRS_WINDOW`) or user chat.

### The 10 LangChain `@tool`s
1. `get_race_context` — position, gaps, closing rates, DRS, track status, stint, weather.
2. `analyze_corner_deltas` — corner-by-corner time loss vs. reference, root cause & fix.
3. `get_corner_telemetry_trace` — brake point, peak brake %, apex speed, throttle pickup, gear/RPM.
4. `predict_tyre_degradation` — `P10 / P50 / P90` curve, health %, cliff lap & probability.
5. `optimize_pit_strategy` — pit now vs. stay out, compound pick, SC/VSC cheap stop, undercut/overcut, rejoin traffic.
6. `check_crossover_conditions` — field lap-time shift + rainfall detector.
7. `get_car_management_advisories` — inferred fuel lift-and-coast, ERS clipping, brake bias, out-lap warm-up.
8. `query_race_handbook` *(RAG)* — FIA rules, circuit guides, tyre playbook, past debriefs.
9. `update_strategy_plan` — saves Plan A / B / C to memory & Firestore.
10. `compare_with_actual_outcome` *(audit-only)* — hard-blocked in live causal mode; unlocked only for post-hoc evals.

---

## 7. Phased Roadmap (Cloud-Only Compute)

- **Phase 0 — Free-Tier GCP Setup & Cleanup**
  - Enable GCP APIs (`aiplatform`, `firestore`, `bigquery`, `storage`, `run`, `cloudbuild`, `artifactregistry`).
  - Set a \$5 billing budget alert; create Firestore `(default)` DB, BigQuery `scittse` dataset, GCS prefixes, and apply `deploy/gcs_lifecycle_cleanup.json`.
  - Add Artifact Registry cleanup policy (keep latest 2 image tags).
  - Delete the old 5-race baseline (`scripts/train_tyre_model.py` and `backend/pit_wall/models/`).
  - Update `requirements-cloud.txt` and add `requirements-trainer.txt` + `Dockerfile.trainer`.

- **Phase 1 — 2020–2026 Cloud Ingestion**
  - Build `trainer/pirelli_compounds.py` and `trainer/ingest_season.py` (wrapping FastF1 with `fastf1_temp_cache()` from `trainer/cache_cleanup.py`).
  - Run 7 sharded Cloud Run Jobs (`2020`–`2026`) → populate GCS replays + Parquet + BigQuery (~154 races, `< 2 GB` total).

- **Phase 2 — Clean-Slate ML Training & Tuning (Vertex AI)**
  - Build `trainer/features.py`, `trainer/train_tyre_deg.py`, and `trainer/submit_vertex_hpt.py`.
  - Train monotonic + quantile XGBoost and live cliff model using all 3 CV splits.
  - Upload native JSON models to GCS, register in Vertex AI Model Registry, log runs to Firestore.

- **Phase 3 — Firestore RAG Knowledge Base**
  - Add `knowledge/` docs (FIA rules, tyre playbook, radio protocol, circuit guides).
  - Build `backend/pit_wall/rag.py` and `trainer/index_knowledge.py` using `VertexAIEmbeddings` → `FirestoreVectorStore`.
  - Auto-index post-race debriefs after replay evaluations.

- **Phase 4 — Core Pit Wall Engines**
  - Build `replay_loader.py`, `state.py`, `tyre_model.py`, `telemetry_coach.py`, `strategy.py`, and `ops_monitor.py`.
  - Verify on dry races, mixed crossover (`2024 British GP`), and SC/VSC/Red (`2023 Dutch GP`).

- **Phase 5 — LangGraph Agent & API Integration**
  - Build `schemas.py`, `tools.py`, `graph.py`, `service.py`, and `backend/routes/pit_wall.py`.
  - Hook `StreamManager` into `PitWallService` with zero added replay latency.
  - Deploy updated `cloudbuild.yaml` with IAM bindings and Firestore/BQ/GCS/Vertex config.

- **Phase 6 — 6-Layer Evaluation Suite**
  - Build `backend/pit_wall/validator.py` (causal backtest + DP oracle) and `evals/run_evals.py` (Vertex AI `EvalTask` → Firestore + BigQuery).
  - Expose `/api/pitwall/validate`, `/api/pitwall/evals`, and `/api/pitwall/model/metrics`.

---

## 8. Planned Folder Structure

```text
Scittse-Backend/
├── docs/
│   └── PIT_WALL_IMPLEMENTATION_PLAN.md   # This plan
├── deploy/
│   └── gcs_lifecycle_cleanup.json        # Auto-deletes stray GCS raw caches after 1 day
├── trainer/
│   ├── __init__.py
│   ├── cache_cleanup.py                  # Auto FastF1 .ff1pkl cache purge (context mgr + CLI)
│   ├── pirelli_compounds.py              # 2020-2026 C1-C6 mapping & reg_era tags
│   ├── ingest_season.py                  # Cloud Run Job: FastF1 -> GCS + BigQuery
│   ├── features.py                       # Fuel, track evolution, dirty air, cliff labels
│   ├── train_tyre_deg.py                 # Monotonic + quantile XGBoost & CV splits
│   ├── index_knowledge.py                # knowledge/*.md -> FirestoreVectorStore
│   └── submit_vertex_hpt.py              # Vertex AI Custom Training & HPT launcher
├── backend/
│   ├── main.py                           # Mounts pit_wall_router + WS /ws/pitwall
│   ├── stream_manager.py                 # Hook feeding PitWallService
│   ├── routes/
│   │   └── pit_wall.py                   # /api/pitwall/* REST + WS /ws/pitwall
│   └── pit_wall/
│       ├── schemas.py, storage.py, replay_loader.py, state.py
│       ├── tyre_model.py, telemetry_coach.py, strategy.py, ops_monitor.py
│       ├── rag.py, tools.py, graph.py, validator.py, service.py
├── knowledge/                            # FIA rules, tyre playbook, circuits
├── evals/
│   └── run_evals.py                      # 6-layer backtest + Vertex AI EvalTask
├── Dockerfile                            # Serving image (requirements-cloud.txt)
├── Dockerfile.trainer                    # Cloud-only trainer image (requirements-trainer.txt)
├── requirements-cloud.txt
├── requirements-trainer.txt
└── cloudbuild.yaml
```

---

## 9. API Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/pitwall/status` | Active session, driver, lap, model version, Vertex/Firestore status |
| `POST /api/pitwall/driver` | Select driver & optional `reference_driver` |
| `GET /api/pitwall/briefing` | Full live snapshot (coaching, tyres, strategy, ops, radio) |
| `GET /api/pitwall/coaching` | Corner-by-corner time loss, root causes & fixes |
| `GET /api/pitwall/tyres` | `P10 / P50 / P90` curve, health %, cliff lap & calibration |
| `GET /api/pitwall/strategy` | Pit window, compound pick, SC/VSC, undercut/overcut, rejoin |
| `GET /api/pitwall/radio` | Proactive team radio log (from Firestore) |
| `POST /api/pitwall/chat` | Interactive LangGraph chat turn (`FirestoreSaver` memory) |
| `POST /api/pitwall/validate` | Causal replay backtest + DP-oracle regret |
| `GET /api/pitwall/evals` | Historical 6-layer eval scorecards |
| `GET /api/pitwall/model/metrics` | LORO, Stint-Group & Season-Forward CV metrics |
| `WS /ws/pitwall` | Live radio, updates, and plan changes |

---

## 10. References
- Cappello, C. — *A State-Space Approach to Modeling Tire Degradation in Formula 1 Racing* ([GitHub](https://github.com/colecappello12/F1_SSM_Paper))
- Méndez & Thraves — *AI-Assisted Decision Support for Formula 1 Pit-Stop Strategy: DRL & Mathematical Programming* (arXiv)
- Avella et al. — *A Simulation Framework for Formula 1 Race Strategy Based on Pit-Stop Optimization*
- [kylekapoor/f1-tyre-strategy](https://github.com/kylekapoor/f1-tyre-strategy) · [pyyroo-a/f1-strategy-lab](https://github.com/pyyroo-a/f1-strategy-lab)
- Google Cloud Always Free docs: Firestore (`1 GiB / 50K reads`), BigQuery (`10 GiB / 1 TiB query`), Cloud Storage (`5 GB us-central1`)
