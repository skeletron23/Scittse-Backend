# S.C.I.T.T.S.E. Backend — Comprehensive Interview Q&A Master Doc

> **Living Document:** Updated as each phase is implemented. Every question is tagged:
> - **`[BUILT]`** — Live in the repository and/or GCP right now.
> - **`[PLANNED]`** — Part of the approved Phase 1–6 roadmap ([PIT_WALL_IMPLEMENTATION_PLAN.md](file:///c:/Users/agarw/OneDrive/Documents/GitHub/Scittse-Backend/docs/PIT_WALL_IMPLEMENTATION_PLAN.md)).
> - **`[POSTMORTEM]`** — Real mistake discovered & fixed during engineering (interviewers LOVE these!).

---

## Table of Contents
1. [Elevator Pitch & System Architecture](#1-elevator-pitch--system-architecture)
2. [FastF1 Ingestion, Heap Merge & Telemetry Physics (`[BUILT]`)](#2-fastf1-ingestion-heap-merge--telemetry-physics-built)
3. [Compact Replay Streaming & Interpolation (`[BUILT]`)](#3-compact-replay-streaming--interpolation-built)
4. [FastAPI, Threading, Asyncio & WebSocket Fan-Out (`[BUILT]`)](#4-fastapi-threading-asyncio--websocket-fan-out-built)
5. [OpenF1 Live Telemetry Source (`[BUILT]`)](#5-openf1-live-telemetry-source-built)
6. [GCP Cloud Architecture, Free Tier & Security (`[BUILT]`)](#6-gcp-cloud-architecture-free-tier--security-built)
7. [Automated Cache Cleanup & Storage Engineering (`[BUILT]`)](#7-automated-cache-cleanup--storage-engineering-built)
8. [CI/CD, Docker & Dependency Resolution (`[BUILT]`)](#8-cicd-docker--dependency-resolution-built)
9. [ML Tyre Degradation & Legacy Postmortem (`[POSTMORTEM]` / `[PLANNED]`)](#9-ml-tyre-degradation--legacy-postmortem-postmortem--planned)
10. [Pit Strategy Optimization & Corner Coaching (`[PLANNED]`)](#10-pit-strategy-optimization--corner-coaching-planned)
11. [LangChain, LangGraph, RAG & Firestore Vector Search (`[PLANNED]`)](#11-langchain-langgraph-rag--firestore-vector-search-planned)
12. [6-Layer Evaluation & Anti-Leakage Backtesting (`[PLANNED]`)](#12-6-layer-evaluation--anti-leakage-backtesting-planned)
13. [System Design Scaling, Failure Modes & Trade-Offs](#13-system-design-scaling-failure-modes--trade-offs)

---

## 1. Elevator Pitch & System Architecture

### Q1. Give a 60-second overview of `Scittse-Backend`. `[BUILT]`
**A:** S.C.I.T.T.S.E. is a real-time Formula 1 telemetry gateway, replay engine, and AI Pit Wall Race Engineer backend. It is built with FastAPI and deployed on Google Cloud Run (`us-central1`, `min-instances=0`). Historical F1 races are pre-exported from FastF1 into compact 5 Hz gzipped JSONL bundles stored in Google Cloud Storage (~10.9 MB/race) and streamed at 20 Hz via linear interpolation over WebSockets (`WS /ws/telemetry`). A unified `StreamManager` handles pause, resume, lap seek, and `0.25x–16x` playback speed across compact replays, local FastF1 cache, and live OpenF1 feeds. The next phases add a cloud-only 2020–2026 ML tyre degradation pipeline (BigQuery + Vertex AI) and a LangGraph + Gemini Race Engineer backed by Firestore Native for memory and RAG vector search.

### Q2. Why separate the backend and frontend into two repositories? `[BUILT]`
**A:** Independent deployment lifecycles and hosting economics. The React frontend builds statically on Netlify CDN (`https://scittse.netlify.app`), while the Python backend runs as a stateful WebSocket container on Cloud Run. The backend exposes a stable REST + WebSocket contract, enforces CORS explicitly, and can scale or be rewritten without redeploying the UI.

### Q3. Explain the `TelemetrySource` abstraction in `backend/sources/base.py`. `[BUILT]`
**A:** It's an abstract base class (`ABC`) enforcing the **Strategy / Adapter pattern**. All three sources — `CompactReplaySource`, `FastF1ReplaySource`, and `OpenF1LiveSource` — implement `frames() -> Iterator[dict]` and `source_name -> str`, yielding identical envelopes (`session_init`, `track_status`, `lap_complete`, and `telemetry`). `StreamManager` and the frontend never care where the data originated.

### Q4. Why use `session_init` as a separate envelope instead of repeating track coordinates in every frame? `[BUILT]`
**A:** Track outline (~320 `{x,y}` points), corners, and driver roster are static for the entire session. Sending them once at stream start cuts WebSocket bandwidth dramatically, lets late-joining clients immediately receive cached `stream_manager.session_init` and `stream_manager.track_status`, and guarantees the frontend clears stale state from any prior race.

---

## 2. FastF1 Ingestion, Heap Merge & Telemetry Physics (`[BUILT]`)

### Q5. How do you synchronize 20+ drivers' telemetry streams chronologically in `FastF1ReplaySource`? `[BUILT]`
**A:** A **k-way min-heap merge** using Python's `heapq`. Each driver's enriched telemetry is stored as a lightweight sorted list of tuples (`_telemetry_to_records`) with a cursor. The heap holds `(session_timestamp, stream_idx, record)`. Each loop iteration pops the earliest global frame across all drivers in `O(log K)` time (where `K ≈ 20` drivers), advances that driver's cursor, and pushes its next record.
- **Why tuples instead of dicts in the heap?** Much lower memory overhead and faster comparisons across ~300K–550K frames per race.
- **Why not concatenate and `sort()` one giant DataFrame?** Huge peak RAM spike and slower sorting; k-way merge stays linear-memory and streams naturally as a generator.

### Q6. What happens if two drivers have the exact same timestamp in `heapq`? `[BUILT]`
**A:** The tuple format is `(timestamp, stream_idx, record)`. Because `stream_idx` is unique per driver, Python breaks timestamp ties deterministically on `stream_idx` and never tries to compare `record` tuples directly.

### Q7. How does `_enrich_telemetry_with_laps` attach `LapNumber`, `Compound`, `TyreLife`, `Position`, and `in_pit`? `[BUILT]`
**A:** Using `pandas.merge_asof(..., left_on="_session_s", right_on="_lap_start_s", direction="backward")`. High-frequency car telemetry doesn't carry lap-level metadata directly, so a backward as-of join matches every telemetry sample to the most recent lap start at or before that timestamp in `O(N + M)` sorted time.
- **`in_pit` detection:** Computed cleanly from timestamps: `(_session_s >= _pit_in_s) | (_session_s <= _pit_out_s)`.
- **Per-lap distance:** Resets to zero per lap via `merged["Distance"] - merged.groupby("_lap_number")["Distance"].transform("min")`, clipped at `>= 0`.

### Q8. Explain the Virtual Brake Sensor math in `_calibrate_brake` and `_build_frame_from_record`. `[BUILT]`
**A:** FastF1's public `Brake` channel is **binary (`0` or `1`)**, not a real 0–100% hydraulic pressure sensor. To give realistic brake intensity:
1. Compute longitudinal acceleration `g_force = (dv / dt) / 9.81` (only when `0 < dt < 5.0` to reject timestamp gaps).
2. Subtract aerodynamic drag deceleration approximated as `drag_g = (speed_ms / 83.33) ** 2` (roughly ~1G drag around 300 km/h, scaling with `v²`).
3. Remaining mechanical braking deceleration is `mech_g = max(0, abs(g_force) - drag_g)`.
4. Calibrate per driver using their peak `mech_g` while braking (`_calibrate_brake`, fallback `3.0G`) so brake % maps to `0–100%`.
5. Smooth noisy differentiation spikes with a **9-sample moving average** (`brake_history`).

### Q9. How do you compute `normalise_coords` without distorting the circuit shape? `[BUILT]`
**A:** A **square, aspect-ratio-preserving mapping** in `compute_bounds` + `normalise_coords`:
- Take `max_dim = max(max_x - min_x, max_y - min_y)` with `padding_pct` (3–4%).
- Center the shorter axis using `offset_x = (max_dim - track_width) / 2` and `offset_y = (max_dim - track_height) / 2`.
- Divide both axes by `max_dim`. This maps every track into `[0, 1] x [0, 1]` with zero stretching regardless of whether the track is tall or wide.
- **Why a shared bounding box across all drivers?** If each driver normalized to their own min/max, cars that retired early or entered the pit lane would appear displaced relative to the track outline!

### Q10. Why pick the fastest lap for `track_outline` and use `np.interp` for corners? `[BUILT]`
**A:** The fastest clean lap gives the smoothest racing line without pit-lane detours or yellow-flag weaving, downsampled to ~320 points for fast canvas rendering. Corner markers from FastF1's `circuit_info.corners` give `Distance` along the lap — `np.interp(cdist, d_clean, x_clean)` accurately projects each corner onto the exact same normalized coordinate system as the outline.

### Q11. Explain `normalize_drs` and `map_track_status`. `[BUILT]`
**A:**
- **DRS:** Raw FIA/FastF1 values encode states as integers: `>= 10` (typically `10, 12, 14`) means `2` (ACTIVE/OPEN), `8` means `1` (AVAILABLE), anything else is `0` (OFF).
- **Track status:** FastF1 sometimes concatenates active flags like `"12"` or `"26"`. `map_track_status` takes the primary code (`code[0]`) and maps `"1"→GREEN`, `"2"→YELLOW`, `"4"→SC`, `"5"→RED`, `"6"→VSC`, `"7"→VSC_ENDING`.

### Q12. What is `safe_cast` and why is it necessary? `[BUILT]`
**A:** FastF1/Pandas telemetry frequently mixes `None`, `float('nan')`, and strings across sessions. `safe_cast(val, cast_type, default)` guards against `None`, `NaN`, `ValueError`, and `TypeError` in one place so a single bad sample never crashes a 350,000-frame stream.

### Q13. Why does `get_current_turn` check `abs(corner["distance"] - car_distance) < 100`? `[BUILT]`
**A:** Corner apexes are single distance markers (meters into the lap), whereas braking, apex, and exit span roughly 100 m around that point. It's a simple, fast `O(C)` check (`C ≤ 27` corners). *Known trade-off / improvement for Phase 4:* In tight chicane/complex sequences (like Maggotts-Becketts), corners closer than 200 m overlap; Phase 4's `telemetry_coach.py` should use **nearest corner or Voronoi distance segments** between consecutive corners!

---

## 3. Compact Replay Streaming & Interpolation (`[BUILT]`)

### Q14. Why invent the `.jsonl.gz` compact replay format instead of running FastF1 in Cloud Run? `[BUILT]`
**A:** FastF1 takes gigabytes of RAM/disk cache, pulls heavy scientific libraries (`pandas`, `scipy`, `matplotlib`), and takes 15–45 seconds to load a single race. Pre-exporting races with `scripts/export_replay.py` to 5 Hz gzipped JSONL cuts each race to **~10.9 MB on disk** and streams in **~50 MB RAM** with instant startup — fitting comfortably inside Cloud Run's free tier.

### Q15. How does `export_replay.py` preserve key events while downsampling to 5 Hz? `[BUILT]`
**A:** It uses edge-triggered bypasses (`important_edge`): it always emits the very first frame for a driver, **every lap transition**, **every `in_pit` edge (`False↔True`)**, every `track_status` event, and every `lap_complete` event. Between those edges, it throttles telemetry frames to `min_dt = 1.0 / target_hz` (0.2s at 5 Hz).

### Q16. Explain how `CompactReplaySource` turns 5 Hz files into smooth 20 Hz playback. `[BUILT]`
**A:** It maintains a per-driver `deque` buffer and a `prev_frame` dict, reading ahead lazily from the gzip stream only up to `sim_ts + 1.0 * max(1.0, speed_mult)` seconds! Every `TICK_INTERVAL_S = 0.05s` (20 Hz), for each driver it advances `prev_frame` up to `sim_ts` and calls `_interpolate_driver(prev_frame, next_frame, sim_ts)`:
- Computes `alpha = clamp((sim_ts - ta) / (tb - ta), 0, 1)`.
- Linearly interpolates continuous channels (`x`, `y`, `speed`, `rpm`, `throttle`, `brake`, `g_force`).
- Picks discrete channels (`gear`, `drs`, `lap`, `turn`, `position`, `compound`, `tyre_life`, `in_pit`, `track_status`) from the closer endpoint (`a if alpha < 0.5 else b`).
- **Lap-wrap guard:** `dist = da + (db - da) * alpha if db >= da else (da if alpha < 0.5 else db)` — prevents distance from linearly sweeping backward from 5,800 m → 0 m across the start/finish line!
- **Gap guard:** If `span <= 0` or `span > 5.0` (e.g., red flag / missing telemetry), it returns `a` un-interpolated instead of teleporting smoothly across a gap.

### Q17. Why use wall-clock anchor pacing instead of `time.sleep(0.05)`? `[BUILT]`
**A:** Naive `sleep(dt)` accumulates OS scheduling jitter and processing overhead, causing playback to drift slower over a 90-minute race. Both `FastF1ReplaySource` and `CompactReplaySource` anchor `(anchor_sim, anchor_real, anchor_speed)` and compute `sim_ts = anchor_sim + (now - anchor_real) * anchor_speed`. Whenever the user pauses/resumes or changes playback speed (`0.25x–16x`), the anchors reset cleanly with zero jump or drift.

### Q18. What is the purpose of `_MANIFEST_TTL_S = 300.0` in `compact_replay.py`? `[BUILT]`
**A:** In-memory TTL cache for `manifest.json` (5 minutes). It avoids hitting GCS Class B read operations on every `/api/sessions/cached` call while still letting newly exported replays appear within 5 minutes (or immediately via `?refresh=true`).

### Q19. Why does `CompactReplaySource` filter `session_init["session"]["drivers"]` when specific drivers are requested? `[BUILT]`
**A:** So the frontend roster, legend, and state match the exact filtered driver subset instead of expecting telemetry frames for drivers that aren't being emitted.

---

## 4. FastAPI, Threading, Asyncio & WebSocket Fan-Out (`[BUILT]`)

### Q20. Why does `StreamManager` run the source loop in a background `threading.Thread` instead of an `asyncio` task? `[BUILT]`
**A:** Gzip decompression, JSON parsing, FastF1 loading, and `websocket-client` blocking reads are CPU/blocking-I/O operations. Running them directly on FastAPI's event loop would freeze HTTP endpoints and WebSocket pings for all clients. Running the producer in a daemon thread and bridging frames via `loop.call_soon_threadsafe(self._broadcast_async, payload)` keeps the asyncio loop responsive.

### Q21. How do you prevent one slow WebSocket client from blocking or crashing the whole server? `[BUILT]`
**A:** Each subscriber gets its own bounded `asyncio.Queue(maxsize=1024)`. When a queue is full inside `_broadcast_async`, it drops the **oldest** frame (`get_nowait()`) and enqueues the newest (`put_nowait()`). This gives **bounded memory**, **zero cross-client blocking**, and **fresh-state preference** (for live telemetry, showing the latest car position is better than stalling on stale frames).

### Q22. Why are `self._stop_event` and `self._pause_event` replaced with fresh `threading.Event()` instances on every `start()`? `[BUILT]`
**A:** If a previous worker thread is still shutting down when `start()` is called again (e.g., user seeks lap or switches races rapidly), mutating a shared event could accidentally clear the stop signal meant for the old worker or wake it unexpectedly. Capturing local references `stop_ev = self._stop_event` and `pause_ev = self._pause_event` guarantees complete isolation between stream generations.

### Q23. How does `seek_lap` work right now, and what is its trade-off? `[BUILT]`
**A:** `seek_lap(lap)` restarts the stream with the saved `source_config` and `start_lap=lap`. Because `.jsonl.gz` is sequential (not random-access indexed), seeking scans forward past earlier laps and skips emitting them until `lap >= start_lap` (while still retaining the latest `pending_track_status`).
- *Trade-off:* Very simple and low RAM; seeking to lap 50 of a 55 MB compressed file takes ~1–2 seconds.
- *Future optimization:* Add byte-offset checkpoints or per-lap chunk files if instant seeking becomes critical.

### Q24. What happens when a new WebSocket client connects mid-race? `[BUILT]`
**A:** `websocket_endpoint` immediately replays the latest cached `session_init`, `track_status`, and `stream_state` snapshots before entering the `while True: payload = await q.get()` loop. The late joiner renders the circuit map, corners, flag status, and playback speed immediately without waiting for the next control event.

### Q25. Why use FastAPI's `lifespan` context manager instead of deprecated `@app.on_event`? `[BUILT]`
**A:** `lifespan` guarantees clean startup/shutdown ordering: it captures `asyncio.get_running_loop()` into `stream_manager.set_loop(...)` before accepting traffic and calls `stream_manager.stop()` in `finally:` on SIGTERM so background threads exit cleanly during Cloud Run scale-down.

### Q26. Why is `--workers 1` and `--max-instances=1` set on Cloud Run? `[BUILT]`
**A:** `StreamManager` currently holds playback state and WebSocket subscriber queues in-process in RAM. With multiple workers or instances, a client's `POST /api/stream/pause` could hit worker A while its `WS /ws/telemetry` lives on worker B. To scale horizontally beyond 1 instance later, you'd move stream state/pub-sub to a shared broker (e.g., Redis Pub/Sub / Memorystore) or sticky session routing per room ID.

---

## 5. OpenF1 Live Telemetry Source (`[BUILT]`)

### Q27. How does `OpenF1LiveSource` handle unknown circuits during a live session? `[BUILT]`
**A:** It checks incoming `(x, y)` coordinates against `circuit_bounds.json`. If the circuit isn't listed, it enters `__adaptive__` mode, initializing a bounding box around the first car coordinate and dynamically expanding `min_x/max_x/min_y/max_y` as cars drive around the track. The frontend similarly draws the track dynamically from the longest `trackPathsRef` trail until a static outline exists!

### Q28. What concurrency primitive connects OpenF1's WebSocket reader thread to `frames()`? `[BUILT]`
**A:** A thread-safe `queue.Queue(maxsize=2048)` with a `None` sentinel pushed in `finally:` so the consumer exits cleanly when the socket closes or errors.

### Q29. What are the current limitations of `OpenF1LiveSource`? `[BUILT]`
**A:** Good honest answer interviewers love: `compound`, `tyre_life`, and `in_pit` currently default to `None`/`False`, `track_status` defaults to `"1"`, and it doesn't yet subscribe to OpenF1's `stints`/`pit`/`race_control` topics or auto-reconnect on dropped sockets. Those are straightforward extensions for full live parity with replay mode.

---

## 6. GCP Cloud Architecture, Free Tier & Security (`[BUILT]`)

### Q30. Why did you remove PostgreSQL (Cloud SQL) and split storage across GCS, Firestore, and BigQuery? `[BUILT]`
**A:** A managed Cloud SQL instance bills 24/7 (~₹600–850+/month minimum) even with zero users. Splitting by workload matches each GCP service's **strength and Always Free tier**:
- **Cloud Storage (`5 GB` free in `us-central1`):** Blob storage for `.jsonl.gz` replays, Parquet datasets, XGBoost JSON models (~1.75–1.9 GB total for all 154 races from 2020–2026!).
- **Firestore Native `(default)` (`1 GiB`, `50K` reads/day, `20K` writes/day free):** Low-latency OLTP store for LangGraph conversation checkpoints, kNN vector search (RAG), radio logs, and model run metadata.
- **BigQuery (`10 GiB` storage + `1 TiB` queries/mo free):** Columnar OLAP warehouse for ~167K lap rows, pit stops, weather samples, and eval comparisons (~25–50 MB total — `<0.5%` of free quota).
Result: **\$0 idle database cost** and cleaner separation of OLTP / OLAP / Blob storage.

### Q31. What subtle free-tier traps did you catch and avoid on GCP? `[BUILT]`
**A:** Four real ones:
1. **Firestore named databases don't qualify for the free tier** — only `(default)` does (`freeTier: true` verified!).
2. **Firestore vector kNN reads bill differently:** 1 read per batch of up to **100 vector index entries** scanned (vs. 1,000 for regular indexes). Keeping the RAG handbook focused (~300–600 chunks) keeps each RAG search to ~3–6 reads.
3. **BigQuery Sandbox (no billing) vs. Billing-linked Always Free:** Sandbox caps storage *lifetime* (non-refundable on delete), blocks DML (`UPDATE/DELETE`), and **expires tables after 60 days**. Linking billing with a `₹200` budget alert unlocks permanent monthly free tiers.
4. **GCS Always Free region & raw cache trap:** Only specific US regions (`us-central1`, `us-east1`, `us-west1`) get the 5 GB free tier, and storing raw uncompressed FastF1 `.ff1pkl` caches would blow past 5 GB quickly.

### Q32. How does your backend authenticate to GCP without API keys or JSON keyfiles? `[BUILT]`
**A:** Using **Google Cloud IAM & Application Default Credentials (ADC)**. Cloud Run runs as the project's compute service account (`60837534640-compute@developer.gserviceaccount.com`) granted scoped roles (`aiplatform.user`, `datastore.user`, `bigquery.dataEditor`, `bigquery.jobUser`, `storage.objectAdmin`, `artifactregistry.writer`, `run.admin`, `logging.logWriter`). No secret keys are ever committed to Git or placed in `.env`.

### Q33. Why use `--session-affinity` and `--timeout=3600` on Cloud Run? `[BUILT]`
**A:** `--session-affinity` helps route reconnects from the same client to the same container revision while active, and `--timeout=3600` (60 minutes, Cloud Run's max request timeout) prevents WebSocket streams from being killed prematurely during a full Grand Prix replay (default timeout is only 5 minutes!).

### Q34. What cost guardrails are currently active in production? `[BUILT]`
**A:**
- Cloud Run `--min-instances=0` (scales to zero when idle) and `--max-instances=1`.
- Artifact Registry cleanup policy (`deploy/ar_cleanup_policy.json`): `keep-latest-2` + `delete-old-versions` (>24h), currently `205.85 MB` vs. `512 MB` free cap.
- GCS lifecycle rule (`deploy/gcs_lifecycle_cleanup.json`): auto-deletes `fastf1_cache/` and `tmp/fastf1_cache/` after 1 day + aborts incomplete multipart uploads.
- GCP Billing Budget Alert: `₹200` monthly budget alerting at `50%`, `90%`, `100%`, `150%`.

---

## 7. Automated Cache Cleanup & Storage Engineering (`[BUILT]`)

### Q35. Explain how `trainer/cache_cleanup.py` prevents storage leaks safely. `[BUILT]`
**A:** Two defensive layers:
1. **`fastf1_temp_cache()` context manager:** Creates an isolated temp dir per job, optionally enables `fastf1.Cache.enable_cache()`, and **unconditionally removes the directory in `finally:`** (even if FastF1 crashes mid-race) plus registers an `atexit` backup hook.
2. **CLI purge tool (`purge_local_cache` / `purge_gcs_cache`):** Uses strict **allowlists and denylists** — only deletes `*.ff1pkl` and `fastf1_http_cache.sqlite*`, refuses to delete protected extensions (`.jsonl.gz`, `.parquet`, `.json`, `.csv`, `.md`, `.py`), refuses to scan `/` or home dirs, and blocks protected GCS prefixes (`""`, `replays`, `datasets`, `models`, `evals`, `knowledge`). Supports `--dry-run`, `--max-age-hours`, and `--json`.

### Q36. Why have *both* Python cleanup and a GCS Lifecycle Rule? `[BUILT]`
**A:** **Defense in depth.** If a Cloud Run Job is OOM-killed (`SIGKILL`) or a container crashes before Python's `finally:` or `atexit` can run, any stray blob uploaded under `fastf1_cache/` or `tmp/fastf1_cache/` is still automatically swept by GCS after 1 day.

---

## 8. CI/CD, Docker & Dependency Resolution (`[BUILT]`)

### Q37. Why maintain *two* Dockerfiles (`Dockerfile` vs. `Dockerfile.trainer`) and two requirements files? `[BUILT]`
**A:** To separate **serving** from **ML training**. The Cloud Run serving container (`requirements-cloud.txt`) stays small (`205.85 MB`), boots fast, and never installs `fastf1`, `xgboost`, `scikit-learn`, `optuna`, or `scipy`. All heavy ingestion, hyperparameter tuning, and RAG indexing run inside `Dockerfile.trainer` on Cloud Run Jobs / Vertex AI Custom Jobs.

### Q38. Describe a real dependency conflict you solved before deploying. `[BUILT]`
**A:** Checking PyPI `requires_dist` before running Cloud Build caught three conflicts across LangChain's GCP ecosystem:
- `langchain-google-firestore 0.5.0` pins `langchain-core<1.0.0` AND `google-cloud-storage<3.0.0,>=2.18.2`.
- `langchain-google-vertexai 3.3.0` requires `langchain-core>=1.8.0` (incompatible!), so we pinned `>=2.1.0,<3.0.0`.
- `langgraph-checkpoint-firestore 0.3+/0.4.0` requires `langgraph-checkpoint>=4.1.1`, so we pinned `>=0.2.0,<0.3.0`.
Catching these upfront meant the Docker build succeeded cleanly on the first try (`langchain-0.3.30`, `langgraph-0.6.11`, `langchain-google-vertexai-2.1.2`, `langchain-google-firestore-0.5.0`, `langgraph-checkpoint-firestore-0.2.2`, `google-cloud-storage-2.19.0`).

### Q39. Why did the first Cloud Build fail at `docker push` and how did you fix it? `[BUILT]`
**A:** On a fresh GCP project, the default compute service account lacked `roles/artifactregistry.writer`, `roles/run.admin`, `roles/iam.serviceAccountUser`, and `roles/logging.logWriter`. Adding those roles both directly and into our idempotent `deploy/setup_gcp_phase0.ps1` script fixed the push & deploy immediately and kept infrastructure-as-code reproducible.

---

## 9. ML Tyre Degradation & Legacy Postmortem (`[POSTMORTEM]` / `[PLANNED]`)

### Q40. Tell me about a real ML bug you found in your old model. `[POSTMORTEM]`
**A:** The legacy model in the frontend repo (`ml/models/tire_model_metrics.json`) predicted **raw `FuelCorrectedLapTime`** and looked great globally (`R² = 0.885`, `RMSE = 3.34s`). When I audited **per-circuit metrics** and **feature importance**, I discovered the trap:
- `CircuitEncoded` importance = **`22,670`**, `Pressure` = **`3,935`**, while `TyreLife` = **`20.1`** and `CompoundOrdinal` = **`7.45`**!
- The model was just memorizing each track's lap length (Spa ~105s vs Spielberg ~67s).
- **Per-circuit `R²` was negative on 22 of 23 tracks** (Belgian `-50.89`, Japanese `-34.01`, Canadian `-30.02`, Abu Dhabi `-24.58`).
**Fix:** Predict **degradation delta (`deg_penalty_s`)** relative to each stint's causal baseline after subtracting fuel burn and smooth field-level track evolution.

### Q41. What happened in your first quick 5-race prototype, and why expand to 2020–2026 (154 races)? `[POSTMORTEM]`
**A:** On the 5 local replays (`3,635` clean green-flag laps):
- The **live model** (with lag-1 observed stint deg + lap telemetry) cut Leave-One-Race-Out MAE by **~41%** (`0.569s`, `R² = 0.555` vs. `0.964s` mean baseline).
- The **structural no-lag model** overfit (`MAE = 1.10s`, `R² = -0.27`) because 3 of the 5 races had wet/drying transitions (`2023 Zandvoort`, `2024 Silverstone`, `2025 Silverstone`).
- Also discovered a real data quirk: in **`2024 British GP`**, `track_status` stayed **`GREEN`** throughout the rain crossover!
Expanding to **154 races (`2020–2026`, ~167K driver-laps)** adds weather (`TrackTemp`, `AirTemp`, `Rainfall`), dirty-air gaps, Pirelli `C1–C6` compound mappings, and 3 regulation eras (`HYBRID_13IN`, `GROUND_EFFECT_18IN`, `ACTIVE_AERO_2026`).

### Q42. Why map FastF1 compounds (`SOFT`/`MEDIUM`/`HARD`) to Pirelli `C1–C6`? `[PLANNED]`
**A:** Pirelli designates 3 consecutive compounds per weekend as S/M/H. So `HARD` at Silverstone is `C1` (ultra-durable), while `HARD` at Monaco is `C3` (much softer). Mapping to the actual chemical compound lets the ML model transfer physical degradation rates across circuits!

### Q43. How do you decompose lap time to isolate *true* tyre degradation? `[PLANNED]`
**A:** `lap_time = base_car_pace + fuel_penalty(lap) + track_evolution(session_lap) + tyre_deg(compound, age, temp, era) + dirty_air + noise`.
- **Fuel burn:** Normalize to empty-tank reference (`fuel_burn_rate ≈ 0.03–0.05 s/lap` scaled by track length/fuel mass). Without this, cars getting faster from lighter fuel masks tyre wear!
- **Field track evolution:** Subtract the smooth median pace trend of green-flag dry cars so rubbering-in / drying track isn't misattributed to tyres.
- **Dirty-air filtering:** Flag/exclude laps with `gap_to_car_ahead_s < 1.5s`.
- **Stint reset:** Pit stops reset `tyre_life` and latent tyre state to zero.

### Q44. Why enforce `monotone_constraints` on `tyre_life` in XGBoost? `[PLANNED]`
**A:** Unconstrained trees can fit noisy dips (e.g., predicting a 22-lap-old tyre is *faster* than a 19-lap-old tyre because a driver pushed on clear track after a pit stop window). Enforcing non-decreasing wear on `tyre_life` encodes domain physics and eliminates nonsensical pit strategy recommendations.

### Q45. Why train Quantile Regression (`P10 / P50 / P90`) instead of only predicting the mean? `[PLANNED]`
**A:** Strategists don't just optimize the average lap time — they manage **tail risk** (hitting a thermal/structural cliff). `P50` gives expected pace, while `P90` captures the worst-case blowout risk on high-age tyres so the pit wall knows when staying out one extra lap becomes dangerous.

### Q46. How does online per-stint state-space calibration work at runtime? `[PLANNED]`
**A:** Like Cappello's Bayesian State-Space Model (`F1_SSM_Paper`): the cloud-trained XGBoost curve serves as the **prior**, and once the driver completes 2–3 clean green laps on a new set, an EMA/Bayesian update shrinks the prediction toward the driver's *actual observed stint slope* (handling circuit-day quirks like unexpected track temp drops or graining).

### Q47. Why run pure-Python XGBoost JSON inference in Cloud Run? `[PLANNED]`
**A:** Exporting trained models via `save_model("*.json")` lets a tiny ~40-line tree walker run inference with **zero `xgboost`/`scikit-learn` dependency** in the serving container — saving image size, cold-start time, and RAM while matching XGBoost outputs exactly.

---

## 10. Pit Strategy Optimization & Corner Coaching (`[PLANNED]`)

### Q48. How does corner-by-corner time-loss coaching compute `delta_s` and root causes? `[PLANNED]`
**A:** Align both the target driver and reference driver (teammate, leader, or own PB on same compound) by lap `distance`. For each corner segment compute `delta_s = sum(ds / v_driver) - sum(ds / v_ref)` (or timestamp difference across entry→exit). Classify the primary physical cause from telemetry channels:
- **Early braking:** brake onset distance earlier than ref (`throttle→brake` edge).
- **Overslowing / mid-corner grip deficit:** lower minimum apex speed & higher off-throttle time.
- **Late throttle / poor exit traction:** throttle pickup distance later after apex → penalized all down the next straight.
- **Straight-line / DRS deficit:** lower top speed, `drs` state difference, or flat speed plateau (ERS clipping proxy).
- **Tyre-induced vs. driver error:** loss spreading across multiple high-speed corners at high `tyre_life` flags wear; sudden single-turn spike flags driver error.

### Q49. What sensor limitations do you disclose honestly for F1 Race Engineer duties? `[PLANNED]`
**A:** FastF1/compact replays do **not** contain brake/tyre surface temperatures, live fuel mass, steering angle, or ERS battery SOC%. Therefore, brake-bias, fuel lift-and-coast, ERS clipping, and understeer/oversteer suggestions are explicitly labeled as **telemetry-inferred proxies**, never misrepresented as raw sensor telemetry.

### Q50. How does the Pit Strategy Optimizer decide `BOX NOW` vs. `STAY OUT`? `[PLANNED]`
**A:** It runs a rolling-horizon Dynamic Programming / rollout simulation over remaining laps comparing:
- Cumulative predicted lap times (using Model A/B/C + `P10/P50/P90`) for pitting on lap `L`, `L+1`, ..., `L+15`.
- Dynamic **pit lane loss**: ~21–24s under `GREEN`, dropping to ~11–13s under `VSC`/`SC` ("cheap stop window"!).
- **F1 2-compound dry rule:** Must use at least two different slick compounds in a dry race.
- **Undercut / overcut check:** Compares fresh-tyre delta over 1–2 laps against the live gap to the car ahead/behind.
- **Clean-air rejoin prediction:** Subtracts pit loss from driver's race elapsed time to predict exact rejoin position and warn about traffic/blue flags.

### Q51. How do you detect a wet/dry crossover when `track_status` says `GREEN`? `[PLANNED]`
**A:** Learned from `2024 British GP`: monitor the **rolling field-wide median lap-time shift** relative to recent dry baseline (plus any pit-stop compound switches to `INTERMEDIATE`/`SOFT`). If multiple cars lose `>2–3s/lap` simultaneously under green flags (or Inter runners suddenly lap `>3s` faster than slicks), trigger `CROSSOVER_DETECTED`!

---

## 11. LangChain, LangGraph, RAG & Firestore Vector Search (`[PLANNED]`)

### Q52. Why use LangGraph instead of a simple single-prompt LLM call? `[PLANNED]`
**A:** A pit wall engineer needs **stateful memory**, **multi-step tool orchestration**, **conditional routing**, and **structured outputs**:
- `ingest_context` → `trigger_router` → `engineer_agent` (Gemini) ⇄ `ToolNode` (capped at 4 hops) → `format_radio` (Pydantic `RadioTransmission`) → `persist_and_emit`.
- **Token & latency discipline:** On routine green-flag laps with no alert, `trigger_router` exits immediately without invoking the LLM — mimicking real F1 radio silence and keeping costs near zero!

### Q53. Why isolate thread IDs as `"{session_id}:{driver_number}"` in `FirestoreSaver`? `[PLANNED]`
**A:** Each driver has an independent race engineer, active strategy (`PLAN A/B/C`), and radio history. Keying LangGraph checkpoints by session + driver prevents cross-contamination when switching drivers mid-replay and survives Cloud Run scale-to-zero restarts.

### Q54. What belongs in RAG (`FirestoreVectorStore`) vs. LangChain `@tool`s? `[PLANNED]`
**A:**
- **NOT RAG (use deterministic `@tool`s):** Live lap times, corner deltas, tyre deg predictions, gaps, pit windows. Dynamic numerical state should never come from semantic similarity search.
- **YES RAG (`FirestoreVectorStore` + `text-embedding-005`):** Static/semi-static domain knowledge — FIA Sporting Regulations (2-compound rule, VSC delta, red-flag tyre changes), circuit corner guides (Copse, Maggotts-Becketts, Zandvoort banking), tyre playbook, radio protocol, and auto-indexed past race debriefs.

### Q55. How do you stop the LLM from hallucinating lap numbers or deltas? `[PLANNED]`
**A:** Four layers of defense:
1. All numbers come strictly from typed `@tool` outputs (never memorized).
2. `with_structured_output(RadioTransmission)` enforces typed fields (`evidence_used`, `urgency`, `pit_call`, `corner_ref`).
3. System prompt mandates citing only numbers present in the current turn's tool payloads.
4. Automated **numeric grounding check** in Vertex AI `EvalTask` verifies every number in the generated radio text matches a tool output!

---

## 12. 6-Layer Evaluation & Anti-Leakage Backtesting (`[PLANNED]`)

### Q56. Why does random K-Fold fail on F1 tyre degradation data? `[PLANNED]`
**A:** **Severe autocorrelation & data leakage.** Laps `14` and `15` of the same stint share the same driver, car, fuel, track temperature, and rubber state. Randomly splitting them into train vs. test produces fake low MAE that collapses on unseen races.

### Q57. Walk through all 6 evaluation layers you designed. `[PLANNED]`
**A:**
1. **Leakage-free splits:** Leave-One-Race-Out (LORO), GroupKFold-by-Stint (`driver+race+stint`), and Chronological Season-Forward (`2020–2024 → 2025 → 2026`).
2. **Deterministic accuracy:** `MAE`, `RMSE`, **`RMSE - MAE` gap** (flags missed cliff outliers), and `R²` vs. compound-mean & linear-slope baselines.
3. **Probabilistic / tail risk:** Pinball Loss (`P10/P50/P90`), CRPS, and 80% interval coverage.
4. **Cliff detection:** Absolute cliff-lap error (`|pred - actual|`), 1–3 lap warning recall, and false alarm rate.
5. **Counterfactual strategy backtest (gold standard):** Replay unseen races causally, compare recommended pit lap (`±2 lap` hit rate vs. real stops), compound match %, Monte Carlo outcome delta, and **regret (seconds) vs. an ex-post Exact DP Oracle**.
6. **Agent evals (`Vertex AI EvalTask`):** Numeric grounding (`>=98%`), FIA 2-compound rule compliance (`100%`), weakest-corner Recall@3, and radio conciseness.

### Q58. How do you guarantee zero future data leakage during replay validation? `[PLANNED]`
**A:** Strict module boundary: `RaceState` only ingests frames with `lap <= current_lap`. The ground-truth loader runs separately inside `validator.py` *after* the agent emits its decision. The `compare_with_actual_outcome` tool carries an `audit_mode_allowed` guard that hard-blocks it during causal replay runs.

---

## 13. System Design Scaling, Failure Modes & Trade-Offs

### Q59. What happens if 1,000 concurrent users try to watch replays simultaneously? `[BUILT]` / `[PLANNED]`
**A:** Right now `--max-instances=1` holds one global `StreamManager` (great for free-tier personal/demo use). At 1,000+ users with independent races:
- Key playback sessions by `room_id` (or share popular replays via fan-out rooms).
- Move state & pub-sub out of process into Redis/Memorystore or a dedicated WebSocket gateway tier so Cloud Run can autoscale horizontally.
- Add CDN/edge caching for `/api/sessions/cached` and `/api/sessions/drivers`.
- Rate-limit `/api/pitwall/chat` per session to protect Gemini token spend.

### Q60. What happens if Vertex AI Gemini times out or hits quota mid-race? `[PLANNED]`
**A:** Graceful degradation: the ML tyre engine, corner coach, DP strategy optimizer, and ops monitor are all **deterministic Python engines** that never depend on Gemini. If the LLM call fails or times out, emit a concise template-formatted `RadioTransmission` directly from the tool output with `fallback: true` so the pit wall never goes silent!

### Q61. Why keep the `docs/PIT_WALL_IMPLEMENTATION_PLAN.md` and `docs/INTERVIEW_QA_BACKEND.md` inside the repo? `[BUILT]`
**A:** Architectural Decision Records (ADRs) and living documentation prevent design drift, document *why* trade-offs were made (like Firestore over Cloud SQL, or `deg_penalty_s` over raw lap time), and speed up onboarding and technical reviews.

---

## Update Log
- **2026-12-19 (Phases 3 & 4 Complete):** Built `trainer/index_knowledge.py`, `backend/pit_wall/{rag,replay_loader,state,tyre_model,telemetry_coach,strategy,ops_monitor}.py`, and generated [EVAL_REPORT_PHASE3_4.md](file:///c:/Users/agarw/OneDrive/Documents/GitHub/Scittse-Backend/docs/EVAL_REPORT_PHASE3_4.md). Verified **`6.08 ms` pure-Python ML inference**, **`0` monotonicity violations**, **`5/5` RAG Recall@1**, and **exact lap + exact compound matches** on BOTH `2024 British GP` crossovers (HAM `L27 MED->INTER` & `L38 INTER->SOFT`)!
- **2026-12-19 (Phase 2 Complete):** Cloud Run job `scittse-train-tyre-deg-69nrf` trained model `v_20261219_104914` on **35,563 clean dry laps / 60 races / 2,197 stints (`2023–2026`)** — **`22 / 22` circuits positive `R²`** (fixed legacy `1/23` bug!), **LORO live XGBoost `MAE = 0.3196s`, `R² = 0.6668`**, **Season-Forward (`2023–2024 → 2025–2026`) `MAE = 0.3483s`, `R² = 0.6302`**, **80% Quantile coverage `74.4%`**, **Cliff Classifier `ROC-AUC = 0.7015` (`66.7%` recall)**, total GCS artifact size **`1.54 MiB`**.
- **2026-12-19 (Phase 1):** Added Q62–Q67 covering `trainer/ingest_season.py`, `trainer/ingest_openf1_season.py`, manifest sharding, BigQuery partitioning + idempotency, `nvidia-nccl-cu12` image-size finding, and 2023–2026 Cloud Run Job ingestion.
- **2026-12-19:** Initial master edition covering all `[BUILT]` Phase 0 code (`base.py`, `fastf1_replay.py`, `compact_replay.py`, `openf1_live.py`, `stream_manager.py`, `main.py`, `export_replay.py`, `cache_cleanup.py`, GCP setup, CI/CD) + `[POSTMORTEM]` legacy ML audit + `[PLANNED]` Phases 1–6.

---

## 14. Phase 1 Additions: Cloud Ingestion & Data Engineering (`[BUILT]`)

### Q62. How do 7 parallel season ingestion jobs (`2020–2026`) avoid overwriting `replays/manifest.json`? `[BUILT]`
**A:** **Manifest sharding + atomic merge.** Each Cloud Run Job execution writes only to its own isolated shard `replays/manifests/season_{year}.json`. After all season jobs finish, `trainer/rebuild_manifest.py` reads the base manifest + every shard, verifies each referenced `.jsonl.gz` exists in GCS, sorts them, and publishes the unified `replays/manifest.json`. Zero write-write race conditions!

### Q63. How do you make BigQuery season reloads idempotent without duplicating rows? `[BUILT]`
**A:** Before loading `laps_{year}.parquet`, `ingest_season.py` checks if the target table exists; if so, it executes `DELETE FROM \`table\` WHERE year = {year}` and then runs a `WRITE_APPEND` Parquet load. Tables are created on first run with **integer-range partitioning on `year` (`2020..2031`, interval `1`)** and **clustering on `track_name, compound`** so analytical queries scan only the relevant season/circuit bytes (staying way under BigQuery's `1 TiB/mo` free quota).

### Q64. How does `ingest_season.py` catch `2024 British GP`-style rain crossovers when `track_status` says `GREEN`? `[BUILT]`
**A:** `_detect_lap_regime()` computes a dry pace reference (`dry_ref_s` = 10th percentile of clean slick laps in that race) and labels every lap:
- `WET` if compound is `INTERMEDIATE` or `WET`.
- `CROSSOVER` if `rainfall == True` OR `lap_time_s > dry_ref_s * 1.09`.
- `DRY` otherwise.
This reliably separates rain transitions even when FIA never threw a Safety Car or Yellow flag!

### Q65. How do you estimate dirty-air traffic laps from FastF1 lap timing? `[BUILT]`
**A:** `_compute_dirty_air_gaps()` sorts each lap's crossing timestamps (`Time`) across all drivers and calculates `gap_to_car_ahead_s = t[i] - t[i-1]`. Any lap with `gap < 1.5s` is flagged `in_dirty_air = True` so Phase 2 training can filter or weight down turbulent-air pace loss instead of mislabeling it as tyre wear.

### Q66. Why did the `scittse-trainer` Docker image hit ~750 MB in Artifact Registry? `[POSTMORTEM]`
**A:** The default `xgboost` PyPI wheel bundles NVIDIA CUDA libraries (`nvidia-nccl-cu12`) even when running on CPU-only Cloud Run Jobs! That pushed total AR size (`scittse-backend` `205.85 MB` + `scittse-trainer` `~750 MB`) to **`955.69 MB`** (~444 MB above the `512 MB` free tier, ~₹3.50/month). Mitigation: use CPU-only XGBoost (`xgboost-cpu` / `--no-deps` or multi-stage strip) or delete `scittse-trainer` once Phase 1/2 finish.

### Q67. Why did FastF1 fail in Cloud Run (`HTTP 401`), and why switch cloud ML ingestion to OpenF1 historical REST API (`2023–2026`)? `[BUILT]` `[POSTMORTEM]`
**A:** When our Cloud Run Job ran FastF1 `3.10.0` unauthenticated, Formula 1 returned `HTTP 401` (`No F1 account credentials available. Set F1_USERNAME and F1_PASSWORD`). Rather than forcing paid F1TV credentials or mixing old 13-inch `2020–2021` tyres, we pivoted cleanly to:
- **Replay-only mode** (`source: Literal["compact", "fastf1"]` — live streaming disabled until needed later).
- **Discarded `2020–2021`**, targeting modern **`2023–2026` (`96` races, 18-inch + 2026 eras)** via **OpenF1's free historical REST API** (`api.openf1.org/v1`: `/sessions`, `/drivers`, `/laps`, `/stints`, `/pit`, `/weather`, `/race_control`) — zero credentials, zero API keys, and native `stints` + `pit.lane_duration` + `i1/i2/st` speed traps!

### Q68. What were the exact before-vs-after numbers comparing the legacy model vs. Phase 2 (`v_20261219_104914`)? `[BUILT]`
**A:** Trained 100% in Cloud Run (`scittse-train-tyre-deg-69nrf`) on **35,563 clean dry laps across 60 races & 2,197 stints (`2023–2026`)**:
- **Per-circuit `R² > 0`:** jumped from **`1 / 23` circuits** (legacy model memorized track length!) to **`22 / 22` circuits** (e.g., Japanese `0.7239`, Spanish `0.6767`, Singapore `0.6693`, Monaco `0.6672`, US `0.6646`, Italian `0.6138`, Qatar `0.6083`, Saudi `0.6020`).
- **Leave-One-Race-Out CV (unseen circuits):** Live XGBoost **`MAE = 0.3196s`**, `RMSE = 0.5137s`, **`R² = 0.6668`** (cut error by **>50%** vs. compound-mean baseline `0.6453s`). Structural monotonic XGBoost `MAE = 0.5822s`, `R² = +0.1269` (fixed the old 5-race `-0.27`).
- **GroupKFold-by-Stint CV:** Live XGBoost **`MAE = 0.3087s`, `R² = 0.6822`**.
- **Season-Forward (`2023–2024 → 2025–2026`):** Live XGBoost **`MAE = 0.3483s`, `R² = 0.6302`** (~8× lower MAE than legacy `2.815s`!).
- **Quantile `P10/P50/P90`:** `Pinball P10 = 0.1316`, `P50 = 0.2884`, `P90 = 0.1584`, **`80%` interval coverage = `74.4%`**.
- **Cliff-Onset Classifier (`>= +0.45s` jump in next 1–2 laps):** **`ROC-AUC = 0.7015`**, **`Recall = 66.7%`**, `Precision = 20.5%` (positive rate `12.1%`).
- **Two real cloud errors debugged:** (1) `db-dtypes` missing for BigQuery `.to_dataframe()` → switched to `.result().to_arrow().to_pandas()` + added `db-dtypes`; (2) `bigquery.readsessions.create` permission denied → granted **`roles/bigquery.readSessionUser`**.
- **Artifact footprint:** All 6 exported native XGBoost JSON models + metadata fit in just **`1.54 MiB`** on GCS and logged automatically to Firestore `model_runs/v_20261219_104914`!

### Q69. What strategy bugs did your Phase 4 real-replay eval catch and fix immediately? `[BUILT]` `[POSTMORTEM]`
**A:** Running `scripts/run_phase3_4_eval.py` across real races caught 4 concrete flaws before wiring up the LLM:
1. **VSC lap mistaken for rain (`2026 Australian GP`):** `detect_crossover_conditions` previously included neutralized laps → fixed by filtering strictly to `track_status == "1"` green laps.
2. **Stale drying window (`2024 British GP L38`):** A 2-lap window diluted the sudden drying signal with older wet laps → fixed by using the latest lap + `inter_drying_trend_s`. Result: **exact `L38 INTER->SOFT` match (`8.47 ms`)** AND **exact `L27 MED->INTER` match (`9.54 ms`)** even while `track_status` stayed `GREEN`!
3. **Tree saturation on long `SOFT` stints (`2023 Dutch GP`):** XGBoost leaves plateau beyond max observed `SOFT` age, causing the optimizer to suggest staying out to the checkered flag → fixed with compound-specific linear tail cliff extrapolation (`SOFT > 20L`, `MED > 28L`, `HARD > 38L`).
4. **XGBoost 3.2 JSON `base_score` quirk:** Bracketed string format (`"[4.1398287E-1]"`) + `binary:logistic` logit transform handled cleanly in `_XGBJsonModel` (`6.08 ms` p50, parity `1e-08` to `0.004` vs native `xgboost`).

### Q70. Why did `FirestoreSaver` silently fall back to `MemorySaver` on the first Cloud Run deploy, and how did you fix it? `[BUILT]` `[POSTMORTEM]`
**A:** On revision `00003-xg2`, `/api/pitwall/status` reported `"checkpointer": "memory"`. Cloud Run logs showed:
`TypeError: FirestoreSaver.__init__() got an unexpected keyword argument 'collection'`.
Our code tried `collection_name="langgraph_checkpoints"`, threw `TypeError`, then retried with `collection=`. Checking `langgraph-checkpoint-firestore 0.2.2` showed the actual parameter name is **`checkpoints_collection`**. We updated `get_checkpointer()` in `backend/pit_wall/graph.py` to inspect `inspect.signature(FirestoreSaver.__init__)` dynamically and pass `checkpoints_collection="langgraph_checkpoints"`. On revision `00004-9bj`, `/api/pitwall/status` confirmed **`"checkpointer": "firestore"`** with zero warnings.

### Q71. How did you handle Vertex AI region/model mismatches (`gemini-2.5-flash` 404 vs. `gemini-3.5-flash` global vs. billing-account 403)? `[BUILT]` `[POSTMORTEM]`
**A:** Probing `scittse-backend` across regional and global Vertex AI endpoints uncovered three separate realities:
1. Older Gemini IDs (`gemini-2.0-flash`, `gemini-2.5-flash`, `gemini-2.5-pro`, `gemini-1.5-flash`) returned **`404`** in both `us-central1` and `global`.
2. **`text-embedding-005`** (`us-central1`) returned **`200 OK` (`dim=768`)** reliably — powering live Firestore RAG embeddings without any billing gate.
3. **`gemini-3.5-flash`** only existed on **`location="global"`** (`aiplatform.googleapis.com`, NOT `global-aiplatform.googleapis.com`), AND used thinking tokens (`thoughtsTokenCount`), so we split `llm_location="global"` from `gcp_region="us-central1"`, bumped `max_tokens=2048`, added `_extract_message_text()` for multi-part content blocks, and lowered `max_retries=1` so fallback takes ~1–2s instead of 38s.
4. However, `global/gemini-3.5-flash` returned intermittent **`403 Access requires an eligible paid billing account in a supported region, subject to our terms and policies`** (classic personal/trial or regional billing-profile gating on Vertex AI Gemini). Because our graph wraps LLM invocation in a deterministic tool-grounded fallback (`_deterministic_engineer`), the Pit Wall API **never crashes** and keeps returning exact XGBoost + strategy + crossover outputs while clearly flagging `"fallback": true`.

### Q72. Why did `FirestoreVectorStore.similarity_search_with_score()` fail with `NotImplementedError` even after indexing 15 chunks and creating the vector index? `[BUILT]` `[POSTMORTEM]`
**A:** We indexed all **15 knowledge chunks** from `knowledge/*.md` into Firestore `pitwall_knowledge` via Cloud Run Job `scittse-index-knowledge-9jrkk` (reusing the lightweight `scittse-backend` image instead of rebuilding the 750 MB trainer image) and created the 768-dim flat composite vector index (`CICAgOjXh4EK`, state `READY`). Yet `GET /api/pitwall/rag` returned `"backend": "local_markdown_fallback"`! Adding `[PITWALL_WARN]` logging exposed: `NotImplementedError` inside `langchain_google_firestore 0.5.0`'s `similarity_search_with_score()`. Fixing `backend/pit_wall/rag.py` to fall back cleanly to `store.similarity_search(query, k=k)` on `NotImplementedError` unblocked live kNN retrieval from Firestore Vector Store.

### Q73. How do you prevent silent failures in cloud AI integrations without breaking demo uptime? `[BUILT]`
**A:** Every external dependency (`FirestoreSaver`, `FirestoreVectorStore`, `ChatVertexAI`) has **two layers**: (1) explicit `[PITWALL_WARN]` structured logging on exception (never bare `except: pass`) plus diagnostic status fields (`checkpointer`, `llm_model`, `llm_location`, `fallback`, `backend`), and (2) a deterministic local fallback (`MemorySaver`, BM25 markdown search, tool-grounded deterministic race engineer) so race engineers and live frontend streams never go silent during regional outages or billing gates.

### Q74. What hidden bug did the backend audit uncover in `backend/pit_wall/tools.py`? `[BUILT]` `[POSTMORTEM]`
**A:** Inside `build_pitwall_tools()`, `@tool def optimize_pit_strategy()` **shadowed** the module-level import `from backend.pit_wall.strategy import optimize_pit_strategy`. Both `get_race_context` and the tool body called the LangChain `StructuredTool` object instead of the Python strategy function — emitting `LangChainDeprecationWarning: BaseTool.__call__` in Cloud Run logs and breaking live LLM tool execution. Aliasing the import (`as run_pit_strategy`) plus adding an AST regression check in `tests/test_pit_wall.py` permanently prevents recurrence.

### Q75. Why did `FirestoreVectorStore.similarity_search()` return blank `source`/`section` metadata and `score: 1.0`, and how did you fix it? `[BUILT]` `[POSTMORTEM]`
**A:** Inspecting a raw Firestore document in `pitwall_knowledge` via REST confirmed that `metadata.source` and `metadata.section` were stored accurately, so the bug was solely on `langchain_google_firestore 0.5.0`'s read path (which also threw `NotImplementedError` on `similarity_search_with_score()`). Switching `backend/pit_wall/rag.py` to call `google-cloud-firestore`'s native `collection.find_nearest(vector_field="embedding", query_vector=Vector(...), distance_measure=DistanceMeasure.COSINE, distance_result_field="vector_distance")` restored:
- Real `source`, `section`, and `doc_title` citations (`fia_sporting_regs.md`, `"Mandatory Tyre Compound Rule (Dry Races)"`).
- Real cosine similarity scores (`1 - vector_distance`, e.g., **`0.7609`** and **`0.6177`**).
- Shared singleton `get_firestore_client()` (`backend/pit_wall/gcp_clients.py`) across RAG, service, and validator.

### Q76. Why did the 5-race replay backtest drop ML deg MAE from `0.79s` → `0.14s` on Australia 2026 (`5.7×` improvement)? `[BUILT]`
**A:** Raw stint lap arrays contained SC/VSC slow laps and Lap-1/out-lap spikes. When the baseline took the median of the first 3 raw laps, a single slow lap inflated `stint_base`, making every subsequent green lap look like **`-1.9s`** of "negative degradation" and dragging `online_shift` to `-0.8s`. Filtering outliers (`|t - median| <= 5.0s`), anchoring `stint_base` on the fast opening green slice, tightening `online_shift` clamp to `[-0.35, +1.2]`, and gating `COVER_UNDERCUT` behind `must_switch_compound` / approaching pit window cut `2026 Australian GP #16 LEC` MAE from **`0.7912s` → `0.1392s`** (`RMSE 1.00s → 0.19s`) and `2023 Dutch GP #1 VER` from **`0.8549s` → `0.4333s`**, yielding **`0.3776s`** mean MAE across all 5 replays (`evals/run_evals.py`).

### Q77. What production hardening improvements landed before moving to the frontend? `[BUILT]`
**A:** (1) Clean `HTTP 404` JSON responses listing `available_replays` for missing `replay_file` (instead of raw `500`), (2) `threading.BoundedSemaphore` concurrency guards (`4` chat / `2` heavy backtest & debrief, returning `HTTP 429` if saturated) protecting the 1-vCPU Cloud Run instance, (3) `POST /api/pitwall/debrief` persisting structured post-race summaries to Firestore **and** indexing them back into `pitwall_knowledge` RAG (`indexed_to_rag: true`), (4) `Dockerfile` upgraded to **`python:3.12-slim`** eliminating Python 3.11 EOL warnings, (5) `tests/test_pit_wall.py` (8 passing unit/regression tests), and (6) 7 obsolete Artifact Registry digests pruned (keeping only `scittse-backend:latest` and `scittse-trainer:latest`).

### Q78. What changed when you backfilled OpenF1 (`60 → 91` races) and retrained `v_20261219_145842`? `[BUILT]`
**A:** Re-running `scittse-ingest-season` sequentially (fixing a duplicate `-m` argument because `Dockerfile.trainer` already sets `ENTRYPOINT ["python", "-m"]`) expanded BigQuery `scittse.race_laps` from `66,448` rows / `60` races to **`104,280` rows / `91` races** (`2023`: 22, `2024`: 24, `2025`: 23, `2026`: 22). Cloud Run Job `scittse-train-tyre-deg-j2m7f` promoted **`v_20261219_145842`** (`55,188` clean dry laps, `90` races, `3,413` stints):
- **Per-circuit `R² > 0`:** **`26 / 26` circuits** (100% — legacy was `1 / 23`).
- **Stint GroupKFold CV:** Live XGBoost **`MAE = 0.326s`, `R² = 0.6778`**.
- **Leave-One-Race-Out CV:** Live XGBoost `MAE = 0.3561s`, `R² = 0.6087` (evaluated across 26 tracks including newly added street/high-variance races like Monaco, Las Vegas, US GP, Madrid GP).
- **Quantile `80%` coverage:** improved **`74.4%` → `75.92%`**; **cliff precision:** **`20.5%` → `21.27%`** (`ROC-AUC = 0.6988`).
- **5-replay causal eval:** `2026 Australian GP #16` **`0.1336s`**, `2026 British GP #31` **`0.2260s`**, `2024 British GP #44` **`0.5697s`** (overall mean **`0.3971s`** across all 5 replays).
