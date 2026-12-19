# Frontend ↔ Backend Integration Map (Pit Wall AI Race Engineer)

This document maps every planned backend change in **`Scittse-Backend`** to the exact files and components in the frontend repository:

- **Frontend repo:** `Strategy-Command-Integrated-Telemetry-Tactical-Simulation-Environment/frontend/`
- **Backend repo:** `Scittse-Backend/`
- **Master backend plan:** [docs/PIT_WALL_IMPLEMENTATION_PLAN.md](file:///c:/Users/agarw/OneDrive/Documents/GitHub/Scittse-Backend/docs/PIT_WALL_IMPLEMENTATION_PLAN.md)

---

## 1. Legacy ML Cleanup Note (Found in Frontend Repo)

The sibling repo currently contains an older ML experiment under `ml/` (`ml/models/tire_model_metrics.json`). Inspecting its metrics revealed why we are rebuilding from scratch:

- It predicted **raw `FuelCorrectedLapTime`** instead of fuel- and track-evolution-corrected degradation delta (`deg_penalty_s`).
- Feature importance was dominated by **`CircuitEncoded` (`22,670`)** and **`Pressure` (`3,935`)**, while **`TyreLife` (`20.1`)** and **`CompoundOrdinal` (`7.45`)** barely contributed.
- Global `R² = 0.885` looked high only because circuits have different lap lengths (~67s vs ~105s), while **per-circuit `R²` was negative on 22 of 23 circuits** (e.g., Belgian `-50.89`, Japanese `-34.01`, Canadian `-30.02`, Abu Dhabi `-24.58`).

Once Phase 2 of the new cloud-trained model passes all 6 evaluation layers, the old `ml/` folder in the frontend repo can be archived/removed.

---

## 2. Exact File-by-File Mapping

### Existing Frontend Files (Minimal, Surgical Updates)

| Frontend File | Current Role | Planned Change | Backend Contract |
| :--- | :--- | :--- | :--- |
| `frontend/src/config.js` | Exports `API_BASE_URL`, `TELEMETRY_WS_URL`, `HAS_BACKEND` | Add `PITWALL_WS_URL` derived from `API_BASE_URL` (`${wsBase}/ws/pitwall`) with optional `VITE_PITWALL_WS_URL` env override | `WS /ws/pitwall` |
| `frontend/src/hooks/useTelemetry.js` | 20 Hz ref-based telemetry loop, `selectedDriver`, `selectDriver`, `standings`, `lapTimes` | Keep hot 20 Hz path untouched! Expose `sessionInfo` + fire `POST /api/pitwall/driver` (best-effort) whenever `selectedDriver` changes during a live/replay session | `POST /api/pitwall/driver` |
| `frontend/src/App.jsx` | Renders `StatusBar`, `TelemetryPanel`, `TrackMap`, `PlaybackBar`, `TimingTower`, `LapTimingTable`, `RaceLauncherModal` | Wire `usePitWall()` hook, mount `PitWallPanel`, pass `highlightedCorner` + `cornerDeltas` to `TrackMap`, pass `tyreAlerts` to `TimingTower`, pass `activePlan` + `pitwallConnected` to `StatusBar` | All `/api/pitwall/*` |
| `frontend/src/components/StatusBar.jsx` | Brand, event, flag pill, mode dot, lap counter, launcher button | Add compact **Active Plan badge** (`PLAN A` / `PLAN B` / `PLAN C`) and AI Pit Wall status indicator dot | `WS /ws/pitwall` (`pitwall_plan_change`), `GET /api/pitwall/status` |
| `frontend/src/components/TimingTower.jsx` | Pos, driver, gap, compound + `tyre_life` pill, click to select driver | Add optional small indicator next to `.tyre-pill` for `BOX`, `CLIFF`, or `PIT_WINDOW` urgency from the ML strategy engine | `GET /api/pitwall/strategy` / `WS /ws/pitwall` |
| `frontend/src/components/TrackMap.jsx` | Dual-canvas track & 20 Hz car dots with `showCorners`, `showLabels`, `showTrail` | Accept optional `highlightedCorner` (number) and `cornerDeltas` (`{ [turn]: delta_s }`) to highlight time-loss corners when hovering/clicking coaching items | `GET /api/pitwall/coaching` |
| `frontend/src/components/TelemetryPanel.jsx` | Speed arc, gear, G-force, RPM, throttle, brake, live trace canvas | *Optional Phase 5 enhancement:* show reference-driver delta badge or ghost trace overlay on the live trace canvas | `GET /api/pitwall/coaching` (single-corner trace) |
| `frontend/src/components/LapTimingTable.jsx` | Shows completed laps & lap-to-lap delta | *Optional Phase 4 enhancement:* show predicted vs. actual degradation marker per lap (`±s`) | `GET /api/pitwall/tyres` / `POST /api/pitwall/validate` |
| `netlify.toml` | Frontend Netlify build config | Document `VITE_API_BASE_URL` (Cloud Run URL) and optional `VITE_PITWALL_WS_URL` (falls back gracefully to Demo Mode when unset) | Cloud Run URL |

### New Frontend Files to Create (Phase 5+)

| New File | Purpose | Backend Contract |
| :--- | :--- | :--- |
| `frontend/src/hooks/usePitWall.js` | Manages `WS /ws/pitwall` connection (auto-reconnect, demo fallback), radio log, active plan, tyres, strategy, coaching, chat history, and eval results — completely decoupled from 20 Hz canvas rendering | `WS /ws/pitwall`, `/api/pitwall/*` |
| `frontend/src/components/PitWallPanel.jsx` | Container panel (tabs: **Radio**, **Chat**, **Strategy**, **Coaching**, **Evals**) mounted cleanly in `.strategy-panel` or collapsible side drawer | `GET /api/pitwall/briefing` |
| `frontend/src/components/PitWallRadioFeed.jsx` | Scrolling authentic F1 team radio cards color-coded by urgency (`INFO`, `ADVISORY`, `WARNING`, `CRITICAL`) | `GET /api/pitwall/radio`, `WS /ws/pitwall` |
| `frontend/src/components/PitWallChat.jsx` | Interactive Race Engineer chat input + history (persisted per driver via FirestoreSaver) | `POST /api/pitwall/chat` |
| `frontend/src/components/PitWallStrategy.jsx` | Tyre health %, `P10 / P50 / P90` degradation curve (canvas/SVG), cliff-lap alert, pit window bar, compound selector, undercut/overcut, rejoin position | `GET /api/pitwall/tyres`, `GET /api/pitwall/strategy` |
| `frontend/src/components/PitWallCoaching.jsx` | Corner-by-corner time-loss cards with root cause badge + actionable cue; clicking a card sets `highlightedCorner` on `TrackMap` | `GET /api/pitwall/coaching` |
| `frontend/src/components/PitWallEvals.jsx` | Backtest accuracy scorecard vs. real race (ML MAE/RMSE, cliff error, pit-lap delta, DP-oracle regret, Vertex AI grounding score) | `POST /api/pitwall/validate`, `GET /api/pitwall/evals`, `GET /api/pitwall/model/metrics` |

---

## 3. Shared Data Contracts (Frontend ↔ Backend)

### `POST /api/pitwall/driver`
```json
{
  "driver": 44,
  "reference_driver": 4
}
```
Response: active driver profile, reference driver, active plan, and current session metadata.

### `WS /ws/pitwall` Message Types
```json
{
  "type": "pitwall_radio",
  "id": "uuid",
  "session_id": "2024-British Grand Prix-R",
  "driver": 44,
  "lap": 27,
  "trigger_type": "CROSSOVER_DETECTED",
  "urgency": "CRITICAL",
  "category": "STRATEGY",
  "message": "Rain pace dropping 2.1s/lap across field. Box this lap for Inters.",
  "recommended_action": "BOX_INTERMEDIATE",
  "corner_ref": null,
  "pit_call": "BOX_THIS_LAP",
  "active_plan": "PLAN B",
  "confidence": 0.89,
  "evidence_used": ["check_crossover_conditions", "optimize_pit_strategy"],
  "timestamp": 6012.4
}
```
Other envelope types:
- `pitwall_update` — pushed on completed lap (`tyre_health_pct`, `cliff_lap_est`, `pit_window`, `top_loss_corners`).
- `pitwall_plan_change` — pushed when user or agent updates `PLAN A / B / C`.

### Demo Mode Behavior
Just like `useTelemetry.js` already runs standalone Demo Mode on Netlify when `VITE_API_BASE_URL` is unset, `usePitWall.js` should gracefully display a clearly labeled *"Connect backend to enable live AI Race Engineer"* empty state rather than firing doomed WebSocket requests.

---

## 4. Exact Phased Rollout Alignment

| Backend Phase | Corresponding Frontend Work |
| :--- | :--- |
| **Phase 0** *(Current)* | Keep existing frontend working unchanged; keep this contract map synced |
| **Phase 1–2** *(Cloud ingestion + ML training)* | No frontend changes yet (existing 5 replays continue streaming normally) |
| **Phase 3–4** *(RAG + Domain Engines)* | Wire `config.js` (`PITWALL_WS_URL`) and `usePitWall.js` skeleton |
| **Phase 5** *(LangGraph Agent + API)* | Ship `PitWallPanel` (Radio, Chat, Strategy, Coaching), `TrackMap` corner highlights, `StatusBar` plan badge, `TimingTower` cliff/box pill |
| **Phase 6** *(6-Layer Evals)* | Ship `PitWallEvals` scorecard tab + archive legacy `ml/` folder in frontend repo |
