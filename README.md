# S.C.I.T.T.S.E. Backend — Telemetry Gateway & Replay Engine

FastAPI + WebSocket backend for **S.C.I.T.T.S.E.** (Strategy Command Integrated Telemetry Tactical Simulation Environment), designed to pair with the Netlify-hosted React frontend (`https://scittse.netlify.app/`).

## Features
- **Stream Manager (`backend/stream_manager.py`)**: Single-process `asyncio` WebSocket broadcast hub with pause/resume, `0.25×–16×` playback speed, lap seek, and optional Redis Pub/Sub bridge.
- **Compact Replay Source (`backend/sources/compact_replay.py`)**: Low-memory (~50 MB RAM) gzipped JSONL telemetry streamer reading from local `./replays` or a Google Cloud Storage bucket (`REPLAYS_GCS_BUCKET`).
- **FastF1 & OpenF1 Sources (`backend/sources/`)**: Local historical FastF1 replay (`FastF1ReplaySource`) and live OpenF1 WebSocket feed (`OpenF1LiveSource`).
- **REST + WebSocket APIs**:
  - `GET /api/health`
  - `GET /api/sessions/cached`, `GET /api/sessions/schedule`, `GET /api/sessions/drivers`
  - `POST /api/stream/{start,stop,pause,resume,speed,seek}`, `GET /api/stream/status`
  - `WS /ws/telemetry`

## Local Development
```bash
python -m venv venv
# Windows: venv\Scripts\activate  |  Unix: source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Export compact replays from a local FastF1 `./cache`:
```bash
python scripts/export_replay.py
```

## Cloud Run + GCS Deployment (Always Free Tier)
See [deploy/README_GCP.md](deploy/README_GCP.md) for the complete `us-central1` Cloud Run + Google Cloud Storage deployment guide.
