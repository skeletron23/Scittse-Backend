import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is importable whether started as `uvicorn main:app` from backend/
# or `uvicorn backend.main:app` from project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.pit_wall.service import pit_wall_service
from backend.routes.pit_wall import pitwall_websocket_endpoint, router as pit_wall_router
from backend.routes.sessions import router as sessions_router
from backend.routes.stream import router as stream_router
from backend.stream_manager import stream_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    stream_manager.set_loop(loop)
    pit_wall_service.set_loop(loop)
    try:
        yield
    finally:
        stream_manager.stop()


app = FastAPI(title="S.C.I.T.T.S.E. Telemetry Gateway", lifespan=lifespan)

raw_cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "").strip()
if raw_cors_origins:
    allowed_origins = [origin.strip() for origin in raw_cors_origins.split(",") if origin.strip()]
else:
    allowed_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://scittse.netlify.app",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(sessions_router)
app.include_router(stream_router)
app.include_router(pit_wall_router)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        **stream_manager.get_status(),
    }


@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    q = stream_manager.subscribe()

    try:
        if stream_manager.session_init is not None:
            await websocket.send_json(stream_manager.session_init)
        if stream_manager.track_status is not None:
            await websocket.send_json(stream_manager.track_status)
        await websocket.send_json({
            "type": "stream_state",
            "state": stream_manager.state,
            "speed": stream_manager.speed,
            "current_lap": stream_manager.current_lap,
            "frame_count": stream_manager.frame_count,
            "error": stream_manager.error,
        })

        while True:
            payload = await q.get()
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        stream_manager.unsubscribe(q)


@app.websocket("/ws/pitwall")
async def pitwall_ws(websocket: WebSocket):
    await pitwall_websocket_endpoint(websocket)
