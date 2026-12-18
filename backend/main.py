import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import msgpack
import redis.asyncio as aioredis
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is importable whether started as `uvicorn main:app` from backend/
# or `uvicorn backend.main:app` from project root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.routes.sessions import router as sessions_router
from backend.routes.stream import router as stream_router
from backend.stream_manager import stream_manager


async def _redis_bridge_loop(stop_event: asyncio.Event) -> None:
    """Optional bridge: forwards external `ingestion.py` Redis frames into StreamManager hub."""
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))

    while not stop_event.is_set():
        client = None
        pubsub = None
        try:
            client = aioredis.Redis(host=redis_host, port=redis_port, db=0)
            await client.ping()
            pubsub = client.pubsub()
            await pubsub.subscribe("race:telemetry")
            print("[OK] Redis bridge subscribed to race:telemetry")

            while not stop_event.is_set():
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.2)
                if msg and msg.get("data"):
                    unpacked = msgpack.unpackb(msg["data"], raw=False)
                    if isinstance(unpacked, dict):
                        if unpacked.get("type") == "session_init":
                            stream_manager.session_init = unpacked
                        stream_manager.broadcast_from_thread(unpacked)
                else:
                    await asyncio.sleep(0.01)
        except asyncio.CancelledError:
            break
        except Exception:
            # Redis is optional when running managed streams; retry quietly every 5s.
            await asyncio.sleep(5.0)
        finally:
            if pubsub is not None:
                try:
                    await pubsub.unsubscribe("race:telemetry")
                    await pubsub.aclose()
                except Exception:
                    pass
            if client is not None:
                try:
                    await client.aclose()
                except Exception:
                    pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    stream_manager.set_loop(asyncio.get_running_loop())
    stop_event = asyncio.Event()
    bridge_task = asyncio.create_task(_redis_bridge_loop(stop_event))
    try:
        yield
    finally:
        stop_event.set()
        bridge_task.cancel()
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


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        **stream_manager.get_status(),
    }


@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("[WS] WebSocket client connected for telemetry stream.")
    q = stream_manager.subscribe()

    try:
        # Send active session geometry & current stream state immediately on connect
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
        print("[WS] WebSocket client disconnected from telemetry stream.")
    finally:
        stream_manager.unsubscribe(q)
