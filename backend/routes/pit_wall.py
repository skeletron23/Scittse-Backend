"""FastAPI REST + WebSocket routes for the LangGraph Pit Wall AI Race Engineer."""

from __future__ import annotations

import threading

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect

from backend.pit_wall.schemas import ChatRequest, DebriefRequest, SelectDriverRequest, ValidateRequest
from backend.pit_wall.service import pit_wall_service

router = APIRouter(prefix="/api/pitwall", tags=["pitwall"])

_CHAT_SEM = threading.BoundedSemaphore(4)
_HEAVY_SEM = threading.BoundedSemaphore(2)


def _available_replay_files() -> list[str]:
    try:
        from backend.sources.compact_replay import list_compact_sessions

        return [s["file"] for s in list_compact_sessions() if s.get("file")]
    except Exception:
        return []


def _not_found(exc: FileNotFoundError) -> HTTPException:
    return HTTPException(
        status_code=404,
        detail={"error": str(exc), "available_replays": _available_replay_files()},
    )


@router.get("/status")
def pitwall_status():
    return pit_wall_service.get_status()


@router.post("/driver")
def pitwall_select_driver(req: SelectDriverRequest):
    return pit_wall_service.select_driver(req.driver, req.reference_driver)


@router.get("/briefing")
def pitwall_briefing(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    try:
        return pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
    except FileNotFoundError as exc:
        raise _not_found(exc)


@router.get("/coaching")
def pitwall_coaching(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    try:
        b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
        return b.get("coaching", b)
    except FileNotFoundError as exc:
        raise _not_found(exc)


@router.get("/tyres")
def pitwall_tyres(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    try:
        b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
        return b.get("tyres", b)
    except FileNotFoundError as exc:
        raise _not_found(exc)


@router.get("/strategy")
def pitwall_strategy(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    try:
        b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
        return b.get("strategy", b)
    except FileNotFoundError as exc:
        raise _not_found(exc)


@router.get("/radio")
def pitwall_radio(limit: int = Query(30, ge=1, le=100)):
    items = list(pit_wall_service.radio_log)[-limit:]
    return {"radio": items, "count": len(items)}


@router.post("/chat")
def pitwall_chat(req: ChatRequest):
    if not _CHAT_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Pit Wall chat is busy — retry shortly.")
    try:
        return pit_wall_service.chat(
            question=req.question,
            driver=req.driver,
            reference_driver=req.reference_driver,
            replay_file=req.replay_file,
            lap=req.lap,
        )
    except FileNotFoundError as exc:
        raise _not_found(exc)
    finally:
        _CHAT_SEM.release()


@router.post("/validate")
def pitwall_validate(req: ValidateRequest):
    if not _HEAVY_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Backtest worker busy — retry shortly.")
    try:
        return pit_wall_service.validate(
            replay_file=req.replay_file,
            driver=req.driver,
            reference_driver=req.reference_driver,
            start_lap=req.start_lap,
            end_lap=req.end_lap,
            step_laps=req.step_laps,
            persist_firestore=req.persist_firestore,
        )
    except FileNotFoundError as exc:
        raise _not_found(exc)
    finally:
        _HEAVY_SEM.release()


@router.post("/debrief")
def pitwall_debrief(req: DebriefRequest):
    if not _HEAVY_SEM.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Debrief worker busy — retry shortly.")
    try:
        return pit_wall_service.create_debrief(
            replay_file=req.replay_file,
            driver=req.driver,
            reference_driver=req.reference_driver,
            index_to_rag=req.index_to_rag,
            persist_firestore=req.persist_firestore,
        )
    except FileNotFoundError as exc:
        raise _not_found(exc)
    finally:
        _HEAVY_SEM.release()


@router.get("/evals")
def pitwall_evals(limit: int = Query(20, ge=1, le=50)):
    return {"eval_runs": pit_wall_service.list_eval_runs(limit=limit)}


@router.get("/model/metrics")
def pitwall_model_metrics():
    return pit_wall_service.get_model_metrics()


@router.get("/rag")
def pitwall_rag_search(q: str = Query(..., min_length=2), k: int = Query(3, ge=1, le=8)):
    from backend.pit_wall.rag import rag_store

    return rag_store.search(q, k=k)


async def pitwall_websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    q = pit_wall_service.subscribe()
    try:
        # Send current status + recent radio on connect
        await websocket.send_json({"type": "pitwall_status", **pit_wall_service.get_status()})
        for entry in list(pit_wall_service.radio_log)[-10:]:
            await websocket.send_json({"type": "pitwall_radio", **entry})
        while True:
            payload = await q.get()
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        pit_wall_service.unsubscribe(q)
