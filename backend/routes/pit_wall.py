"""FastAPI REST + WebSocket routes for the LangGraph Pit Wall AI Race Engineer."""

from __future__ import annotations

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from backend.pit_wall.schemas import ChatRequest, SelectDriverRequest, ValidateRequest
from backend.pit_wall.service import pit_wall_service

router = APIRouter(prefix="/api/pitwall", tags=["pitwall"])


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
    return pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)


@router.get("/coaching")
def pitwall_coaching(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
    return b.get("coaching", b)


@router.get("/tyres")
def pitwall_tyres(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
    return b.get("tyres", b)


@router.get("/strategy")
def pitwall_strategy(
    driver: int | None = Query(None, ge=1, le=99),
    replay_file: str | None = Query(None),
    lap: int | None = Query(None, ge=1),
):
    b = pit_wall_service.get_briefing(driver=driver, replay_file=replay_file, lap=lap)
    return b.get("strategy", b)


@router.get("/radio")
def pitwall_radio(limit: int = Query(30, ge=1, le=100)):
    items = list(pit_wall_service.radio_log)[-limit:]
    return {"radio": items, "count": len(items)}


@router.post("/chat")
def pitwall_chat(req: ChatRequest):
    return pit_wall_service.chat(
        question=req.question,
        driver=req.driver,
        reference_driver=req.reference_driver,
        replay_file=req.replay_file,
        lap=req.lap,
    )


@router.post("/validate")
def pitwall_validate(req: ValidateRequest):
    return pit_wall_service.validate(
        replay_file=req.replay_file,
        driver=req.driver,
        reference_driver=req.reference_driver,
        start_lap=req.start_lap,
        end_lap=req.end_lap,
        step_laps=req.step_laps,
        persist_firestore=req.persist_firestore,
    )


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
