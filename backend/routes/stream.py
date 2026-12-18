from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.stream_manager import stream_manager


router = APIRouter(prefix="/api/stream", tags=["stream"])


class StartStreamRequest(BaseModel):
    source: Literal["compact", "fastf1", "openf1"] = "compact"
    year: int = Field(2024, ge=2018, le=2030)
    track: str = "British Grand Prix"
    session: str = "R"
    drivers: list[int] | str = "all"
    speed: float = Field(1.0, ge=0.25, le=16.0)
    start_lap: int = Field(1, ge=1)
    replay_file: str | None = None


class SpeedRequest(BaseModel):
    speed: float = Field(1.0, ge=0.25, le=16.0)


class SeekRequest(BaseModel):
    lap: int = Field(1, ge=1)


@router.get("/status")
def get_stream_status():
    return stream_manager.get_status()


@router.post("/start")
def start_stream(req: StartStreamRequest):
    return stream_manager.start(
        source_type=req.source,
        year=req.year,
        track=req.track,
        session_type=req.session,
        drivers=req.drivers,
        speed=req.speed,
        start_lap=req.start_lap,
        replay_file=req.replay_file,
    )


@router.post("/stop")
def stop_stream():
    return stream_manager.stop()


@router.post("/pause")
def pause_stream():
    return stream_manager.pause()


@router.post("/resume")
def resume_stream():
    return stream_manager.resume()


@router.post("/speed")
def set_stream_speed(req: SpeedRequest):
    return stream_manager.set_speed(req.speed)


@router.post("/seek")
def seek_stream_lap(req: SeekRequest):
    return stream_manager.seek_lap(req.lap)
