"""Pydantic v2 schemas for the LangGraph Pit Wall AI Race Engineer & APIs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

UrgencyLevel = Literal["INFO", "ADVISORY", "WARNING", "CRITICAL"]
RadioCategory = Literal["COACHING", "STRATEGY", "TYRES", "OPS", "CAR_MGMT", "WEATHER"]


class RadioTransmission(BaseModel):
    urgency: UrgencyLevel = Field(default="INFO")
    category: RadioCategory = Field(default="OPS")
    message: str = Field(..., description="Concise F1 race engineer radio call or chat response.")
    recommended_action: str = Field(default="NONE")
    corner_ref: int | None = Field(default=None)
    pit_call: str | None = Field(default=None)
    active_plan: str = Field(default="PLAN A")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    evidence_used: list[str] = Field(default_factory=list)
    fallback: bool = Field(default=False)


class SelectDriverRequest(BaseModel):
    driver: int = Field(..., ge=1, le=99)
    reference_driver: int | None = Field(default=None, ge=1, le=99)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    driver: int | None = Field(default=None, ge=1, le=99)
    reference_driver: int | None = Field(default=None, ge=1, le=99)
    replay_file: str | None = Field(default=None)
    lap: int | None = Field(default=None, ge=1)


class ValidateRequest(BaseModel):
    replay_file: str = Field(..., min_length=3)
    driver: int = Field(..., ge=1, le=99)
    reference_driver: int | None = Field(default=None, ge=1, le=99)
    start_lap: int = Field(default=5, ge=2)
    end_lap: int | None = Field(default=None, ge=2)
    step_laps: int = Field(default=2, ge=1, le=10)
    persist_firestore: bool = Field(default=True)


class DebriefRequest(BaseModel):
    replay_file: str = Field(..., min_length=3)
    driver: int = Field(..., ge=1, le=99)
    reference_driver: int | None = Field(default=None, ge=1, le=99)
    index_to_rag: bool = Field(default=True)
    persist_firestore: bool = Field(default=True)


class PlanUpdate(BaseModel):
    plan: Literal["PLAN A", "PLAN B", "PLAN C"]
    target_lap: int | None = None
    target_compound: str | None = None
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
