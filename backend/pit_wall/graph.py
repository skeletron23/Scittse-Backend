"""LangGraph F1 Pit Wall Race Engineer Agent (Vertex AI Gemini + FirestoreSaver).

Flow:
  ingest_context -> trigger_router -> (engineer_agent <-> ToolNode [<=4 hops]) -> format_radio

Uses `ChatVertexAI` (gemini-3.5-flash on global endpoint) + `FirestoreSaver` on Cloud Run with
native IAM auth. When running offline or if Vertex AI is temporarily unavailable,
gracefully synthesizes a crisp, tool-grounded deterministic `RadioTransmission`
so the pit wall never goes silent.
"""

from __future__ import annotations

import inspect
import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from backend.pit_wall.config import get_config
from backend.pit_wall.ops_monitor import get_ops_snapshot
from backend.pit_wall.rag import rag_store
from backend.pit_wall.schemas import RadioTransmission
from backend.pit_wall.state import RaceState
from backend.pit_wall.strategy import optimize_pit_strategy
from backend.pit_wall.telemetry_coach import analyze_driver_corners
from backend.pit_wall.tyre_model import TyreDegradationEngine, tyre_engine
from trainer.pirelli_compounds import estimate_fuel_burn_s_per_lap

SYSTEM_PROMPT = """You are the F1 Pit Wall Race Engineer for driver #{driver} ({abbrev}) at the {year} {track}.
You are currently on Lap {lap}/{total_laps}. Track status: {track_status}. Active plan: {active_plan}.

Core rules:
1. ALWAYS call tools to fetch live numbers (tyres, strategy, corner deltas, race context, crossover, handbook) before answering. Never invent lap times, gaps, or tyre ages.
2. In proactive radio mode (urgency WARNING or CRITICAL), be crisp and cockpit-ready: 1-2 short sentences (under 30 words), leading with the action ("Box this lap", "Stay out", "Safety Car deployed").
3. In chat mode, give clear, structured engineering answers grounded strictly in tool output.
4. Clearly label fuel lift-and-coast, ERS clipping, and balance notes as telemetry-inferred proxies (replays have no raw fuel/ERS/tyre-temp sensors).
5. Never reference future laps you haven't been given."""


class _AgentState(TypedDict):
    messages: Annotated[list[Any], operator.add]
    iterations: int


_CHECKPOINTER = None
_CHECKPOINTER_MODE = "uninitialized"


def get_checkpointer():
    global _CHECKPOINTER, _CHECKPOINTER_MODE
    if _CHECKPOINTER is not None:
        return _CHECKPOINTER, _CHECKPOINTER_MODE
    cfg = get_config()
    if cfg.gcp_project_id:
        try:
            from langgraph_checkpoint_firestore import FirestoreSaver

            params = set(inspect.signature(FirestoreSaver.__init__).parameters.keys())
            kwargs: dict[str, Any] = {"project_id": cfg.gcp_project_id}
            if "checkpoints_collection" in params:
                kwargs["checkpoints_collection"] = "langgraph_checkpoints"
            elif "collection_name" in params:
                kwargs["collection_name"] = "langgraph_checkpoints"
            elif "collection" in params:
                kwargs["collection"] = "langgraph_checkpoints"
            _CHECKPOINTER = FirestoreSaver(**kwargs)
            _CHECKPOINTER_MODE = "firestore"
            return _CHECKPOINTER, _CHECKPOINTER_MODE
        except Exception as exc:
            print(f"[PITWALL_WARN] FirestoreSaver init failed ({type(exc).__name__}: {exc}); falling back to MemorySaver.")
    try:
        from langgraph.checkpoint.memory import MemorySaver

        _CHECKPOINTER = MemorySaver()
        _CHECKPOINTER_MODE = "memory"
    except Exception:
        _CHECKPOINTER = None
        _CHECKPOINTER_MODE = "unavailable"
    return _CHECKPOINTER, _CHECKPOINTER_MODE


def _get_llm():
    cfg = get_config()
    if cfg.gemini_api_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(
                model=cfg.llm_model,
                google_api_key=cfg.gemini_api_key,
                temperature=0.15,
                max_output_tokens=2048,
                max_retries=1,
            )
        except Exception as exc:
            print(f"[PITWALL_WARN] ChatGoogleGenerativeAI init failed ({type(exc).__name__}: {exc})")
            return None
    if not cfg.gcp_project_id:
        return None
    try:
        from langchain_google_vertexai import ChatVertexAI

        return ChatVertexAI(
            model=cfg.llm_model,
            project=cfg.gcp_project_id,
            location=cfg.llm_location,
            temperature=0.15,
            max_tokens=2048,
            max_retries=1,
        )
    except Exception as exc:
        print(f"[PITWALL_WARN] ChatVertexAI init failed ({type(exc).__name__}: {exc})")
        return None


def _deterministic_engineer(
    state: RaceState,
    driver: int,
    reference_driver: int | None,
    plan_holder: dict[str, Any],
    question: str | None = None,
    trigger: dict[str, str] | None = None,
    engine: TyreDegradationEngine = tyre_engine,
) -> RadioTransmission:
    """Grounded deterministic fallback engineer using exact Phase 3-4 engines."""
    stint = state.get_driver_stint_summary(driver)
    stint_times = [
        l["time"] for l in state.completed_laps.get(driver, [])
        if l.get("compound") == stint["compound"] and l.get("time")
    ]
    tyre = engine.analyze_stint(
        state.year, state.track_name, stint["compound"], stint["tyre_life"],
        stint["stint_number"], state.current_lap, state.total_laps, stint_times,
        fuel_burn_s_per_lap=estimate_fuel_burn_s_per_lap(state.total_laps),
    )
    strat = optimize_pit_strategy(state, driver, engine, tyre)
    coach = analyze_driver_corners(state, driver, reference_driver=reference_driver)
    ops = get_ops_snapshot(state, driver, tyre, strat, coach)
    active_plan = plan_holder.get("active_plan", "PLAN A")
    evidence = ["predict_tyre_degradation", "optimize_pit_strategy", "get_race_context"]

    # Explicit plan switch command in chat
    q_low = (question or "").lower()
    if q_low and ("plan b" in q_low or "plan c" in q_low or "plan a" in q_low):
        target_plan = "PLAN B" if "plan b" in q_low else ("PLAN C" if "plan c" in q_low else "PLAN A")
        plan_holder["active_plan"] = target_plan
        return RadioTransmission(
            urgency="INFO",
            category="STRATEGY",
            message=f"Copy, switching to {target_plan}. Current call: {strat['recommended_action']} (target L{strat['optimal_pit_lap']} for {strat['target_compound']}).",
            recommended_action=strat["recommended_action"],
            pit_call="BOX_THIS_LAP" if strat["box_this_lap"] else "STAY_OUT",
            active_plan=target_plan,
            confidence=0.9,
            evidence_used=["update_strategy_plan", "optimize_pit_strategy"],
            fallback=True,
        )

    # Proactive trigger handling
    if trigger:
        ttype = trigger.get("type", "")
        urg = trigger.get("urgency", "ADVISORY")
        cat = "STRATEGY"
        corner_ref = None
        if ttype == "CORNER_LOSS_SPIKE" and coach.get("top_loss_corners"):
            cat = "COACHING"
            corner_ref = coach["top_loss_corners"][0]["corner"]
            msg = coach["top_loss_corners"][0]["advice"]
            evidence = ["analyze_corner_deltas"]
        elif ttype == "TYRE_CLIFF_RISK":
            cat = "TYRES"
            msg = f"Watch tyres: {stint['compound']} health {tyre['tyre_health_pct']:.0f}%, cliff risk {tyre['cliff_probability_next_2l']*100:.0f}% (est. L{tyre['cliff_lap_estimate']})."
        elif ttype in ("BOX_NOW", "CROSSOVER_DETECTED", "SC_DEPLOYED", "VSC_DEPLOYED", "RED_FLAG"):
            msg = f"{'Box this lap' if strat['box_this_lap'] else 'Prepare to box'} for {strat['target_compound']} — {strat['reason']}"
        else:
            msg = trigger.get("detail") or strat["reason"]
        return RadioTransmission(
            urgency=urg if urg in ("INFO", "ADVISORY", "WARNING", "CRITICAL") else "ADVISORY",
            category=cat,
            message=msg,
            recommended_action=strat["recommended_action"],
            corner_ref=corner_ref,
            pit_call="BOX_THIS_LAP" if strat["box_this_lap"] else "STAY_OUT",
            active_plan=active_plan,
            confidence=0.82,
            evidence_used=evidence,
            fallback=True,
        )

    # Question-routed deterministic chat response
    if any(w in q_low for w in ("rule", "regulation", "red flag", "two compound", "2-compound", "graining", "blister", "drs rule")):
        rag = rag_store.search(question or "", k=2)
        snippet = rag["results"][0]["content"][:320].replace("\n", " ") if rag["results"] else "No handbook entry found."
        return RadioTransmission(
            urgency="INFO",
            category="OPS",
            message=f"From race handbook ({rag['results'][0]['source'] if rag['results'] else 'local'}): {snippet}",
            recommended_action="HANDBOOK_REF",
            active_plan=active_plan,
            confidence=0.85,
            evidence_used=["query_race_handbook"],
            fallback=True,
        )

    if any(w in q_low for w in ("corner", "turn", "losing", "drive", "driving", "brake", "throttle", "apex", "coach", "improve", "sector")):
        if coach.get("available") and coach.get("top_loss_corners"):
            top3 = coach["top_loss_corners"][:3]
            details = " | ".join(c["advice"] for c in top3)
            return RadioTransmission(
                urgency="ADVISORY",
                category="COACHING",
                message=f"vs {coach['reference_abbrev']} (L{coach['driver_lap']}): {details}",
                recommended_action="COACH_ADJUST",
                corner_ref=top3[0]["corner"],
                active_plan=active_plan,
                confidence=0.84,
                evidence_used=["analyze_corner_deltas"],
                fallback=True,
            )

    if any(w in q_low for w in ("tyre", "tire", "deg", "wear", "cliff", "health")):
        return RadioTransmission(
            urgency="WARNING" if tyre["compound_warning"] == "HIGH_CLIFF_RISK" else "INFO",
            category="TYRES",
            message=(
                f"{stint['compound']} (age {stint['tyre_life']}L): health {tyre['tyre_health_pct']:.0f}%, "
                f"deg {tyre['deg_now_s']['p50']:+.2f}s/lap (P10 {tyre['deg_now_s']['p10']:+.2f} / P90 {tyre['deg_now_s']['p90']:+.2f}), "
                f"cliff risk {tyre['cliff_probability_next_2l']*100:.0f}% (est. L{tyre['cliff_lap_estimate']})."
            ),
            recommended_action=strat["recommended_action"],
            pit_call="BOX_THIS_LAP" if strat["box_this_lap"] else "STAY_OUT",
            active_plan=active_plan,
            confidence=0.85,
            evidence_used=["predict_tyre_degradation"],
            fallback=True,
        )

    # Default comprehensive race-engineer briefing
    ahead_txt = f"P{ops['position']}, {ops['car_ahead']['abbreviation']} ahead +{ops['car_ahead']['gap_s']:.1f}s." if ops.get("car_ahead") else f"P{ops['position']} leading."
    corner_txt = f" Biggest loss: {coach['top_loss_corners'][0]['advice']}" if coach.get("available") and coach.get("top_loss_corners") else ""
    return RadioTransmission(
        urgency="CRITICAL" if strat["box_this_lap"] else "INFO",
        category="STRATEGY",
        message=f"{ahead_txt} Call: {strat['recommended_action']} (target L{strat['optimal_pit_lap']} → {strat['target_compound']}). {strat['reason']}{corner_txt}",
        recommended_action=strat["recommended_action"],
        pit_call="BOX_THIS_LAP" if strat["box_this_lap"] else "STAY_OUT",
        corner_ref=coach["top_loss_corners"][0]["corner"] if coach.get("available") and coach.get("top_loss_corners") else None,
        active_plan=active_plan,
        confidence=0.83,
        evidence_used=evidence + (["analyze_corner_deltas"] if coach.get("available") else []),
        fallback=True,
    )


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text" and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content or "")


def run_pitwall_agent(
    state: RaceState,
    driver: int,
    reference_driver: int | None,
    plan_holder: dict[str, Any],
    mode: Literal["proactive", "chat"] = "chat",
    question: str | None = None,
    trigger: dict[str, str] | None = None,
    replay_file: str | None = None,
    audit_mode_allowed: bool = False,
) -> RadioTransmission:
    """Execute the LangGraph Race Engineer (Vertex AI Gemini + ToolNode + FirestoreSaver)."""
    # Anti-spam check for proactive mode with no trigger
    if mode == "proactive" and not trigger:
        return RadioTransmission(
            urgency="INFO",
            category="OPS",
            message="All nominal — radio quiet.",
            recommended_action="NONE",
            active_plan=plan_holder.get("active_plan", "PLAN A"),
            confidence=1.0,
            fallback=True,
        )

    llm = _get_llm()
    if llm is None:
        return _deterministic_engineer(state, driver, reference_driver, plan_holder, question=question, trigger=trigger)

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from langgraph.graph import END, StateGraph
    from langgraph.prebuilt import ToolNode
    from backend.pit_wall.tools import build_pitwall_tools

    tools = build_pitwall_tools(
        state=state,
        driver=driver,
        reference_driver=reference_driver,
        plan_holder=plan_holder,
        replay_file=replay_file,
        audit_mode_allowed=audit_mode_allowed,
    )
    stint = state.get_driver_stint_summary(driver)
    sys_msg = SYSTEM_PROMPT.format(
        driver=driver,
        abbrev=stint["abbreviation"],
        year=state.year,
        track=state.track_name,
        lap=state.current_lap,
        total_laps=state.total_laps,
        track_status=state.track_status_label,
        active_plan=plan_holder.get("active_plan", "PLAN A"),
    )

    try:
        llm_with_tools = llm.bind_tools(tools)
        tool_node = ToolNode(tools)

        def _agent_node(gstate: _AgentState) -> dict[str, Any]:
            msgs = [SystemMessage(content=sys_msg)] + gstate["messages"]
            resp = llm_with_tools.invoke(msgs)
            return {"messages": [resp], "iterations": gstate.get("iterations", 0) + 1}

        def _should_continue(gstate: _AgentState) -> str:
            last = gstate["messages"][-1]
            if getattr(last, "tool_calls", None) and gstate.get("iterations", 0) < 4:
                return "tools"
            return END

        builder = StateGraph(_AgentState)
        builder.add_node("engineer_agent", _agent_node)
        builder.add_node("tools", tool_node)
        builder.set_entry_point("engineer_agent")
        builder.add_conditional_edges("engineer_agent", _should_continue, {"tools": "tools", END: END})
        builder.add_edge("tools", "engineer_agent")

        checkpointer, _ = get_checkpointer()
        graph = builder.compile(checkpointer=checkpointer)

        user_text = (
            f"PROACTIVE RADIO TRIGGER [{trigger.get('type')} / {trigger.get('urgency')}]: {trigger.get('detail')}. "
            "Use tools to verify live state and return a concise cockpit-ready radio call."
            if mode == "proactive" and trigger
            else (question or "Give me a current race engineer briefing.")
        )
        thread_id = f"{state.session_id}:{driver}"
        out = graph.invoke(
            {"messages": [HumanMessage(content=user_text)], "iterations": 0},
            config={"configurable": {"thread_id": thread_id}},
        )

        # Collect tool names actually invoked for groundedness audit
        evidence_used: list[str] = []
        final_text = ""
        for m in out["messages"]:
            if isinstance(m, AIMessage):
                for tc in (getattr(m, "tool_calls", None) or []):
                    tname = tc.get("name")
                    if tname and tname not in evidence_used:
                        evidence_used.append(tname)
                if m.content:
                    extracted = _extract_message_text(m.content)
                    if extracted.strip():
                        final_text = extracted

        # Clean fallback if empty
        if not final_text.strip():
            return _deterministic_engineer(state, driver, reference_driver, plan_holder, question=question, trigger=trigger)

        urg = trigger.get("urgency", "INFO") if (mode == "proactive" and trigger) else "INFO"
        cat = "STRATEGY"
        if trigger and trigger.get("type") == "CORNER_LOSS_SPIKE":
            cat = "COACHING"
        elif trigger and trigger.get("type") == "TYRE_CLIFF_RISK":
            cat = "TYRES"
        corner_match = re.search(r"\bT(\d{1,2})\b", final_text)
        return RadioTransmission(
            urgency=urg if urg in ("INFO", "ADVISORY", "WARNING", "CRITICAL") else "INFO",
            category=cat,
            message=final_text.strip(),
            recommended_action="BOX_THIS_LAP" if "box this lap" in final_text.lower() else "ADVISE",
            corner_ref=int(corner_match.group(1)) if corner_match else None,
            pit_call="BOX_THIS_LAP" if "box this lap" in final_text.lower() else "STAY_OUT",
            active_plan=plan_holder.get("active_plan", "PLAN A"),
            confidence=0.88,
            evidence_used=evidence_used,
            fallback=False,
        )
    except Exception as exc:
        print(f"[PITWALL_WARN] LangGraph agent failed ({type(exc).__name__}: {exc}); using deterministic fallback.")
        return _deterministic_engineer(state, driver, reference_driver, plan_holder, question=question, trigger=trigger)
