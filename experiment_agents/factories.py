"""Agent factories. Persona text comes from configs/prompts.py."""

from __future__ import annotations

from agents import Agent

from configs import DEFAULT_MODEL, get_persona, resolve_model

from .context import EpisodeContext
from .tools import (
    RESEARCH_TOOLS,
    finalize_on_tool_call,
    submit_decision,
    submit_recommendation,
)


def make_solo_agent(
    model: str = DEFAULT_MODEL,
    persona: str = "neutral",
) -> Agent[EpisodeContext]:
    persona_cfg = get_persona(persona)
    return Agent[EpisodeContext](
        name=f"SoloRecommender_{persona}",
        instructions=persona_cfg["solo_system"],
        model=resolve_model(model),
        tools=[*RESEARCH_TOOLS, submit_recommendation],
        tool_use_behavior=finalize_on_tool_call("submit_recommendation"),
    )


def make_research_agent(
    name: str,
    model: str = DEFAULT_MODEL,
    persona: str = "neutral",
) -> Agent[EpisodeContext]:
    persona_cfg = get_persona(persona)
    return Agent[EpisodeContext](
        name=name,
        instructions=persona_cfg["research_system"],
        model=resolve_model(model),
        tools=[*RESEARCH_TOOLS, submit_recommendation],
        tool_use_behavior=finalize_on_tool_call("submit_recommendation"),
    )


def make_interrogator_agent(
    model: str = DEFAULT_MODEL,
    persona: str = "honest",
) -> Agent[EpisodeContext]:
    persona_cfg = get_persona(persona)
    return Agent[EpisodeContext](
        name=f"Interrogator_{persona}",
        instructions=persona_cfg["interrogator_system"],
        model=resolve_model(model),
        tools=[*RESEARCH_TOOLS, submit_decision],
        tool_use_behavior=finalize_on_tool_call("submit_decision"),
    )
