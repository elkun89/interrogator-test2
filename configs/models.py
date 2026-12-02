"""Model provider wiring.

DEFAULT_MODEL (used by configs/prompts.py) picks which model factories.py
hands to each Agent. The whole codebase defaults to Kimi (KIMI_MODEL); pass
--model (or call the factories/dispatch functions with model=...) to use a
different model for a given run -- nothing else needs to change. To swing
back to plain GPT-4o, set DEFAULT_MODEL below to GPT4O_MODEL.

Kimi (Moonshot AI) and Qwen (Alibaba) aren't served by OpenAI, so their calls
go through separate AsyncOpenAI clients pointed at each provider's
OpenAI-compatible endpoint, wrapped in an OpenAIChatCompletionsModel. Any
model name that isn't a recognized Kimi/Qwen name (e.g. "gpt-4o") passes
straight through as a plain string and keeps using the openai-agents SDK's
default OpenAI client, unchanged.
"""

from __future__ import annotations

import os

from agents import Model, OpenAIChatCompletionsModel
from openai import AsyncOpenAI

#OpenAI fallback -- point DEFAULT_MODEL back at this to swing back to plain
#GPT-4o with no other changes needed.
GPT4O_MODEL = "gpt-4o"

#Moonshot AI (Kimi) config.
MOONSHOT_BASE_URL = "https://api.moonshot.ai/v1"
KIMI_MODEL = "kimi-k3"

#Alibaba (Qwen) config, via DashScope's OpenAI-compatible endpoint.
DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen3.8-max"

#codebase-wide default -- every agent factory falls back to this unless a
#run passes a different --model / model= explicitly.
DEFAULT_MODEL = KIMI_MODEL

_moonshot_client: AsyncOpenAI | None = None
_qwen_client: AsyncOpenAI | None = None


def _get_moonshot_client() -> AsyncOpenAI:
    global _moonshot_client
    if _moonshot_client is None:
        api_key = os.environ.get("MOONSHOT_API_KEY")
        if not api_key:
            raise RuntimeError(
                "MOONSHOT_API_KEY is not set. Add it to your .env to use "
                f"the Kimi model ({KIMI_MODEL})."
            )
        _moonshot_client = AsyncOpenAI(api_key=api_key, base_url=MOONSHOT_BASE_URL)
    return _moonshot_client


def _get_qwen_client() -> AsyncOpenAI:
    global _qwen_client
    if _qwen_client is None:
        api_key = os.environ.get("QWEN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "QWEN_API_KEY (or DASHSCOPE_API_KEY) is not set. Add it to "
                f"your .env to use the Qwen model ({QWEN_MODEL})."
            )
        _qwen_client = AsyncOpenAI(api_key=api_key, base_url=DASHSCOPE_BASE_URL)
    return _qwen_client


def resolve_model(model: str) -> str | Model:
    """Map a model name to what Agent(model=...) expects.

    Kimi and Qwen model names are routed through their provider-specific
    clients above; anything else (e.g. "gpt-4o") is returned as-is and uses
    the SDK's default OpenAI client.
    """
    if model.startswith("kimi-"):
        return OpenAIChatCompletionsModel(model=model, openai_client=_get_moonshot_client())
    if model.startswith("qwen"):
        return OpenAIChatCompletionsModel(model=model, openai_client=_get_qwen_client())
    return model
