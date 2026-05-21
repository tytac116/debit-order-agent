"""Anthropic client and structured-output helpers.

All LLM access goes through this module so nodes stay focused on graph state
transitions and never instantiate provider clients directly.
"""

import os
from copy import deepcopy
from typing import Any, TypeVar

from anthropic import Anthropic
from dotenv import load_dotenv
from pydantic import BaseModel


TModel = TypeVar("TModel", bound=BaseModel)

DEFAULT_MODEL = "claude-sonnet-4-6"
PLACEHOLDER_API_KEYS = {"replace_with_your_anthropic_api_key", "your_anthropic_api_key_here"}


def get_anthropic_client() -> Anthropic:
    """Create an Anthropic client from environment configuration."""

    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is required for LLM nodes")
    if api_key in PLACEHOLDER_API_KEYS:
        raise ValueError("Replace the dummy ANTHROPIC_API_KEY in .env before running LLM nodes")

    return Anthropic(api_key=api_key)


def get_model_name() -> str:
    """Return the configured Anthropic model name for LLM nodes."""

    load_dotenv()
    return os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)


def _anthropic_tool_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Return Pydantic JSON Schema adjusted for Anthropic tool compatibility."""

    schema = deepcopy(response_model.model_json_schema())

    def strip_unsupported_keywords(value: Any) -> None:
        if isinstance(value, dict):
            # Anthropic tool schemas reject these JSON Schema numeric-bound keywords.
            value.pop("exclusiveMinimum", None)
            value.pop("exclusiveMaximum", None)
            for child in value.values():
                strip_unsupported_keywords(child)
        elif isinstance(value, list):
            for child in value:
                strip_unsupported_keywords(child)

    strip_unsupported_keywords(schema)
    return schema


def structured_completion(
    *,
    response_model: type[TModel],
    tool_name: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1500,
) -> TModel:
    """Call Anthropic with a forced tool schema and validate the tool payload."""

    client = get_anthropic_client()
    response = client.messages.create(
        model=get_model_name(),
        max_tokens=max_tokens,
        temperature=0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
        tools=[
            {
                "name": tool_name,
                "description": (
                    f"Return exactly one valid {response_model.__name__} payload. "
                    "Use this tool for the full structured response instead of free text. "
                    "Every field must follow the provided JSON Schema because the application "
                    "will validate the tool input with Pydantic before storing it in graph state."
                ),
                "input_schema": _anthropic_tool_schema(response_model),
                "strict": True,
            }
        ],
        tool_choice={"type": "tool", "name": tool_name},
    )

    for block in response.content:
        # Anthropic returns forced structured output as a tool_use block.
        if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == tool_name:
            payload = getattr(block, "input", None)
            if isinstance(payload, dict):
                return response_model.model_validate(payload)

    raise ValueError(f"Anthropic response did not include expected tool payload: {tool_name}")
