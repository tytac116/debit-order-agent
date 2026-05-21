"""LangGraph node functions for the debit order assistant.

A node is one step in the graph: it accepts `GraphState`, performs one focused
piece of work, and returns updated `GraphState`. Edges are defined separately
in `graph.py`; they decide which node runs next.
"""

from pathlib import Path
from typing import cast

import fitz  # type: ignore[import-untyped]
from langsmith import traceable

from src.llm import structured_completion
from src.models import ExtractionResult, GraphState


def _state_with_error(state: GraphState, message: str) -> GraphState:
    """Return copied state with an appended node error."""

    next_state = cast(GraphState, {**state})
    next_state["errors"] = [*state.get("errors", []), message]
    return next_state


@traceable(name="parse_document")
def parse_document(state: GraphState) -> GraphState:
    """Extract raw text from the input PDF and store it in `raw_text`."""

    # Copy top-level state so the node stays pure and easy to test in isolation.
    next_state = cast(GraphState, {**state})
    next_state["errors"] = list(state.get("errors", []))

    pdf_path = state.get("pdf_path", "")
    if not pdf_path:
        return _state_with_error(next_state, "parse_document: missing pdf_path")

    path = Path(pdf_path)
    if not path.exists():
        return _state_with_error(next_state, f"parse_document: PDF not found: {pdf_path}")

    try:
        # PyMuPDF gives a deterministic text baseline before any LLM processing.
        with fitz.open(path) as document:
            page_text = [page.get_text("text").strip() for page in document]
    except Exception as exc:
        return _state_with_error(next_state, f"parse_document: failed to parse PDF: {exc}")

    raw_text = "\n\n".join(text for text in page_text if text)
    if not raw_text:
        return _state_with_error(next_state, f"parse_document: no text extracted from PDF: {pdf_path}")

    next_state["raw_text"] = raw_text
    return next_state


EXTRACT_DEBIT_ORDERS_SYSTEM_PROMPT = """You extract recurring debit orders from South African bank statements.

Return only debit orders that show a recurring pattern or are very likely debit orders.
Use positive numbers for debit amounts. Include transaction evidence lines that support
the frequency decision. Ignore salary credits and ordinary once-off card purchases unless
they are clearly debit-order style payments.
"""


@traceable(name="extract_debit_orders")
def extract_debit_orders(state: GraphState) -> GraphState:
    """Extract recurring debit orders from parsed statement text."""

    next_state = cast(GraphState, {**state})
    next_state["errors"] = list(state.get("errors", []))

    raw_text = state.get("raw_text", "")
    if not raw_text:
        return _state_with_error(next_state, "extract_debit_orders: missing raw_text")

    user_prompt = f"""Extract recurring debit orders from this bank statement text.

Bank statement text:
{raw_text}
"""

    try:
        result = structured_completion(
            response_model=ExtractionResult,
            tool_name="extract_debit_orders",
            system_prompt=EXTRACT_DEBIT_ORDERS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
    except Exception as exc:
        return _state_with_error(next_state, f"extract_debit_orders: LLM extraction failed: {exc}")

    next_state["extracted_orders"] = [
        debit_order.model_dump() for debit_order in result.debit_orders
    ]
    return next_state
