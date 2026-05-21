# Debit Order Assistant - Agent Context

## Project Purpose
Build a production-grade GenAI portfolio project: a LangGraph pipeline that processes bank statement PDFs, extracts recurring debit orders, enriches merchant identity, and generates debit order change request emails.

This project directly models a South African fintech bank use case and should demonstrate stateful graph orchestration, structured LLM outputs, tracing, and clean agentic coding practice.

## Collaboration Model
- The project will alternate between OpenAI Codex and Claude Code.
- Keep `AGENTS.md` and `CLAUDE.md` updated together with the same core guidance.
- Prefer small, inspectable implementation steps. Build and test one node at a time before assembling the full graph.
- When a stage is complete, recommend the next practical step toward the finished assistant.

## Stack
- Python 3.12
- LangGraph for orchestration, not LangChain chain abstractions.
- Anthropic Python SDK directly for LLM calls.
- PyMuPDF (`fitz`) for PDF parsing.
- Pydantic v2 for structured outputs and validation.
- LangSmith tracing via `@traceable`.

## Architecture
Pipeline nodes:
1. `parse_document` - extract raw text from a PDF with PyMuPDF.
2. `extract_debit_orders` - use the LLM to extract structured recurring debit orders.
3. `enrich_merchants` - identify likely company name, category, and contact email.
4. `generate_emails` - draft a professional change request email per merchant.
5. `compile_output` - assemble final structured JSON.

There is a conditional edge after extraction that exits cleanly when no debit orders are found or when errors exist.

## Rules
- Every LLM response must be validated through a Pydantic model.
- Node functions must be pure: take `GraphState`, return `GraphState`.
- Errors go into `state["errors"]`; node functions should not raise uncaught exceptions.
- All LLM calls go through the client/helper in `src/llm.py`.
- Do not instantiate `Anthropic()` directly inside node functions.
- Do not use LangChain chain abstractions.
- Intermediate state payloads should be Pydantic-validated, then stored as dictionaries with `model_dump()`.

## Commenting Style
- Add a short module docstring at the top of each source file explaining its role in the pipeline.
- Add brief docstrings to public models, helpers, and node functions when their purpose is architectural.
- Use inline comments sparingly for non-obvious decisions, graph concepts, or LLM/Pydantic boundary reasoning.
- Do not comment obvious assignments or repeat what a function name already says.
- Keep comments practical for both Codex and Claude Code handoffs.
- Use comments sparingly and consistently: add short comments for section boundaries, non-obvious design intent, external-library quirks, and error-handling decisions. Do not comment obvious assignments or duplicate what names already say.

## File Responsibilities
- `src/models.py`: Pydantic data models and `GraphState`.
- `src/llm.py`: Anthropic client setup and reusable LLM helpers only.
- `src/nodes.py`: one pure function per LangGraph node.
- `src/graph.py`: graph construction and compilation only.
- `main.py`: load environment, invoke graph, print or save results.
- `scripts/generate_statement.py`: fake bank statement generation for testing.

## Environment
- Keep real secrets in `.env`; never commit them.
- `ANTHROPIC_API_KEY` is required for LLM nodes.
- `ANTHROPIC_MODEL` is optional and defaults in `src/llm.py`.
