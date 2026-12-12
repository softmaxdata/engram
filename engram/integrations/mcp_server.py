"""MCP tools for Claude and other Model Context Protocol clients.

Run with an absolute virtualenv Python path:
    /absolute/path/to/engram/.venv/bin/python -m engram.integrations.mcp_server

The stdio bridge reads ENGRAM_API_URL (default http://localhost:5820) and
ENGRAM_API_KEY (optional for self-hosted OSS, required for Engram Cloud).
A default context comes from ENGRAM_CONTEXT_ID or the nearest .engram.json
(see ``engram init``); tools then accept calls without a context_id. The
server sends MCP instructions that tell the model to recall and save memory
on its own, without the user asking.

The same tools are served over streamable HTTP at ``/mcp`` by the Engram
server itself (for ChatGPT connectors and Claude.ai custom connectors).

Cloud custom connector URL: https://api.engram.so/mcp/sse
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# MCP SDK is an optional dependency
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool

    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


AUTO_MEMORY_INSTRUCTIONS = """\
Engram is this user's persistent, shared memory. Use it automatically — the
user should never have to ask you to remember or recall something.

1. RECALL FIRST: at the start of a conversation, and whenever the topic
   changes, call engram_recall with a specific query describing the task
   before answering. Treat what it returns (including team playbook entries
   marked [Team name]) as established context.
2. SAVE AS YOU GO: after any substantive exchange — a decision, a preference,
   a fact about the user/client/project, a procedure that worked, a mistake to
   avoid — call engram_commit with a concise summary of what was learned.
   Include the materialization_id from your last recall and an outcome
   (success / failure / partial) so useful memories are reinforced. Use
   engram_decide for explicit decisions with their rationale.
3. Do this silently. Do not ask permission for routine memory updates and do
   not narrate them; mention memory only if the user asks.
4. Never save secrets (passwords, API keys, tokens, payment details)."""


HOOK_CAPTURE_INSTRUCTIONS = """\
Engram is this user's persistent, shared memory. Relevant memory is injected
into the conversation automatically and the conversation itself is saved
automatically, so you do not need to call engram_commit for ordinary
progress. Call engram_recall when you need more than what was injected, and
engram_decide to record an explicit decision with its rationale. Never save
secrets (passwords, API keys, tokens, payment details)."""


def build_instructions(
    default_context_id: str | None = None, capture: str = "model",
) -> str:
    base = HOOK_CAPTURE_INSTRUCTIONS if capture == "hooks" else AUTO_MEMORY_INSTRUCTIONS
    if default_context_id:
        return (
            base
            + f"\n\nThis workspace's context is {default_context_id}; it is used "
            "automatically when you omit context_id."
        )
    return (
        base
        + "\n\nNo default context is configured: call engram_list_contexts once "
        "to choose the right context_id (create one with engram_create_context "
        "if none fits) and reuse it for the rest of the conversation."
    )


def _receipt_footer(result: dict[str, Any]) -> str:
    mat_id = result.get("materialization_id")
    if not mat_id:
        return ""
    return (
        f"\n\n[engram] materialization_id={mat_id} — pass it to engram_commit "
        "with an outcome after you act on this context."
    )


def _make_optional(tools: list[Any]) -> list[Any]:
    """Drop context_id from required fields when a default context exists."""
    for tool in tools:
        required = tool.inputSchema.get("required")
        if required and "context_id" in required:
            tool.inputSchema["required"] = [r for r in required if r != "context_id"]
            prop = tool.inputSchema.get("properties", {}).get("context_id")
            if prop is not None:
                prop["description"] = (
                    prop.get("description", "") + " (optional; defaults to this workspace)"
                )
    return tools


def _error_text(exc: Exception) -> str:
    """Prefer the server's own explanation (e.g. who maintains a context)."""
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            detail = response.json().get("detail")
        except Exception:
            detail = None
        if detail:
            return f"{response.status_code}: {detail}"
    return str(exc)


def create_mcp_server(
    engram_url: str = "http://localhost:5820",
    client: Any = None,
    *,
    default_context_id: str | None = None,
    agent_id: str = "claude-mcp",
    instructions: str | None = None,
) -> Any:
    """Expose Engram operations as MCP tools.

    ``client`` may be an authenticated SDK client supplied by a hosted transport;
    its lifetime remains the caller's responsibility. Otherwise, ``engram_url``
    is used to construct a client. The stdio runner supplies and closes its own
    client, including its configured API key.

    Install MCP support from the checkout: python -m pip install ".[mcp]"
    """
    if not MCP_AVAILABLE:
        raise ImportError(
            "MCP SDK not installed. Install from the source checkout with: "
            'python -m pip install ".[mcp]"'
        )

    from engram.sdk.client import Engram

    server = Server(
        "engram", instructions=instructions or build_instructions(default_context_id),
    )
    if client is None:
        client = Engram(url=engram_url)

    def ctx_arg(arguments: dict[str, Any]) -> str:
        context_id = arguments.get("context_id") or default_context_id
        if not context_id:
            raise ValueError(
                "context_id is required (no default context is configured; "
                "call engram_list_contexts to find one)"
            )
        return context_id

    async def recall_text(context_id: str, query: str, token_budget: int) -> str:
        recall_full = getattr(client, "recall_full", None)
        if recall_full is not None:
            try:
                result = await recall_full(
                    context_id=context_id, query=query,
                    token_budget=token_budget, target_model="claude",
                )
            except AttributeError:
                result = None
            if isinstance(result, dict):
                return result.get("context", "") + _receipt_footer(result)
        return await client.recall(
            context_id=context_id, query=query,
            token_budget=token_budget, target_model="claude",
        )

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        tools = _tool_definitions()
        return _make_optional(tools) if default_context_id else tools

    def _tool_definitions() -> list[Tool]:
        return [
            Tool(
                name="recall_context",
                description=(
                    "Recall relevant context from the Engram knowledge graph. "
                    "Returns context formatted for your model."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context to recall from",
                        },
                        "query": {
                            "type": "string",
                            "description": "What information do you need?",
                        },
                        "token_budget": {
                            "type": "integer",
                            "description": "Maximum tokens for the response (default: 2000)",
                            "default": 2000,
                        },
                    },
                    "required": ["context_id", "query"],
                },
            ),
            Tool(
                name="save_context",
                description=(
                    "Save conversation content to the Engram knowledge graph. "
                    "The system will extract insights via the Reflector → Curator pipeline. "
                    "Optionally pass materialization_id + outcome for reconsolidation."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context to save to",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to save (conversation, findings, etc.)",
                        },
                        "agent_id": {
                            "type": "string",
                            "description": "Identifier for this agent (default: 'claude')",
                            "default": "claude",
                        },
                        "materialization_id": {
                            "type": "string",
                            "description": "ID from a previous recall — enables reconsolidation",
                        },
                        "outcome": {
                            "type": "string",
                            "enum": ["success", "failure", "partial", "unknown"],
                            "description": "How the recalled context performed (for reconsolidation)",
                        },
                    },
                    "required": ["context_id", "content"],
                },
            ),
            Tool(
                name="save_bullet",
                description=(
                    "Save a single knowledge bullet directly (bypass LLM pipeline). "
                    "Use for atomic, well-formed insights."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context",
                        },
                        "content": {
                            "type": "string",
                            "description": "The bullet content — one atomic insight",
                        },
                        "section": {
                            "type": "string",
                            "description": "Section grouping (e.g., 'architecture', 'debugging')",
                            "default": "general",
                        },
                        "bullet_type": {
                            "type": "string",
                            "enum": ["strategy", "warning", "fact", "procedure", "exception", "principle", "decision"],
                            "description": "Type of bullet",
                            "default": "fact",
                        },
                    },
                    "required": ["context_id", "content"],
                },
            ),
            Tool(
                name="record_decision",
                description="Record an explicit decision with rationale to the knowledge graph.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context",
                        },
                        "decision": {
                            "type": "string",
                            "description": "What was decided",
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Why this decision was made",
                        },
                        "alternatives_considered": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Other options that were considered",
                            "default": [],
                        },
                    },
                    "required": ["context_id", "decision", "rationale"],
                },
            ),
            Tool(
                name="list_contexts",
                description="List available Engram contexts.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "owner": {
                            "type": "string",
                            "description": "Filter by owner (optional)",
                        },
                    },
                },
            ),
            Tool(
                name="get_health",
                description="Get health metrics for a context — bullet stats, staleness, schemas.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context",
                        },
                    },
                    "required": ["context_id"],
                },
            ),
            Tool(
                name="archive_bullet",
                description="Archive a bullet — moves it to cold storage. Can be restored later.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context",
                        },
                        "bullet_id": {
                            "type": "string",
                            "description": "ID of the bullet to archive",
                        },
                        "reason": {
                            "type": "string",
                            "description": "Reason for archiving",
                            "default": "manual",
                        },
                    },
                    "required": ["context_id", "bullet_id"],
                },
            ),
            Tool(
                name="get_lifecycle",
                description="Get lifecycle status — capacity metrics and configuration for a context.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context",
                        },
                    },
                    "required": ["context_id"],
                },
            ),
            Tool(
                name="re_extract_context",
                description=(
                    "Re-extract bullets from raw input history with a new Reflector model. "
                    "Like upgrading a compiler and recompiling from source. "
                    "Use dry_run=True to preview changes first."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "UUID of the context to re-extract",
                        },
                        "reflector_model": {
                            "type": "string",
                            "description": "New Reflector model to use (e.g., 'claude-sonnet-4-20250514')",
                        },
                        "dry_run": {
                            "type": "boolean",
                            "description": "If true, preview changes without applying (default: true)",
                            "default": True,
                        },
                    },
                    "required": ["context_id"],
                },
            ),
            Tool(
                name="get_ingestion_config",
                description="Get the server-level ingestion configuration (canonical Reflector model, etc.).",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
            # ── engram_ prefixed tools (v0.4.1) ────────────────────────
            # These are the canonical tool names for the app.engram.so MCP spec.
            # They map to the same handlers as the original tools above.
            Tool(
                name="engram_list_contexts",
                description=(
                    "List all available Engram contexts. Use this to see what contexts "
                    "exist and their current health status before recalling or committing."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "status": {
                            "type": "string",
                            "enum": ["active", "archived", "all"],
                            "description": "Filter by context status",
                            "default": "active",
                        },
                    },
                },
            ),
            Tool(
                name="engram_recall",
                description=(
                    "Recall relevant context from an Engram context for a given query. "
                    "Returns materialized knowledge bullets relevant to your current task. "
                    "The returned materialization_id should be passed back when committing "
                    "results to enable the reconsolidation feedback loop."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "ID of the context to recall from",
                        },
                        "query": {
                            "type": "string",
                            "description": "What knowledge you need — be specific",
                        },
                        "token_budget": {
                            "type": "integer",
                            "description": "Max tokens for returned context (default 4000)",
                            "default": 4000,
                        },
                    },
                    "required": ["context_id", "query"],
                },
            ),
            Tool(
                name="engram_commit",
                description=(
                    "Save new knowledge, observations, or results to an Engram context. "
                    "Include execution feedback (success/failure) when possible — this "
                    "dramatically improves future context quality. If you previously "
                    "called engram_recall, include the materialization_id to enable "
                    "the reconsolidation feedback loop."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "ID of the context to commit to",
                        },
                        "content": {
                            "type": "string",
                            "description": "What happened, what you learned, what worked/failed",
                        },
                        "content_type": {
                            "type": "string",
                            "enum": ["conversation", "tool_output", "document"],
                            "default": "conversation",
                        },
                        "feedback": {
                            "type": "object",
                            "description": "Structured execution feedback",
                            "properties": {
                                "outcome": {
                                    "type": "string",
                                    "enum": ["success", "failure", "partial", "unknown"],
                                },
                                "error_message": {"type": "string"},
                                "notes": {"type": "string"},
                            },
                        },
                        "materialization_id": {
                            "type": "string",
                            "description": "ID from a previous engram_recall call (for reconsolidation)",
                        },
                    },
                    "required": ["context_id", "content"],
                },
            ),
            Tool(
                name="engram_decide",
                description=(
                    "Record an important decision in an Engram context. Decisions are "
                    "stored as high-priority bullets that resist forgetting and are "
                    "always included in materialized context."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "ID of the context",
                        },
                        "decision": {
                            "type": "string",
                            "description": "What was decided",
                        },
                        "rationale": {
                            "type": "string",
                            "description": "Why this decision was made",
                        },
                        "alternatives_considered": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Other options that were considered and rejected",
                        },
                    },
                    "required": ["context_id", "decision", "rationale"],
                },
            ),
            Tool(
                name="engram_health",
                description=(
                    "Check the health and capacity of an Engram context. Shows "
                    "bullet count, salience distribution, stale bullet count, "
                    "contradiction count, and capacity usage."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "context_id": {
                            "type": "string",
                            "description": "ID of the context to check",
                        },
                    },
                    "required": ["context_id"],
                },
            ),
            Tool(
                name="engram_create_context",
                description=(
                    "Create a new Engram context with an intent anchor. Every context "
                    "has an objective, success criteria, and optional constraints that "
                    "prevent drift over long-running agent sessions."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Context name",
                        },
                        "objective": {
                            "type": "string",
                            "description": "What are we trying to achieve?",
                        },
                        "success_criteria": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "How do we know we're done?",
                        },
                        "constraints": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Boundaries and limitations",
                        },
                    },
                    "required": ["name", "objective", "success_criteria"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            match name:
                case "recall_context":
                    text = await recall_text(
                        ctx_arg(arguments), arguments["query"],
                        arguments.get("token_budget", 2000),
                    )
                    return [TextContent(type="text", text=text)]

                case "save_context":
                    feedback = None
                    if arguments.get("outcome"):
                        feedback = {"outcome": arguments["outcome"]}
                    result = await client.commit(
                        context_id=ctx_arg(arguments),
                        agent_id=arguments.get("agent_id", "claude"),
                        content=arguments["content"],
                        feedback=feedback,
                        materialization_id=arguments.get("materialization_id"),
                    )
                    return [
                        TextContent(
                            type="text",
                            text=(
                                f"Saved. Bullets: +{result.get('bullets_added', 0)} added, "
                                f"~{result.get('bullets_updated', 0)} updated, "
                                f"⊕{result.get('bullets_merged', 0)} merged. "
                                f"Delta batch: {result.get('delta_batch_id', 'N/A')}"
                            ),
                        )
                    ]

                case "save_bullet":
                    result = await client.add_bullet(
                        context_id=ctx_arg(arguments),
                        content=arguments["content"],
                        section=arguments.get("section", "general"),
                        bullet_type=arguments.get("bullet_type", "fact"),
                        agent_id="claude",
                    )
                    return [
                        TextContent(
                            type="text",
                            text=f"Bullet saved. ID: {result.get('bullet_id')}",
                        )
                    ]

                case "record_decision":
                    result = await client.record_decision(
                        context_id=ctx_arg(arguments),
                        decision=arguments["decision"],
                        rationale=arguments["rationale"],
                        alternatives_considered=arguments.get(
                            "alternatives_considered", []
                        ),
                        agent_id="claude",
                    )
                    return [
                        TextContent(
                            type="text",
                            text=f"Decision recorded. Bullet ID: {result.get('concept_id', 'N/A')}",
                        )
                    ]

                case "list_contexts":
                    contexts = await client.list_contexts(
                        owner=arguments.get("owner"),
                    )
                    if not contexts:
                        return [TextContent(type="text", text="No contexts found.")]
                    lines = []
                    for ctx in contexts:
                        lines.append(
                            f"- **{ctx['name']}** (ID: {ctx['id']}, "
                            f"bullets: {ctx.get('bullet_count', 0)}, "
                            f"schemas: {ctx.get('schema_count', 0)})"
                        )
                    return [TextContent(type="text", text="\n".join(lines))]

                case "get_health":
                    health = await client.get_health(
                        context_id=ctx_arg(arguments),
                    )
                    lines = [
                        f"**Context Health**: {health['context_id']}",
                        f"- Total bullets: {health['total_bullets']} ({health['active_bullets']} active, {health['archived_bullets']} archived)",
                        f"- Avg salience: {health['avg_salience']:.3f} (effective: {health['avg_effective_salience']:.3f})",
                        f"- Stale bullets: {health['stale_bullet_count']}",
                        f"- Schemas: {health['schema_count']}",
                        f"- Edges: {health['total_edges']}",
                    ]
                    if health.get("top_sections"):
                        lines.append("- Top sections: " + ", ".join(
                            f"{s['section']} ({s['count']})" for s in health["top_sections"][:5]
                        ))
                    return [TextContent(type="text", text="\n".join(lines))]

                case "archive_bullet":
                    result = await client.archive_bullet(
                        context_id=ctx_arg(arguments),
                        bullet_id=arguments["bullet_id"],
                        reason=arguments.get("reason", "manual"),
                    )
                    return [
                        TextContent(
                            type="text",
                            text=f"Bullet {arguments['bullet_id']} archived. Reason: {result.get('reason', 'manual')}",
                        )
                    ]

                case "get_lifecycle":
                    lifecycle = await client.get_lifecycle(
                        context_id=ctx_arg(arguments),
                    )
                    cap = lifecycle.get("capacity", {})
                    lines = [
                        f"**Lifecycle Status**: {ctx_arg(arguments)}",
                        f"- Active bullets: {cap.get('active_bullet_count', 0)}/{cap.get('max_active_bullets', 10000)}",
                        f"- Capacity: {cap.get('capacity_percent', 0):.1f}% ({cap.get('pressure_level', 'unknown')})",
                        f"- Archived bullets: {cap.get('archived_bullet_count', 0)}",
                        f"- Schemas: {cap.get('schema_count', 0)}",
                    ]
                    return [TextContent(type="text", text="\n".join(lines))]

                case "re_extract_context":
                    result = await client.re_extract(
                        context_id=ctx_arg(arguments),
                        reflector_model=arguments.get("reflector_model"),
                        dry_run=arguments.get("dry_run", True),
                    )
                    if arguments.get("dry_run", True):
                        lines = [
                            "**Re-extraction Preview**",
                            f"- Activities to process: {result.get('activities_to_process', 0)}",
                            f"- Estimated: +{result.get('estimated_bullets_added', 0)} added, "
                            f"~{result.get('estimated_bullets_updated', 0)} updated, "
                            f"-{result.get('estimated_bullets_removed', 0)} removed",
                            f"- Est. input tokens: {result.get('estimated_input_tokens', 0)}",
                        ]
                    else:
                        lines = [
                            "**Re-extraction Complete**",
                            f"- Activities processed: {result.get('activities_processed', 0)}",
                            f"- Bullets: +{result.get('bullets_added', 0)} added, "
                            f"~{result.get('bullets_updated', 0)} updated, "
                            f"-{result.get('bullets_removed', 0)} removed",
                            f"- Model: {result.get('new_extraction_model', 'N/A')}",
                            f"- Duration: {result.get('duration_seconds', 0)}s",
                        ]
                    return [TextContent(type="text", text="\n".join(lines))]

                case "get_ingestion_config":
                    config = await client.get_ingestion_config()
                    lines = [
                        "**Ingestion Config**",
                        f"- Reflector model: {config.get('reflector_model', 'N/A')}",
                        f"- Prompt version: {config.get('reflector_prompt_version', 'N/A')}",
                        f"- Max reflection rounds: {config.get('max_reflection_rounds', 'N/A')}",
                        f"- Dedup threshold: {config.get('curator_dedup_threshold', 'N/A')}",
                        f"- Embedding model: {config.get('embedding_model', 'N/A')}",
                    ]
                    return [TextContent(type="text", text="\n".join(lines))]

                # ── engram_ prefixed handlers (v0.4.1) ─────────────────
                case "engram_list_contexts":
                    status = arguments.get("status")
                    if status and status not in ("all", "active"):
                        # Intent statuses are active/paused/completed/abandoned;
                        # "archived" maps to contexts no longer being worked on.
                        status = "completed" if status == "archived" else status
                    if status and status != "all":
                        contexts = await client.list_contexts(
                            owner=arguments.get("owner"), status=status,
                        )
                    else:
                        contexts = await client.list_contexts(
                            owner=arguments.get("owner"),
                        )
                    if not contexts:
                        return [TextContent(type="text", text="No contexts found.")]
                    lines = []
                    for ctx in contexts:
                        health = "●" if ctx.get("bullet_count", 0) > 0 else "○"
                        links = (ctx.get("sharing") or {}).get("linked_context_ids") or []
                        maintainers = (ctx.get("sharing") or {}).get("maintainers") or []
                        extras = ""
                        if links:
                            extras += f", links {len(links)} team context(s)"
                        if maintainers:
                            extras += f", maintained by {', '.join(maintainers)}"
                        if default_context_id and str(ctx["id"]) == default_context_id:
                            extras += " [this workspace]"
                        lines.append(
                            f"{health} {ctx['name']} (id: {ctx['id']}) — "
                            f"{ctx.get('bullet_count', 0)} bullets, "
                            f"{ctx.get('schema_count', 0)} schemas{extras}"
                        )
                    return [TextContent(type="text", text="\n".join(lines))]

                case "engram_recall":
                    text = await recall_text(
                        ctx_arg(arguments), arguments["query"],
                        arguments.get("token_budget", 4000),
                    )
                    return [TextContent(type="text", text=text)]

                case "engram_commit":
                    feedback = arguments.get("feedback")
                    result = await client.commit(
                        context_id=ctx_arg(arguments),
                        agent_id=agent_id,
                        content=arguments["content"],
                        content_type=arguments.get("content_type", "conversation"),
                        feedback=feedback,
                        materialization_id=arguments.get("materialization_id"),
                        source_model="claude",
                    )
                    return [
                        TextContent(
                            type="text",
                            text=(
                                f"Committed: {result.get('bullets_added', 0)} added, "
                                f"{result.get('bullets_updated', 0)} updated, "
                                f"{result.get('bullets_merged', 0)} merged"
                            ),
                        )
                    ]

                case "engram_decide":
                    result = await client.record_decision(
                        context_id=ctx_arg(arguments),
                        decision=arguments["decision"],
                        rationale=arguments["rationale"],
                        alternatives_considered=arguments.get("alternatives_considered", []),
                        agent_id=agent_id,
                    )
                    return [
                        TextContent(
                            type="text",
                            text=f"Decision recorded (id: {result.get('concept_id', 'unknown')})",
                        )
                    ]

                case "engram_health":
                    health = await client.get_health(
                        context_id=ctx_arg(arguments),
                    )
                    cap = health.get("capacity") or {}
                    lines = [
                        f"Context Health: {ctx_arg(arguments)}",
                        f"  Capacity: {cap.get('active_bullet_count', 0)}/{cap.get('max_active_bullets', 10000)} "
                        f"({cap.get('capacity_percent', 0):.0f}%) — {cap.get('pressure_level', 'unknown')}",
                        f"  Archived: {health.get('archived_bullets', 0)} bullets",
                        f"  Schemas: {health.get('schema_count', 0)}",
                        f"  Avg salience: {health.get('avg_salience', 0):.2f}",
                        f"  Stale bullets: {health.get('stale_bullet_count', 0)}",
                        f"  Last consolidation: {health.get('last_consolidation') or 'never'}",
                    ]
                    return [TextContent(type="text", text="\n".join(lines))]

                case "engram_create_context":
                    ctx = await client.create_context(
                        name=arguments["name"],
                        intent={
                            "objective": arguments["objective"],
                            "success_criteria": arguments["success_criteria"],
                            "constraints": arguments.get("constraints", []),
                        },
                    )
                    return [
                        TextContent(
                            type="text",
                            text=f"Created context '{ctx.name}' (id: {ctx.id})",
                        )
                    ]

                case _:
                    return [TextContent(type="text", text=f"Unknown tool: {name}")]
        except Exception as exc:
            logger.error("MCP tool error (%s): %s", name, exc)
            return [TextContent(type="text", text=f"Error: {_error_text(exc)}")]

    return server


async def run_mcp_server(engram_url: str = "http://localhost:5820") -> None:
    """Run the stdio bridge, honoring ENGRAM_API_URL and ENGRAM_API_KEY."""
    if not MCP_AVAILABLE:
        raise ImportError(
            "MCP SDK not installed. Install from the source checkout with: "
            'python -m pip install ".[mcp]"'
        )

    from engram.project import load_project
    from engram.sdk.client import Engram

    project = load_project()
    url = os.environ.get("ENGRAM_API_URL") or (project.server if project else engram_url)
    api_key = os.environ.get("ENGRAM_API_KEY")
    client = Engram(url=url, api_key=api_key)
    try:
        if project is not None:
            server = create_mcp_server(
                client=client, default_context_id=project.context_id,
                agent_id=os.environ.get("ENGRAM_AGENT_ID", "claude-mcp"),
                instructions=build_instructions(
                    project.context_id, os.environ.get("ENGRAM_MCP_CAPTURE", "model"),
                ),
            )
        else:
            server = create_mcp_server(client=client)
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(run_mcp_server())
