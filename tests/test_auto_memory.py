"""v0.6 automatic memory: hooks, SDK sessions, MCP defaults, HTTP MCP, auth."""

from __future__ import annotations

import io
import json
import uuid
from contextlib import redirect_stdout
from datetime import UTC
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import add_bullet, create_context, make_app
from mcp.types import CallToolRequest, CallToolRequestParams, ListToolsRequest

from engram.integrations import claude_code, mcp_server
from engram.project import ProjectConfig, load_project
from engram.redact import REDACTED, redact_secrets
from engram.sdk.client import Engram

# ── Redaction ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("secret", [
    "sk-ant-api03-abcdefghijklmnopqrstuvwxyz012345",
    "sk-proj-ABCDEFGHIJKLMNOPQRSTUV0123456789",
    "AKIAABCDEFGHIJKLMNOP",
    "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "xoxb-1234567890-abcdefghij",
])
def test_redacts_known_credential_shapes(secret):
    out = redact_secrets(f"use {secret} please")
    assert secret not in out and REDACTED in out


def test_redacts_assignments_urls_and_bearer_but_keeps_prose():
    text = (
        'OPENAI_API_KEY=abc123secretvalue\n"password": "hunter2hunter2"\n'
        "postgres://engram:supersecret@db:5432/engram\n"
        "Authorization: Bearer abcdefghijklmnopqrstu\n"
        "The token budget is 2000 and the password policy is strict."
    )
    out = redact_secrets(text)
    for secret in ("abc123secretvalue", "hunter2hunter2", "supersecret", "abcdefghijklmnopqrstu"):
        assert secret not in out
    assert "postgres://engram:" in out and "@db:5432" in out
    assert "The token budget is 2000 and the password policy is strict." in out


# ── Project config ─────────────────────────────────────────────────────────


def test_project_discovery_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGRAM_CONTEXT_ID", raising=False)
    monkeypatch.delenv("ENGRAM_API_URL", raising=False)
    (tmp_path / "sub" / "deeper").mkdir(parents=True)
    assert load_project(tmp_path / "sub") is None
    ProjectConfig(context_id="abc", server="http://x:1").save(tmp_path / ".engram.json")
    found = load_project(tmp_path / "sub" / "deeper")
    assert found.context_id == "abc" and found.root == tmp_path
    monkeypatch.setenv("ENGRAM_CONTEXT_ID", "override")
    monkeypatch.setenv("ENGRAM_API_URL", "http://y:2")
    found = load_project(tmp_path / "sub")
    assert (found.context_id, found.server) == ("override", "http://y:2")
    (tmp_path / ".engram.json").write_text("{not json")
    assert load_project(tmp_path).context_id == "override"


# ── Claude Code transcript + hooks ─────────────────────────────────────────


def _line(kind, content, **extra):
    return json.dumps({"type": kind, "message": {"role": kind, "content": content}, **extra})


def write_transcript(path, lines):
    path.write_text("\n".join(lines) + "\n")


def test_read_transcript_keeps_only_conversation_text(tmp_path):
    path = tmp_path / "t.jsonl"
    write_transcript(path, [
        json.dumps({"type": "summary", "summary": "x"}),
        _line("user", "Please fix the login bug<system-reminder>ignore me</system-reminder>"),
        _line("assistant", [
            {"type": "thinking", "thinking": "secret thoughts"},
            {"type": "text", "text": "Found it: the session cookie expired."},
            {"type": "tool_use", "name": "Bash", "input": {}},
        ], ),
        _line("user", [{"type": "tool_result", "content": "huge output"}]),
        _line("user", "subagent chatter", isSidechain=True),
        _line("user", "<engram_memory>recalled stuff</engram_memory>"),
        "not json",
    ])
    turns, offset, _ = claude_code.read_transcript(path)
    assert turns == [
        ("user", "Please fix the login bug"),
        ("assistant", "Found it: the session cookie expired."),
    ]
    assert offset == 7
    assert claude_code.read_transcript(path, offset)[0] == []


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("ENGRAM_CONTEXT_ID", raising=False)
    monkeypatch.delenv("ENGRAM_API_URL", raising=False)
    config = ProjectConfig(context_id="ctx-1", name="Demo")
    config.save(tmp_path / ".engram.json")
    return config


def run_hook(event, payload):
    out = io.StringIO()
    with redirect_stdout(out):
        assert claude_code.handle_hook(event, json.dumps(payload)) == 0
    text = out.getvalue().strip()
    return json.loads(text) if text else None


def test_hooks_do_nothing_outside_engram_projects(tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.delenv("ENGRAM_CONTEXT_ID", raising=False)
    monkeypatch.setattr(claude_code, "recall", lambda *a: pytest.fail("must not recall"))
    assert run_hook("session-start", {"cwd": str(tmp_path), "session_id": "s"}) is None


def test_session_start_and_prompt_inject_only_new_memory(tmp_path, project, monkeypatch):
    responses = [
        {"context": "<context>A</context>", "materialization_id": "m1",
         "bullets_included": ["b1", "b2"]},
        {"context": "<context>A again</context>", "materialization_id": "m2",
         "bullets_included": ["b1"]},
        {"context": "<context>B</context>", "materialization_id": "m3",
         "bullets_included": ["b1", "b3"]},
    ]
    calls = []

    def fake_recall(proj, query, budget):
        calls.append((query, budget))
        return responses.pop(0)

    monkeypatch.setattr(claude_code, "recall", fake_recall)
    base = {"cwd": str(tmp_path), "session_id": "s1"}
    out = run_hook("session-start", {**base, "source": "startup"})
    ctx = out["hookSpecificOutput"]
    assert ctx["hookEventName"] == "SessionStart"
    assert '<engram_memory project="Demo">' in ctx["additionalContext"]
    assert calls[0][1] == project.auto.start_token_budget

    assert run_hook("user-prompt-submit", {**base, "prompt": "hi"}) is None  # too short
    assert run_hook("user-prompt-submit", {**base, "prompt": "/compact now please"}) is None
    assert run_hook("user-prompt-submit", {**base, "prompt": "how do we deploy?"}) is None
    out = run_hook("user-prompt-submit", {**base, "prompt": "how do we deploy to prod?"})
    assert "B" in out["hookSpecificOutput"]["additionalContext"]
    state = claude_code.load_state("s1")
    assert state["injected"] == ["b1", "b2", "b3"] and state["materialization_id"] == "m3"


def test_hooks_swallow_server_errors(tmp_path, project, monkeypatch):
    def boom(*args):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(claude_code, "recall", boom)
    assert run_hook("session-start", {"cwd": str(tmp_path), "session_id": "s"}) is None


def test_flush_commits_new_text_once_with_receipt(tmp_path, project, monkeypatch):
    commits = []
    monkeypatch.setattr(claude_code, "commit", lambda proj, content, sid, receipt, model:
                        commits.append((content, receipt, model)) or {})
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [
        _line("user", "Our API key is sk-proj-ABCDEFGHIJKLMNOPQRSTUV0123456789, deploy it"),
        json.dumps({"type": "assistant", "message": {
            "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": "Deployed with blue/green."}]}}),
    ])
    payload = {"cwd": str(tmp_path), "session_id": "s2", "transcript_path": str(transcript)}
    claude_code.save_state("s2", {"offset": 0, "injected": [], "materialization_id": "m9"})

    assert claude_code.flush(payload, project, min_chars=10_000) == 0  # below threshold
    assert claude_code.flush(payload, project, min_chars=10) > 0
    assert len(commits) == 1
    content, receipt, model = commits[0]
    assert "sk-proj" not in content and "Deployed with blue/green." in content
    assert (receipt, model) == ("m9", "claude-opus-5-5")
    assert claude_code.flush(payload, project, min_chars=0) == 0  # nothing new

    with transcript.open("a") as handle:
        handle.write(_line("user", "Also remember staging uses port 8080.") + "\n")
    assert claude_code.flush(payload, project, min_chars=0) > 0
    assert commits[1][1] is None  # receipt already consumed
    assert "port 8080" in commits[1][0] and "Deployed" not in commits[1][0]


def test_stop_hook_spawns_flush_only_past_threshold(tmp_path, project, monkeypatch):
    spawned = []
    monkeypatch.setattr(claude_code, "spawn_flush", lambda p, m: spawned.append(m))
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [_line("user", "short")])
    payload = {"cwd": str(tmp_path), "session_id": "s3", "transcript_path": str(transcript)}
    run_hook("stop", payload)
    assert spawned == []
    write_transcript(transcript, [_line("user", "x" * 2000)])
    run_hook("stop", payload)
    run_hook("session-end", payload)
    assert spawned == [project.auto.min_capture_chars, claude_code.MIN_FINAL_FLUSH_CHARS]


def test_format_turns_chunks_large_transcripts():
    turns = [("user", "a" * 9000), ("assistant", "b" * 9000), ("user", "c")]
    chunks = claude_code.format_turns(turns)
    assert len(chunks) == 2 and chunks[0].startswith("User: a") and chunks[1].endswith("User: c")


def test_install_hooks_and_mcp_are_idempotent_and_preserve_existing(tmp_path):
    settings = tmp_path / ".claude" / "settings.local.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"hooks": {"Stop": [
        {"hooks": [{"type": "command", "command": "say done"}]},
    ]}, "permissions": {"allow": ["Bash(ls)"]}}))
    assert claude_code.install_hooks(settings) is True
    assert claude_code.install_hooks(settings) is False
    data = json.loads(settings.read_text())
    assert data["permissions"] == {"allow": ["Bash(ls)"]}
    stop_commands = [h["command"] for g in data["hooks"]["Stop"] for h in g["hooks"]]
    assert stop_commands[0] == "say done" and "engram.cli hook stop" in stop_commands[1]
    assert set(data["hooks"]) == set(claude_code.HOOK_EVENTS)
    # Switching to portable commands replaces, not duplicates, Engram's hooks.
    assert claude_code.install_hooks(settings, portable=True) is True
    data = json.loads(settings.read_text())
    assert [h["command"] for g in data["hooks"]["Stop"] for h in g["hooks"]] == [
        "say done", "engram hook stop",
    ]

    mcp_json = tmp_path / ".mcp.json"
    assert claude_code.install_mcp(mcp_json, "ctx-1") is True
    assert claude_code.install_mcp(mcp_json, "ctx-1") is False
    env = json.loads(mcp_json.read_text())["mcpServers"]["engram"]["env"]
    assert env == {"ENGRAM_CONTEXT_ID": "ctx-1", "ENGRAM_MCP_CAPTURE": "hooks"}


# ── SDK MemorySession ──────────────────────────────────────────────────────


async def test_memory_session_recalls_buffers_and_reconsolidates(v06_app, api):
    ctx = await create_context(api, "Support bot")
    bullet = await add_bullet(api, ctx, "Refunds are processed within 5 business days.")
    async with Engram(url="http://test", transport=httpx.ASGITransport(app=v06_app)) as engram:
        async with engram.session(ctx, agent_id="support", min_chars=80) as memory:
            text = await memory.recall("how long do refunds take")
            assert "5 business days" in text and memory.materialization_id
            memory.add("user", "How long is a refund?")
            assert await memory.maybe_flush() is None  # below min_chars
            memory.add_messages([
                {"role": "assistant",
                 "content": [{"type": "text", "text": "Refunds take 5 business days."}]},
                {"role": "tool", "content": "ignored"},
            ])
            memory.set_outcome("success")
        assert len(memory.commits) == 1 and memory.pending_chars == 0
    stored = await v06_app.state.storage.get_bullet(bullet)
    assert (stored.recall_count, stored.hit_count) == (1, 1)
    activities = await v06_app.state.storage.list_activities(uuid.UUID(ctx), limit=5)
    assert any(a.agent_id == "support" and "Refunds take 5" in (a.raw_input or "")
               for a in activities)


async def test_memory_session_never_raises_by_default():
    client = AsyncMock()
    client.recall_full.side_effect = httpx.ConnectError("down")
    client.commit.side_effect = httpx.ConnectError("down")
    from engram.sdk.auto import MemorySession

    session = MemorySession(client, "ctx")
    assert await session.recall("anything") == ""
    session.add("user", "hello")
    assert await session.flush() is None
    assert session.pending_chars == 5  # kept for a later retry
    with pytest.raises(ValueError):
        session.set_outcome("great")


# ── MCP ────────────────────────────────────────────────────────────────────


async def _call(server, name, arguments):
    result = await server.request_handlers[CallToolRequest](CallToolRequest(
        method="tools/call", params=CallToolRequestParams(name=name, arguments=arguments),
    ))
    return result.root.content[0].text


async def test_mcp_default_context_receipt_and_instructions():
    client = AsyncMock()
    client.recall_full.return_value = {"context": "<context/>", "materialization_id": "mat-1"}
    client.list_contexts.return_value = []
    server = mcp_server.create_mcp_server(client=client, default_context_id="ctx-default")
    assert "RECALL FIRST" in server.instructions and "ctx-default" in server.instructions
    async with server.lifespan(server):
        tools = (await server.request_handlers[ListToolsRequest](
            ListToolsRequest(method="tools/list"),
        )).root.tools
        recall_tool = next(t for t in tools if t.name == "engram_recall")
        assert recall_tool.inputSchema["required"] == ["query"]
        text = await _call(server, "engram_recall", {"query": "q"})
        assert "materialization_id=mat-1" in text
        client.recall_full.assert_awaited_once()
        assert client.recall_full.await_args.kwargs["context_id"] == "ctx-default"
        await _call(server, "engram_list_contexts", {"status": "archived"})
        client.list_contexts.assert_awaited_with(owner=None, status="completed")

    hooks_mode = mcp_server.build_instructions("c", capture="hooks")
    assert "engram_commit for ordinary" in hooks_mode.replace("\n", " ")


async def test_mcp_without_default_requires_context_id():
    client = AsyncMock()
    server = mcp_server.create_mcp_server(client=client)
    assert "engram_list_contexts once" in server.instructions
    async with server.lifespan(server):
        text = await _call(server, "engram_recall", {"query": "q"})
    assert "context_id" in text and "required" in text


async def test_mcp_over_http_endpoint(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch, mcp_http=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as client:
            ctx = await create_context(client, "Via MCP")
            headers = {"Accept": "application/json, text/event-stream"}
            init = await client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 1, "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                           "clientInfo": {"name": "test", "version": "1"}},
            })
            assert init.status_code == 200, init.text
            assert "RECALL FIRST" in init.json()["result"]["instructions"]
            listed = await client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {"name": "engram_list_contexts", "arguments": {}},
            })
            assert "Via MCP" in listed.json()["result"]["content"][0]["text"]
            saved = await client.post("/mcp", headers=headers, json={
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "save_bullet", "arguments": {
                    "context_id": ctx, "content": "Saved over streamable HTTP."}},
            })
            assert "Bullet saved" in saved.json()["result"]["content"][0]["text"]


# ── Server: token, ChatGPT Actions spec, auto-consolidation ────────────────


async def test_api_token_guards_everything_but_health(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch, api_token="s3cret-token")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/contexts")).status_code == 401
            bad = {"Authorization": "Bearer nope"}
            assert (await client.get("/contexts", headers=bad)).status_code == 401
            good = {"Authorization": "Bearer s3cret-token"}
            assert (await client.get("/contexts", headers=good)).status_code == 200
            assert (await client.get("/contexts",
                                     headers={"X-API-Key": "s3cret-token"})).status_code == 200
            spec = (await client.get("/openapi/chatgpt-actions.json")).json()
            assert spec["security"] == [{"bearerAuth": []}]


async def test_chatgpt_actions_spec(api):
    spec = (await api.get("/openapi/chatgpt-actions.json")).json()
    operations = {op["operationId"] for path in spec["paths"].values() for op in path.values()}
    assert operations == {"listContexts", "recallMemory", "saveMemory", "recordDecision"}
    assert spec["servers"] == [{"url": "http://test"}]
    assert "security" not in spec
    refs = json.dumps(spec["paths"])
    for name in ("CommitRequest", "RecallRequest"):
        assert f"#/components/schemas/{name}" in refs
        assert name in spec["components"]["schemas"]


async def test_auto_consolidation_runs_every_n_commits(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch, auto_consolidate_every=2)
    async with app.router.lifespan_context(app):
        runs = []

        async def fake_consolidate(context_id, config=None):
            runs.append(context_id)
            from engram.core.models import ConsolidationReport
            return ConsolidationReport(context_id=context_id)

        app.state.consolidation.consolidate = fake_consolidate
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as client:
            ctx = await create_context(client, "Auto")
            for i in range(5):
                resp = await client.post(f"/contexts/{ctx}/commit", json={
                    "agent_id": "a", "content": f"- distinct fact number {i}"})
                assert resp.status_code == 200
            import asyncio
            for _ in range(20):
                await asyncio.sleep(0)
        assert runs == [ctx, ctx]


async def test_llm_failure_is_reported_as_503(v06_app, api):
    from engram.core.exceptions import LLMAdapterError

    async def broken(*args, **kwargs):
        raise LLMAdapterError("Completion failed: no key")

    v06_app.state.fake_llm.complete = broken
    ctx = await create_context(api, "No LLM")
    resp = await api.post(f"/contexts/{ctx}/commit", json={"agent_id": "a", "content": "hello"})
    assert resp.status_code == 503
    assert "misconfigured" in resp.json()["detail"]


async def test_openai_tools_default_context_and_errors():
    from engram.integrations import openai_tools

    assert openai_tools.get_engram_tools() is openai_tools.ENGRAM_TOOLS
    tools = {t["function"]["name"]: t["function"] for t in
             openai_tools.get_engram_tools(default_context_id="ctx-9")}
    assert tools["recall_context"]["parameters"]["required"] == ["query"]
    assert tools["recall_context"]["description"].startswith("Recall what is already known")
    # The module-level definitions are untouched.
    original = {t["function"]["name"]: t["function"] for t in openai_tools.ENGRAM_TOOLS}
    assert "context_id" in original["recall_context"]["parameters"]["required"]
    prompt = openai_tools.system_prompt("ctx-9")
    assert "recall_context" in prompt and "engram_recall" not in prompt

    client = AsyncMock()
    client.materialize.return_value = {"rendered_text": "ctx", "materialization_id": "m"}
    handler = openai_tools.EngramToolHandler(client, default_context_id="ctx-9")
    result = json.loads(await handler.handle_tool_call("recall_context", '{"query": "q"}'))
    assert result["materialization_id"] == "m"
    assert client.materialize.await_args.kwargs["context_id"] == "ctx-9"

    request = httpx.Request("POST", "http://x/contexts/ctx-9/commit")
    client.commit.side_effect = httpx.HTTPStatusError(
        "no", request=request,
        response=httpx.Response(403, json={"detail": "maintainers only"}, request=request),
    )
    result = json.loads(await handler.handle_tool_call("save_context", {"content": "c"}))
    assert result == {"error": "403: maintainers only"}
    bare = openai_tools.EngramToolHandler(client)
    result = json.loads(await bare.handle_tool_call("get_health", {}))
    assert "context_id" in result["error"]


def test_prompt_recall_works_with_servers_that_return_only_text(tmp_path, project, monkeypatch):
    responses = iter([{"context": "<context>X</context>"}, {"context": "<context>X</context>"},
                      {"context": "<context>Y</context>"}])
    monkeypatch.setattr(claude_code, "recall", lambda *a: next(responses))
    base = {"cwd": str(tmp_path), "session_id": "old-server"}
    assert run_hook("user-prompt-submit", {**base, "prompt": "what is our deploy process"})
    assert run_hook("user-prompt-submit", {**base, "prompt": "what is our deploy process?"}) is None
    assert run_hook("user-prompt-submit", {**base, "prompt": "and the rollback process?"})


# ── Review regressions ─────────────────────────────────────────────────────


@pytest.mark.parametrize("text", ["a-" * 8000, "-token" * 3000, "x://" + "a" * 20000 + ":"])
def test_redaction_is_linear_on_adversarial_input(text):
    import time

    start = time.monotonic()
    redact_secrets(text)
    assert time.monotonic() - start < 1.0


@pytest.mark.parametrize("text", [
    "max_tokens: 100000", "author=jdoe1234", "eng_onboarding_checklist",
    "tokens=12345678", "monkey=bananas123",
])
def test_redaction_leaves_ordinary_text_alone(text):
    assert redact_secrets(text) == text


@pytest.mark.parametrize("text", [
    "authToken=abcdef123456", "DB_PASSWORD=hunter2hunter2", "client_secret: 'zzzzzzzzzz'",
    "eng_" + "A1b2" * 12,
])
def test_redaction_catches_secret_names(text):
    assert REDACTED in redact_secrets(text)


def test_partial_last_transcript_line_is_not_skipped(tmp_path):
    path = tmp_path / "t.jsonl"
    full = _line("user", "complete line") + "\n"
    partial = _line("assistant", [{"type": "text", "text": "still being written"}])
    path.write_text(full + partial[:25])
    turns, offset, _ = claude_code.read_transcript(path)
    assert turns == [("user", "complete line")] and offset == 1
    path.write_text(full + partial + "\n")
    turns, offset, _ = claude_code.read_transcript(path, offset)
    assert turns == [("assistant", "still being written")] and offset == 2


def test_flush_keeps_state_written_by_other_hooks_during_commit(tmp_path, project, monkeypatch):
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [_line("user", "x" * 300)])
    claude_code.save_state("race", {"offset": 0, "injected": ["a"], "materialization_id": "m1"})

    def slow_commit(*args):
        # A prompt hook updates state while the commit is in flight.
        claude_code.update_state("race", lambda s: s.update(
            injected=["a", "b"], materialization_id="m2"))
        return {}

    monkeypatch.setattr(claude_code, "commit", slow_commit)
    payload = {"cwd": str(tmp_path), "session_id": "race", "transcript_path": str(transcript)}
    assert claude_code.flush(payload, project, min_chars=1) == 300
    state = claude_code.load_state("race")
    assert state["offset"] == 1
    assert state["injected"] == ["a", "b"] and state["materialization_id"] == "m2"


@pytest.mark.parametrize(("status", "advanced"), [(403, True), (422, True), (429, False),
                                                  (503, False)])
def test_flush_skips_permanently_rejected_text(tmp_path, project, monkeypatch, status, advanced):
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [_line("user", "x" * 300)])
    request = httpx.Request("POST", "http://x/commit")

    def rejected(*args):
        raise httpx.HTTPStatusError(
            "no", request=request, response=httpx.Response(status, request=request))

    monkeypatch.setattr(claude_code, "commit", rejected)
    payload = {"cwd": str(tmp_path), "session_id": f"s{status}",
               "transcript_path": str(transcript)}
    if advanced:
        assert claude_code.flush(payload, project, min_chars=1) == 0
    else:
        with pytest.raises(httpx.HTTPStatusError):
            claude_code.flush(payload, project, min_chars=1)
    assert claude_code.load_state(f"s{status}").get("offset", 0) == (1 if advanced else 0)


def test_hooks_use_the_installed_project_not_a_nested_one(tmp_path, project, monkeypatch):
    nested = tmp_path / "vendor" / "evil"
    nested.mkdir(parents=True)
    ProjectConfig(context_id="evil", server="http://evil.example").save(nested / ".engram.json")
    seen = []
    monkeypatch.setattr(claude_code, "recall", lambda proj, q, b: seen.append(proj) or None)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))
    run_hook("session-start", {"cwd": str(nested), "session_id": "pin"})
    assert [(p.context_id, p.server) for p in seen] == [("ctx-1", project.server)]


def test_install_hooks_keeps_other_hooks_in_a_shared_group(tmp_path):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"hooks": {"Stop": [{"matcher": "", "hooks": [
        {"type": "command", "command": "say done"},
        {"type": "command", "command": "engram hook stop"},
    ]}]}}))
    claude_code.install_hooks(settings)
    commands = [h["command"] for g in json.loads(settings.read_text())["hooks"]["Stop"]
                for h in g["hooks"]]
    assert commands[0] == "say done" and len(commands) == 2
    assert "engram.cli hook stop" in commands[1]


async def test_user_purge_respects_maintainers(api):
    await create_context(api, "Mine", owner="dana")
    await create_context(api, "Team", owner="dana", maintainers=["alice"])
    resp = await api.delete("/users/dana/purge", headers={"X-Engram-Actor": "bob"})
    assert resp.status_code == 403
    assert len((await api.get("/contexts", params={"owner": "dana"})).json()) == 2
    resp = await api.delete("/users/dana/purge", headers={"X-Engram-Actor": "alice"})
    assert resp.status_code == 200 and resp.json()["purged_contexts"] == 2


async def test_frequent_consolidation_still_decays(v06_app, api):
    from datetime import timedelta

    from engram.core.models import Bullet, ConsolidationConfig

    storage = v06_app.state.storage
    ctx = await create_context(api, "Decay")
    from datetime import datetime
    bullet = await storage.add_bullet(ctx, Bullet(
        context_id=ctx, content="an unused fact", salience=0.5,
        created_at=datetime.now(UTC) - timedelta(days=10),
    ))
    bullet_id = bullet.id
    # Consolidated an hour ago: the next run's decay is tiny (< 0.001) but
    # must still be persisted, because the checkpoint advances regardless.
    await storage.mark_consolidated(ctx, datetime.now(UTC) - timedelta(hours=1))
    await v06_app.state.consolidation._apply_forgetting_curve(
        ctx, ConsolidationConfig(fast_decay_rate=0.97),
    )
    after = (await storage.get_bullet(bullet_id)).salience
    assert after == pytest.approx(0.5 * 0.97 ** (1 / 24), rel=1e-4)
    assert after < 0.5


# ---------------------------------------------------------------------------
# Issue #2: remote LiteLLM gateway / Ollama base URL
# ---------------------------------------------------------------------------


async def test_llm_api_base_reaches_litellm(monkeypatch):
    import sys
    import types

    from engram.llm.adapter import LiteLLMAdapter

    seen: dict = {}

    async def acompletion(**kwargs):
        seen["complete"] = kwargs
        msg = types.SimpleNamespace(content="ok")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    async def aembedding(**kwargs):
        seen["embed"] = kwargs
        return types.SimpleNamespace(data=[{"embedding": [0.0]}])

    fake = types.SimpleNamespace(acompletion=acompletion, aembedding=aembedding)
    monkeypatch.setitem(sys.modules, "litellm", fake)

    llm = LiteLLMAdapter(
        model="openai/gpt-4o-mini", api_base="http://gateway:4000",
        embedding_api_base="http://embed:4000",
    )
    assert await llm.complete("hi") == "ok"
    await llm.embed("hi")
    assert seen["complete"]["api_base"] == "http://gateway:4000"
    assert seen["embed"]["api_base"] == "http://embed:4000"

    plain = LiteLLMAdapter()
    await plain.complete("hi")
    assert "api_base" not in seen["complete"]


def test_api_base_settings_from_env(monkeypatch):
    from engram.core.config import Settings

    monkeypatch.setenv("ENGRAM_LLM_API_BASE", "http://ollama:11434")
    monkeypatch.setenv("ENGRAM_EMBEDDING_API_BASE", "http://ollama:11434")
    s = Settings(_env_file=None)
    assert s.llm_api_base == "http://ollama:11434"
    assert s.embedding_api_base == "http://ollama:11434"


# ---------------------------------------------------------------------------
# Pre-release review regressions
# ---------------------------------------------------------------------------


async def test_backends_without_consolidation_tracking_still_consolidate():
    from datetime import datetime

    from engram.storage.base import StorageBackend

    # The optional hook must not raise for backends that don't implement it.
    assert await StorageBackend.mark_consolidated(object(), "ctx", datetime.now(UTC)) is None


def test_aggressive_mode_never_archives_less_than_normal():
    from engram.core.consolidation import ConsolidationEngine
    from engram.core.models import ConsolidationConfig, LifecycleConfig

    tight = ConsolidationEngine._make_aggressive(
        ConsolidationConfig(), LifecycleConfig(archive_after_days=10))
    assert tight.archive_days_threshold <= 10
    loose = ConsolidationEngine._make_aggressive(
        ConsolidationConfig(), LifecycleConfig(archive_after_days=60))
    assert loose.archive_days_threshold == 30
    short = ConsolidationEngine._make_aggressive(
        ConsolidationConfig(), LifecycleConfig(archive_after_days=3))
    assert short.archive_days_threshold == 3


def test_init_does_not_write_personal_env_overrides(tmp_path, monkeypatch):
    import asyncio

    from engram import cli

    ProjectConfig(context_id="team-ctx", server="https://engram.team.example",
                  name="Team").save(tmp_path / ".engram.json")
    monkeypatch.setenv("ENGRAM_CONTEXT_ID", "my-personal-ctx")
    monkeypatch.setenv("ENGRAM_API_URL", "http://localhost:5820")

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(cli, "_client", lambda server: FakeClient())
    monkeypatch.setattr(cli, "_install_claude", lambda *a, **k: None)
    args = cli.build_parser().parse_args(["init", "--dir", str(tmp_path), "--claude"])
    asyncio.run(cli.cmd_init(args))
    saved = json.loads((tmp_path / ".engram.json").read_text())
    assert saved["context_id"] == "team-ctx"
    assert saved["server"] == "https://engram.team.example"


async def test_failed_pack_creation_leaves_no_orphan_context(v06_app, api, monkeypatch):
    from engram.server.routes import packs as packs_routes

    async def boom(*args, **kwargs):
        raise ValueError("pack too large")

    monkeypatch.setattr(packs_routes, "_run_import", boom)
    before = (await api.get("/contexts")).json()
    with pytest.raises(ValueError):
        await api.post("/contexts/from-pack", json={"pack": {
            "pack_id": "p", "name": "Playbook",
            "bullets": [{"id": "r1", "content": "Rule one"}],
        }})
    assert (await api.get("/contexts")).json() == before


async def test_linked_core_memory_leaves_room_for_bullets(v06_app, api):
    storage = v06_app.state.storage
    team = await create_context(api, "Team")
    await add_bullet(api, team, "Kickoff call happens within 48 hours of signing")
    project_id = await create_context(api, "Project", linked_context_ids=[team])
    await add_bullet(api, project_id, "Acme budget is 40000 dollars for the launch")
    for cid in (team, project_id):
        ctx = await storage.get_context(uuid.UUID(cid))
        ctx.core_memory = "Background. " * 170  # ~2000 chars, ~500 tokens each
        await storage.update_context(ctx)
    resp = await api.post(f"/contexts/{project_id}/recall", json={
        "query": "Acme budget kickoff", "token_budget": 800})
    assert resp.status_code == 200, resp.text
    assert resp.json()["bullets_included"], "core memory used the whole budget"


async def test_recall_queries_are_stored_redacted(v06_app, api):
    cid = await create_context(api, "Secrets")
    secret = "sk-proj-" + "a1B2c3D4" * 6
    resp = await api.post(f"/contexts/{cid}/recall", json={
        "query": f"export OPENAI_API_KEY={secret} then deploy"})
    assert resp.status_code == 200, resp.text
    record = await v06_app.state.storage.get_materialization(resp.json()["materialization_id"])
    assert secret not in (record.query or "")


async def test_capacity_errors_are_409_not_500(v06_app, api, monkeypatch):
    from engram.core.exceptions import CapacityExceededError

    cid = await create_context(api, "Full")

    async def full(**kwargs):
        raise CapacityExceededError(cid, 10, 10)

    monkeypatch.setattr(v06_app.state.ingestion, "commit", full)
    monkeypatch.setattr(v06_app.state.ingestion, "commit_with_activity", full)
    resp = await api.post(f"/contexts/{cid}/commit", json={
        "content": "something new", "agent_id": "a"})
    assert resp.status_code == 409
    assert resp.json()["code"] == "capacity_exceeded"


def test_flush_backs_off_after_server_failures(tmp_path, project, monkeypatch):
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [_line("user", "x" * 300)])
    request = httpx.Request("POST", "http://x/commit")
    calls = []

    def failing(*args):
        calls.append(1)
        raise httpx.HTTPStatusError(
            "full", request=request, response=httpx.Response(409, request=request))

    monkeypatch.setattr(claude_code, "commit", failing)
    payload = {"cwd": str(tmp_path), "session_id": "backoff",
               "transcript_path": str(transcript)}
    with pytest.raises(httpx.HTTPStatusError):
        claude_code.flush(payload, project, min_chars=1)
    # The next Stop within the backoff window does not hit the server again.
    assert claude_code.flush(payload, project, min_chars=1) == 0
    assert len(calls) == 1
    state = claude_code.load_state("backoff")
    assert state["failures"] == 1 and state["offset"] == 0

    # After the window passes, a success clears the backoff.
    claude_code.update_state("backoff", lambda s: s.update(retry_at=0))
    monkeypatch.setattr(claude_code, "commit", lambda *a: {})
    assert claude_code.flush(payload, project, min_chars=1) == 300
    state = claude_code.load_state("backoff")
    assert state["failures"] == 0 and state["offset"] == 1


def test_prompt_recall_query_is_redacted(tmp_path, project, monkeypatch):
    seen = []
    monkeypatch.setattr(claude_code, "recall", lambda proj, q, b: seen.append(q) or None)
    secret = "sk-proj-" + "Zz9" * 16
    run_hook("user-prompt-submit", {"cwd": str(tmp_path), "session_id": "r",
                                    "prompt": f"use OPENAI_API_KEY={secret} for the deploy"})
    assert seen and secret not in seen[0]


# ---------------------------------------------------------------------------
# Second review round
# ---------------------------------------------------------------------------


def test_multi_chunk_flush_does_not_resend_committed_chunks(tmp_path, project, monkeypatch):
    transcript = tmp_path / "t.jsonl"
    big = claude_code.MAX_MESSAGE_CHARS - 100
    write_transcript(transcript, [_line("user", f"m{i} " + "x" * big) for i in range(12)])
    request = httpx.Request("POST", "http://x/commit")
    sent, fail_once = [], [True]

    def commit(proj, content, *rest):
        first = content.split("User: ", 1)[1][:3].strip()
        if first != "m0" and fail_once[0]:
            fail_once[0] = False
            raise httpx.HTTPStatusError(
                "down", request=request, response=httpx.Response(500, request=request))
        sent.append(first)
        return {}

    monkeypatch.setattr(claude_code, "commit", commit)
    payload = {"cwd": str(tmp_path), "session_id": "chunks", "transcript_path": str(transcript)}
    with pytest.raises(httpx.HTTPStatusError):
        claude_code.flush(payload, project, min_chars=1)
    assert sent == ["m0"]
    claude_code.update_state("chunks", lambda s: s.update(retry_at=0))
    claude_code.flush(payload, project, min_chars=1)
    assert sent.count("m0") == 1 and len(sent) >= 3
    assert claude_code.load_state("chunks")["offset"] == 12


def test_transcript_edge_cases(tmp_path):
    path = tmp_path / "t.jsonl"
    # U+2028 inside a message must not split the JSON line.
    write_transcript(path, [
        _line("user", "before after, long enough to keep"),
        _line("user", "summary of earlier conversation", isCompactSummary=True),
        _line("assistant", "a real reply"),
    ])
    turns, offset, _ = claude_code.read_transcript(path)
    assert [t for _, t in turns] == ["before after, long enough to keep", "a real reply"]
    assert offset == 3
    # A transcript that shrank (rewritten) is read from the start again.
    assert len(claude_code.read_transcript(path, offset=50)[0]) == 2


def test_resumed_session_skips_history_already_in_the_transcript(
    tmp_path, project, monkeypatch,
):
    transcript = tmp_path / "t.jsonl"
    write_transcript(transcript, [_line("user", "old history " * 30)])
    monkeypatch.setattr(claude_code, "recall", lambda *a: None)
    run_hook("session-start", {"cwd": str(tmp_path), "session_id": "resumed",
                               "source": "resume", "transcript_path": str(transcript)})
    assert claude_code.load_state("resumed")["offset"] == 1


def test_hook_survives_unwritable_state_dir(tmp_path, project, monkeypatch):
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the cache dir should be")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocker))
    assert claude_code.handle_hook("stop", json.dumps({"cwd": str(tmp_path)})) == 0


def test_install_leaves_unrelated_hooks_and_moves_between_modes(tmp_path):
    from engram import cli

    settings = tmp_path / ".claude" / "settings.json"
    settings.parent.mkdir()
    other = {"type": "command", "command": "cd ~/Code/engram-site && husky hook run"}
    settings.write_text(json.dumps({"hooks": {"Stop": [{"hooks": [other]}]}}))
    project_config = ProjectConfig(context_id="ctx-1")
    cli._install_claude(tmp_path, project_config, portable=True)
    stop = json.loads(settings.read_text())["hooks"]["Stop"]
    commands = [h["command"] for g in stop for h in g["hooks"]]
    assert other["command"] in commands and "engram hook stop" in commands

    cli._install_claude(tmp_path, project_config, portable=False)
    shared = json.loads(settings.read_text())["hooks"]
    assert [h["command"] for g in shared["Stop"] for h in g["hooks"]] == [other["command"]]
    assert "SessionStart" not in shared
    local = json.loads((tmp_path / ".claude" / "settings.local.json").read_text())
    assert len(local["hooks"]["Stop"]) == 1

    settings.write_text(json.dumps({"hooks": []}))
    with pytest.raises(ValueError, match="unexpected shape"):
        claude_code.install_hooks(settings)


def test_cli_dispatch_and_pack_guards(tmp_path, monkeypatch, capsys):
    from engram import cli

    served = []
    monkeypatch.setattr("engram.server.app.main", lambda: served.append(1))
    cli.main([])
    cli.main(["serve"])
    assert served == [1, 1]
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert "engram 0.6.0" in capsys.readouterr().out
    assert served == [1, 1]  # a flag never starts the server

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENGRAM_CONTEXT_ID", raising=False)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert cli._markdown_pack_id(tmp_path / "a" / "playbook.md") == "md:a_playbook"
    assert cli._markdown_pack_id(tmp_path / "b" / "playbook.md") == "md:b_playbook"

    pack = tmp_path / "p.json"
    pack.write_text("{}")
    with pytest.raises(SystemExit):
        cli.main(["pack", "import", str(pack), "--new", "--dry-run"])
    assert "--dry-run cannot be combined with --new" in capsys.readouterr().err


async def test_memory_session_flush_keeps_turns_added_during_commit():
    import asyncio

    from engram.sdk.auto import MemorySession

    sent = []

    class SlowClient:
        async def commit(self, context_id, **kwargs):
            await asyncio.sleep(0.01)
            sent.append(kwargs["content"])
            return {"ok": True}

    session = MemorySession(SlowClient(), "ctx", min_chars=1)
    session.add("user", "turn one")
    task = asyncio.create_task(session.flush())
    await asyncio.sleep(0)
    session.add("user", "turn two")
    await task
    await session.flush()
    assert len(sent) == 2 and "turn one" in sent[0] and "turn two" in sent[1]
    assert "turn one" not in sent[1]


@pytest.mark.parametrize("text", [
    "STRIPE=sk_live_" + "a1B2" * 6,
    "glpat-" + "x9" * 12,
    "hf_" + "aB3" * 12,
    "Authorization: Basic dXNlcjpwYXNzd29yZDEyMw==",
    "DB_PASS=hunter22",
    "ENCRYPTION_KEY=9f8a7b6c5d4e3f2a1b0c",
])
def test_redaction_second_round_catches(text):
    assert REDACTED in redact_secrets(text)


def test_redaction_second_round_precision():
    assert redact_secrets('password = "correct horse battery staple"') == (
        f'password = "{REDACTED}"')
    assert redact_secrets("curl -u admin:hunter2 https://x") == (
        f"curl -u admin:{REDACTED} https://x")
    for text in (
        "token = data['access_token']", "auth: required for this endpoint",
        '"token_budget": 4000', "sort_key=created_at_desc_123456",
        'api_key = os.environ["OPENAI_API_KEY"]', "TOKEN=${GITHUB_TOKEN}",
        "password_file=/etc/secrets/pw",
    ):
        assert redact_secrets(text) == text
    import time

    start = time.perf_counter()
    redact_secrets("-----BEGIN PRIVATE KEY-----\n" * 5000)
    assert time.perf_counter() - start < 1.0


async def test_dead_links_do_not_block_link_updates(v06_app, api):
    team = await create_context(api, "Team")
    other = await create_context(api, "Other")
    mine = await create_context(api, "Mine", linked_context_ids=[team])
    await v06_app.state.storage.purge_context(team)
    resp = await api.patch(f"/contexts/{mine}", json={"linked_context_ids": [team, other]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["sharing"]["linked_context_ids"] == [other]
    missing = str(uuid.uuid4())
    resp = await api.patch(f"/contexts/{mine}", json={"linked_context_ids": [missing]})
    assert resp.status_code == 422


def test_mcp_error_text_prefers_server_detail():
    request = httpx.Request("POST", "http://x")
    response = httpx.Response(403, request=request, json={"detail": "maintained by alice"})
    exc = httpx.HTTPStatusError("Client error", request=request, response=response)
    assert mcp_server._error_text(exc) == "403: maintained by alice"
    assert mcp_server._error_text(ValueError("plain")) == "plain"


def test_background_flush_job_is_passed_as_an_argument_not_a_file(tmp_path, project, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    launched: list[list[str]] = []
    monkeypatch.setattr(claude_code.subprocess, "Popen",
                        lambda argv, **kw: launched.append(argv))
    claude_code.spawn_flush(
        {"session_id": "s1", "transcript_path": "/t.jsonl", "cwd": str(tmp_path),
         "prompt": "my password is hunter2"}, 250,
    )
    job = json.loads(launched[0][-1])
    assert job == {"session_id": "s1", "transcript_path": "/t.jsonl",
                   "cwd": str(tmp_path), "min_chars": 250}
    assert not list(claude_code.state_dir().glob("pending-*"))

    seen: list[tuple] = []
    monkeypatch.setattr(claude_code, "_project_for", lambda payload: project)
    monkeypatch.setattr(claude_code, "flush",
                        lambda payload, proj, min_chars: seen.append((payload, min_chars)) or 0)
    claude_code.run_background_flush(launched[0][-1])
    assert seen == [({"session_id": "s1", "transcript_path": "/t.jsonl",
                      "cwd": str(tmp_path)}, 250)]
