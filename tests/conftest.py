"""Shared fixtures for the v0.6 team-sharing and automatic-memory tests."""

from __future__ import annotations

import hashlib
import json
import re

import httpx
import pytest

from engram.core.config import Settings
from engram.server import app as app_module
from engram.storage.sqlite import SQLiteBackend


class FakeLLM:
    """Deterministic, offline LLM.

    embed: bag-of-words vector, so texts sharing words are similar.
    complete: a Reflector that turns each "- " line (or the first sentence) of
    the raw input into one fact insight; never calls a provider.
    """

    DIM = 1536

    def __init__(self) -> None:
        self.completions = 0

    async def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        if not any(vector):
            vector[0] = 1.0
        return vector

    async def complete(self, prompt: str = "", *args, **kwargs) -> str:
        self.completions += 1
        raw = prompt.split("Raw input:", 1)[-1]
        lines = [line[2:].strip() for line in raw.splitlines() if line.startswith("- ")]
        if not lines:
            first = raw.strip().split("\n")[0][:200]
            lines = [first] if first else []
        return json.dumps({
            "new_insights": [
                {"content": line, "insight_type": "fact", "suggested_section": "general",
                 "novelty": 0.6}
                for line in lines
            ],
            "confidence": 0.8,
        })


def make_app(tmp_path, monkeypatch, **settings_overrides):
    llm = FakeLLM()
    monkeypatch.setattr(
        app_module, "_create_storage",
        lambda: SQLiteBackend(str(tmp_path / "v06.db")),
    )
    monkeypatch.setattr(app_module, "_create_llm", lambda: llm)
    # The MCP HTTP session manager's task group must be exited by the task that
    # entered it; async fixtures tear down in another task, so fixtures leave
    # /mcp off and the MCP HTTP test runs the lifespan inside the test body.
    settings_overrides.setdefault("mcp_http", False)
    settings = Settings(_env_file=None, **settings_overrides)
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    monkeypatch.setattr("engram.core.config.get_settings", lambda: settings)
    app = app_module.create_app()
    app.state.fake_llm = llm
    return app


@pytest.fixture
async def v06_app(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch)
    async with app.router.lifespan_context(app):
        yield app


@pytest.fixture
async def api(v06_app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v06_app), base_url="http://test",
    ) as client:
        yield client


async def create_context(client, name="Ctx", actor=None, **extra) -> str:
    headers = {"X-Engram-Actor": actor} if actor else {}
    resp = await client.post("/contexts", headers=headers, json={
        "name": name, "intent": {"objective": f"{name} objective"}, **extra,
    })
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


async def add_bullet(client, context_id, content, actor=None, **extra) -> str:
    headers = {"X-Engram-Actor": actor} if actor else {}
    resp = await client.post(
        f"/contexts/{context_id}/bullets", headers=headers,
        json={"content": content, **extra},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["bullet_id"]
