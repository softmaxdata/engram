"""v0.6 storage columns (sharing, origin, last_consolidation) on both backends,
plus the team-pack flow end to end against each backend."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import httpx
import pytest
from conftest import FakeLLM

from engram.core.config import Settings
from engram.core.models import Bullet, Context, IntentAnchor, SharingConfig
from engram.server import app as app_module
from engram.storage.postgres import PostgresBackend
from engram.storage.sqlite import SQLiteBackend


@pytest.fixture(params=["sqlite", "postgres"])
async def backend_factory(request, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "engram.core.config.get_settings", lambda: Settings(_env_file=None, auth_enabled=False)
    )
    if request.param == "sqlite":
        yield lambda: SQLiteBackend(str(tmp_path / "v06.db"))
        return
    admin_dsn = os.environ.get("ENGRAM_TEST_POSTGRES_DSN")
    if not admin_dsn:
        pytest.skip("requires disposable PostgreSQL admin DSN")
    admin = await asyncpg.connect(admin_dsn)
    database = "engram_v06_" + uuid.uuid4().hex
    dsn = urlunsplit(urlsplit(admin_dsn)._replace(path="/" + database))
    try:
        await admin.execute(f'CREATE DATABASE "{database}"')
        yield lambda: PostgresBackend(dsn)
    finally:
        await admin.execute(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)')
        await admin.close()


async def test_v06_columns_round_trip_and_survive_restart(backend_factory):
    storage = backend_factory()
    await storage.initialize()
    try:
        shared = await storage.create_context(Context(
            name="Playbook", intent=IntentAnchor(objective="o"),
            sharing=SharingConfig(maintainers=["alice"]),
        ))
        ctx = await storage.create_context(Context(
            name="Project", intent=IntentAnchor(objective="o"),
            sharing=SharingConfig(linked_context_ids=[str(shared.id)]),
        ))
        bullet = await storage.add_bullet(str(ctx.id), Bullet(
            context_id=str(ctx.id), content="from a pack", origin="pack-1:b1",
        ))
        when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        await storage.mark_consolidated(str(ctx.id), when)
        assert await storage.count_activities(str(ctx.id)) == 0
    finally:
        await storage.close()

    storage = backend_factory()  # re-open: migrations are idempotent
    await storage.initialize()
    try:
        loaded = await storage.get_context(ctx.id)
        assert loaded.sharing.linked_context_ids == [str(shared.id)]
        assert loaded.last_consolidation == when
        assert (await storage.get_context(shared.id)).sharing.maintainers == ["alice"]
        assert (await storage.get_bullet(bullet.id)).origin == "pack-1:b1"
        listed = {c.id: c for c in await storage.list_contexts()}
        assert listed[ctx.id].sharing.linked_context_ids == [str(shared.id)]

        loaded.sharing = SharingConfig(linked_context_ids=[], maintainers=["bob"])
        await storage.update_context(loaded)
        assert (await storage.get_context(ctx.id)).sharing.maintainers == ["bob"]
    finally:
        await storage.close()


async def test_team_pack_flow_end_to_end(backend_factory, monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(app_module, "_create_storage", backend_factory)
    monkeypatch.setattr(app_module, "_create_llm", lambda: llm)
    settings = Settings(_env_file=None, mcp_http=False)
    monkeypatch.setattr(app_module, "get_settings", lambda: settings)
    app = app_module.create_app()
    alice = {"X-Engram-Actor": "alice"}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ) as api:
            playbook = (await api.post("/contexts", headers=alice, json={
                "name": "Playbook", "intent": {"objective": "o"}, "maintainers": ["alice"],
            })).json()["id"]
            imported = (await api.post(
                f"/contexts/{playbook}/import-markdown", headers=alice,
                json={"markdown": "## Brand\n- Clarity beats cleverness.\n- Be warm.\n"},
            )).json()
            assert imported["added"] == 2
            member = (await api.post("/contexts", json={
                "name": "Member", "intent": {"objective": "o"},
            })).json()["id"]
            pack = (await api.get(f"/contexts/{playbook}/export")).json()
            first = (await api.post(f"/contexts/{member}/import", json={"pack": pack})).json()
            again = (await api.post(f"/contexts/{member}/import", json={"pack": pack})).json()
            assert (first["added"], again["unchanged"]) == (2, 2)
            assert (await api.patch(
                f"/contexts/{member}", json={"linked_context_ids": [playbook]},
            )).status_code == 200
            recall = (await api.post(
                f"/contexts/{member}/recall", json={"query": "clarity brand"},
            )).json()
            assert "[Playbook] Clarity beats cleverness." in recall["context"]
            denied = await api.post(f"/contexts/{playbook}/bullets", json={"content": "x"})
            assert denied.status_code == 403
            rolled = await api.post(
                f"/contexts/{member}/deltas/{first['delta_batch_id']}/rollback",
            )
            assert rolled.status_code == 200
            again = await api.post(
                f"/contexts/{member}/deltas/{first['delta_batch_id']}/rollback",
            )
            assert again.status_code == 200
            health = (await api.get(f"/contexts/{member}/health")).json()
            assert health["active_bullets"] == 0
