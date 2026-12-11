"""v0.6 memory packs: export, idempotent import/pull, prune, rollback, Markdown."""

from __future__ import annotations

from conftest import add_bullet, create_context

from engram.core.models import BulletType
from engram.core.packs import markdown_to_pack

PLAYBOOK_MD = """---
owner: ops
---
# Agency Playbook

Intro paragraph about how we work
with clients.

## Brand philosophy
- Clarity beats cleverness.
- **Never** promise guaranteed ROAS.

## Client onboarding steps
1. Send the welcome packet.
2. Book a kickoff call:
   - confirm budget
   - confirm KPIs
3. [decision] Use the shared Slack channel for all client comms.

```
code blocks are ignored
```

## Pitfalls
- Launching ads before tracking is verified.
"""


def test_markdown_to_pack_structure_and_types():
    pack = markdown_to_pack(PLAYBOOK_MD, pack_id="md:playbook")
    assert pack.name == "Agency Playbook"
    by_content = {b.content: b for b in pack.bullets}
    assert by_content["Intro paragraph about how we work with clients."].section == "general"
    assert by_content["Clarity beats cleverness."].bullet_type == BulletType.PRINCIPLE
    assert by_content["Clarity beats cleverness."].section == "brand_philosophy"
    # Explicit warning lead overrides the section hint.
    assert by_content["Never promise guaranteed ROAS."].bullet_type == BulletType.WARNING
    nested = by_content["Book a kickoff call: confirm budget; confirm KPIs"]
    assert nested.bullet_type == BulletType.PROCEDURE
    tagged = by_content["Use the shared Slack channel for all client comms."]
    assert tagged.bullet_type == BulletType.DECISION
    pitfall = by_content["Launching ads before tracking is verified."]
    assert pitfall.bullet_type == BulletType.WARNING
    assert not any("code blocks" in b.content or "owner: ops" in b.content for b in pack.bullets)
    # Ids are content hashes: stable across parses, unique within the pack.
    again = markdown_to_pack(PLAYBOOK_MD, pack_id="md:playbook")
    assert [b.id for b in again.bullets] == [b.id for b in pack.bullets]
    assert len({b.id for b in pack.bullets}) == len(pack.bullets)


async def test_export_import_pull_prune_and_rollback(api, v06_app):
    source = await create_context(api, "Team Playbook")
    keep = await add_bullet(api, source, "Kickoff calls happen within 48 hours.",
                            bullet_type="procedure", section="onboarding")
    drop = await add_bullet(api, source, "Use the old reporting template.")
    await v06_app.state.storage.update_core_memory(source, "Boutique performance agency.")

    pack = (await api.get(f"/contexts/{source}/export")).json()
    assert pack["format"] == "engram-pack"
    assert pack["pack_id"] == source
    assert {b["id"] for b in pack["bullets"]} == {keep, drop}
    assert "embedding" not in pack["bullets"][0]

    member = await create_context(api, "Member")
    await add_bullet(api, member, "My own local note.")
    dry = (await api.post(f"/contexts/{member}/import",
                          json={"pack": pack, "dry_run": True})).json()
    assert (dry["added"], dry["dry_run"], dry["delta_batch_id"]) == (2, True, None)

    first = (await api.post(f"/contexts/{member}/import",
                            json={"pack": pack, "import_core_memory": True})).json()
    assert (first["added"], first["updated"], first["removed"]) == (2, 0, 0)
    storage = v06_app.state.storage
    imported = {b.origin: b for b in await storage.list_bullets(member) if b.origin}
    assert set(imported) == {f"{source}:{keep}", f"{source}:{drop}"}
    assert imported[f"{source}:{keep}"].bullet_type == BulletType.PROCEDURE
    assert imported[f"{source}:{keep}"].embedding is not None
    ctx = await storage.get_context(__import__("uuid").UUID(member))
    assert ctx.core_memory == "Boutique performance agency."

    # Re-import of an unchanged pack is a no-op.
    again = (await api.post(f"/contexts/{member}/import", json={"pack": pack})).json()
    assert (again["added"], again["updated"], again["removed"], again["unchanged"]) == (0, 0, 0, 2)
    assert again["delta_batch_id"] is None

    # Local usage stats survive an upstream edit.
    local = imported[f"{source}:{keep}"]
    local.hit_count = 7
    await storage.update_bullet(local)
    await api.post(f"/contexts/{source}/invalidate", json={"bullet_ids": [drop], "reason": "old"})
    edited = (await api.get(f"/contexts/{source}/export")).json()
    edited["bullets"][0]["content"] = "Kickoff calls happen within 24 hours."
    pulled = (await api.post(f"/contexts/{member}/import", json={"pack": edited})).json()
    assert (pulled["added"], pulled["updated"], pulled["removed"]) == (0, 1, 1)
    refreshed = await storage.get_bullet(local.id)
    assert refreshed.content == "Kickoff calls happen within 24 hours."
    assert refreshed.hit_count == 7
    contents = {b.content for b in await storage.list_bullets(member)}
    assert "Use the old reporting template." not in contents
    assert "My own local note." in contents  # local memory is never pruned

    # The pull is one auditable batch that rolls back cleanly.
    rolled = await api.post(f"/contexts/{member}/deltas/{pulled['delta_batch_id']}/rollback")
    assert rolled.status_code == 200
    contents = {b.content for b in await storage.list_bullets(member)}
    assert "Kickoff calls happen within 48 hours." in contents
    assert "Use the old reporting template." in contents


async def test_import_own_pack_and_no_prune(api):
    ctx = await create_context(api, "Self")
    await add_bullet(api, ctx, "fact one")
    pack = (await api.get(f"/contexts/{ctx}/export")).json()
    assert (await api.post(f"/contexts/{ctx}/import", json={"pack": pack})).status_code == 422

    other = await create_context(api, "Other")
    await api.post(f"/contexts/{other}/import", json={"pack": pack})
    pack["bullets"] = []
    kept = (await api.post(f"/contexts/{other}/import",
                           json={"pack": pack, "prune": False})).json()
    assert kept["removed"] == 0
    pruned = (await api.post(f"/contexts/{other}/import", json={"pack": pack})).json()
    assert pruned["removed"] == 1


async def test_export_filters(api):
    ctx = await create_context(api, "Filters")
    await add_bullet(api, ctx, "a principle", bullet_type="principle", section="brand")
    await add_bullet(api, ctx, "a fact", section="misc")
    pack = (await api.get(f"/contexts/{ctx}/export",
                          params={"bullet_types": ["principle"]})).json()
    assert [b["content"] for b in pack["bullets"]] == ["a principle"]
    pack = (await api.get(f"/contexts/{ctx}/export", params={"sections": ["misc"]})).json()
    assert [b["content"] for b in pack["bullets"]] == ["a fact"]


async def test_import_markdown_route_syncs_edits(api, v06_app):
    ctx = await create_context(api, "Docs")
    first = (await api.post(f"/contexts/{ctx}/import-markdown", json={
        "markdown": PLAYBOOK_MD, "pack_id": "md:playbook",
    })).json()
    assert first["added"] >= 7
    edited = PLAYBOOK_MD.replace("- Launching ads before tracking is verified.\n", "")
    edited += "\n## Reporting\n- Send weekly reports on Mondays.\n"
    second = (await api.post(f"/contexts/{ctx}/import-markdown", json={
        "markdown": edited, "pack_id": "md:playbook",
    })).json()
    assert (second["added"], second["removed"], second["updated"]) == (1, 1, 0)
    empty = await api.post(f"/contexts/{ctx}/import-markdown", json={"markdown": "  "})
    assert empty.status_code == 422


async def test_create_context_from_pack(api):
    source = await create_context(api, "Source")
    await add_bullet(api, source, "shared knowledge")
    pack = (await api.get(f"/contexts/{source}/export")).json()
    created = await api.post("/contexts/from-pack", json={
        "pack": pack, "name": "Copy", "maintainers": ["alice"],
    })
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["context"]["name"] == "Copy"
    assert body["context"]["sharing"]["maintainers"] == ["alice"]
    assert body["import"]["added"] == 1


async def test_prune_is_scoped_to_the_exact_pack_id(api, v06_app):
    ctx = await create_context(api, "Nested ids")
    brand = (await api.post(f"/contexts/{ctx}/import-markdown", json={
        "markdown": "- brand rule one\n- brand rule two", "pack_id": "md:team:brand",
    })).json()
    team = (await api.post(f"/contexts/{ctx}/import-markdown", json={
        "markdown": "- team rule", "pack_id": "md:team",
    })).json()
    assert (brand["added"], team["added"], team["removed"]) == (2, 1, 0)
    assert len(await v06_app.state.storage.list_bullets(ctx)) == 3


async def test_concurrent_imports_of_one_pack_do_not_duplicate(api, v06_app):
    import asyncio

    source = await create_context(api, "Source")
    for i in range(3):
        await add_bullet(api, source, f"shared rule {i}")
    pack = (await api.get(f"/contexts/{source}/export")).json()
    target = await create_context(api, "Target")
    results = await asyncio.gather(*[
        api.post(f"/contexts/{target}/import", json={"pack": pack}) for _ in range(3)
    ])
    assert all(r.status_code == 200 for r in results)
    assert sum(r.json()["added"] for r in results) == 3
    assert len(await v06_app.state.storage.list_bullets(target)) == 3


def test_markdown_rules_and_tables_do_not_become_junk():
    pack = markdown_to_pack(
        "# Guide\n\n## Steps\n- First step\n\n---\n\n"
        "| Channel | Owner |\n|---|:--:|\n| Search | Dana |\n| Social | Lee |\n\n***\n",
        pack_id="md:guide",
    )
    contents = [b.content for b in pack.bullets]
    assert contents == ["First step", "Channel: Search; Owner: Dana", "Channel: Social; Owner: Lee"]


async def test_pull_restores_archived_pack_bullets(api, v06_app):
    ctx = await create_context(api, "Docs")
    body = {"markdown": "# P\n- Rule alpha stays\n- Rule beta stays\n", "pack_id": "md:p"}
    assert (await api.post(f"/contexts/{ctx}/import-markdown", json=body)).json()["added"] == 2
    storage = v06_app.state.storage
    victim = (await storage.list_bullets(ctx))[0]
    resp = await api.post(f"/contexts/{ctx}/bullets/{victim.id}/archive", json={})
    assert resp.status_code == 200, resp.text
    assert (await storage.get_bullet(victim.id)).is_archived
    again = (await api.post(f"/contexts/{ctx}/import-markdown", json=body)).json()
    assert (again["added"], again["updated"], again["unchanged"]) == (0, 1, 1)
    restored = await storage.get_bullet(victim.id)
    assert not restored.is_archived and restored.content == victim.content


async def test_consolidation_keeps_pack_bullets_so_pulls_stay_stable(api, v06_app):
    ctx = await create_context(api, "Docs")
    body = {"markdown": "# P\n- Book a kickoff call within 48 hours\n", "pack_id": "md:p"}
    await api.post(f"/contexts/{ctx}/import-markdown", json=body)
    # A local near-duplicate with higher salience would otherwise win the merge.
    await add_bullet(api, ctx, "Book a kickoff call within 48 hours", salience=0.99)
    assert (await api.post(f"/contexts/{ctx}/consolidate", json={})).status_code == 200
    active = await v06_app.state.storage.list_bullets(ctx)
    assert [bool(b.origin) for b in active] == [True]
    again = (await api.post(f"/contexts/{ctx}/import-markdown", json=body)).json()
    assert (again["added"], again["updated"]) == (0, 0)


def test_markdown_parsing_is_linear_on_hostile_input():
    import time

    hostile = "\n".join([
        "# " + " " * 20000 + "x #",
        "* " + "  " * 20000,
        "[" * 5000 + "](" * 5000,
        "**" * 10000,
        "- " + "[a](" * 5000,
    ])
    start = time.perf_counter()
    markdown_to_pack(hostile, pack_id="md:hostile")
    assert time.perf_counter() - start < 2.0


def test_markdown_inline_and_structure_still_parse():
    pack = markdown_to_pack(
        "# Title ##\n\n## Steps ##\n1) First **bold** step with `code`\n"
        "  - see [docs](https://example.com/x)\n+ Plus item\n\n_ _ _\n\n#NotAHeading\n",
        pack_id="md:x",
    )
    assert pack.name == "Title"
    contents = [b.content for b in pack.bullets]
    assert contents == [
        "First bold step with code: see docs (https://example.com/x)",
        "Plus item", "#NotAHeading",
    ]
    assert {b.section for b in pack.bullets} == {"steps"}
