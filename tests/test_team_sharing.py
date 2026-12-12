"""v0.6 team sharing: linked contexts, maintainers, and shared recall."""

from __future__ import annotations

import uuid

from conftest import add_bullet, create_context

ALICE = {"X-Engram-Actor": "alice"}
BOB = {"X-Engram-Actor": "bob"}


async def test_maintained_context_rejects_writes_from_others(api):
    playbook = await create_context(api, "Agency Playbook", actor="alice", maintainers=["alice"])

    denied = await api.post(f"/contexts/{playbook}/bullets", json={"content": "x"})
    assert denied.status_code == 403
    assert "alice" in denied.json()["detail"]
    denied = await api.post(f"/contexts/{playbook}/bullets", headers=BOB, json={"content": "x"})
    assert denied.status_code == 403
    for path, body in [
        ("commit", {"agent_id": "a", "content": "hello"}),
        ("decisions", {"decision": "d", "rationale": "r", "agent_id": "a"}),
        ("invalidate", {"bullet_ids": [], "reason": "r"}),
        ("consolidate", {}),
        ("import-markdown", {"markdown": "- one"}),
    ]:
        resp = await api.post(f"/contexts/{playbook}/{path}", headers=BOB, json=body)
        assert resp.status_code == 403, (path, resp.text)

    ok = await api.post(
        f"/contexts/{playbook}/bullets", headers=ALICE,
        json={"content": "Onboard every client with a kickoff call within 48 hours."},
    )
    assert ok.status_code == 201
    # Reading is never restricted.
    assert (await api.get(f"/contexts/{playbook}/bullets")).status_code == 200


async def test_unmaintained_contexts_stay_open(api):
    ctx = await create_context(api, "Open")
    await add_bullet(api, ctx, "anyone can write here")


async def test_patch_sharing_rules(api):
    playbook = await create_context(api, "Playbook", maintainers=["alice"])
    project = await create_context(api, "Project")

    # Only maintainers may change a maintained context.
    resp = await api.patch(f"/contexts/{playbook}", headers=BOB, json={"maintainers": ["bob"]})
    assert resp.status_code == 403
    # Maintainers cannot lock themselves out.
    resp = await api.patch(f"/contexts/{playbook}", headers=ALICE, json={"maintainers": ["bob"]})
    assert resp.status_code == 422
    resp = await api.patch(
        f"/contexts/{playbook}", headers=ALICE, json={"maintainers": ["alice", "bob"]},
    )
    assert resp.status_code == 200
    assert resp.json()["sharing"]["maintainers"] == ["alice", "bob"]

    # Links: must exist, not self; duplicates collapse; anyone may link to a
    # maintained context because links are read-only.
    resp = await api.patch(f"/contexts/{project}", json={"linked_context_ids": [project]})
    assert resp.status_code == 422
    resp = await api.patch(
        f"/contexts/{project}", json={"linked_context_ids": [str(uuid.uuid4())]},
    )
    assert resp.status_code == 422
    resp = await api.patch(
        f"/contexts/{project}", json={"linked_context_ids": [playbook, playbook.upper()]},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["sharing"]["linked_context_ids"] == [playbook]

    listed = {c["id"]: c for c in (await api.get("/contexts", params={"status": "all"})).json()}
    assert listed[project]["sharing"]["linked_context_ids"] == [playbook]
    assert (await api.patch(f"/contexts/{uuid.uuid4()}", json={"name": "x"})).status_code == 404


async def test_create_rejects_missing_links(api):
    resp = await api.post("/contexts", json={
        "name": "bad", "intent": {"objective": "o"}, "linked_context_ids": ["nope"],
    })
    assert resp.status_code == 422


async def test_recall_includes_linked_team_memory(api):
    playbook = await create_context(api, "Agency Playbook", maintainers=["alice"])
    await add_bullet(api, playbook, "Brand voice is warm, plain-spoken and never uses jargon.",
                     actor="alice")
    project = await create_context(api, "Client Acme", linked_context_ids=[playbook])
    await add_bullet(api, project, "Acme wants the brand voice to feel premium.")

    resp = await api.post(
        f"/contexts/{project}/recall",
        json={"query": "what is the brand voice", "token_budget": 2000},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "[Agency Playbook] Brand voice is warm" in body["context"]
    assert "Acme wants the brand voice" in body["context"]
    assert body["materialization_id"]
    assert body["linked_contexts"] == [playbook]
    assert len(body["bullets_included"]) == 2

    resp = await api.post(
        f"/contexts/{project}/recall",
        json={"query": "brand voice", "include_linked": False},
    )
    assert "Agency Playbook" not in resp.json()["context"]

    resp = await api.post(f"/contexts/{project}/materialize", json={"query": "brand voice"})
    assert resp.json()["linked_contexts"] == [playbook]


async def test_linked_core_memory_is_recalled(api, v06_app):
    playbook = await create_context(api, "Playbook")
    await v06_app.state.storage.update_core_memory(playbook, "We are a boutique agency.")
    project = await create_context(api, "Project", linked_context_ids=[playbook])
    text = (await api.post(f"/contexts/{project}/recall", json={"query": "who are we"})).json()
    assert "[Playbook] We are a boutique agency." in text["context"]


async def test_member_feedback_never_mutates_the_shared_playbook(api, v06_app):
    playbook = await create_context(api, "Playbook", maintainers=["alice"])
    shared = await add_bullet(api, playbook, "Always confirm ad budgets in writing.",
                              actor="alice")
    project = await create_context(api, "Project", linked_context_ids=[playbook])
    own = await add_bullet(api, project, "Confirm the Acme ad budget with Dana.")

    recall = (await api.post(
        f"/contexts/{project}/recall", json={"query": "confirm ad budget"},
    )).json()
    assert {shared, own} <= set(recall["bullets_included"])

    resp = await api.post(f"/contexts/{project}/commit", json={
        "agent_id": "bob-agent", "content": "Budget confirmed by email.",
        "materialization_id": recall["materialization_id"],
        "feedback": {"outcome": "success"},
    })
    assert resp.status_code == 200
    storage = v06_app.state.storage
    assert (await storage.get_bullet(own)).hit_count == 1
    assert (await storage.get_bullet(shared)).hit_count == 0


async def test_links_are_one_level_and_missing_links_are_skipped(api, v06_app):
    a = await create_context(api, "A")
    b = await create_context(api, "B", linked_context_ids=[a])
    c = await create_context(api, "C", linked_context_ids=[b])
    await add_bullet(api, a, "alpha fact from A")
    await add_bullet(api, b, "beta fact from B")
    # Cycle: A links back to C. Recall must terminate and stay one level deep.
    assert (await api.patch(f"/contexts/{a}", json={"linked_context_ids": [c]})).status_code == 200
    text = (await api.post(f"/contexts/{c}/recall", json={"query": "fact"})).json()["context"]
    assert "beta fact from B" in text
    assert "alpha fact from A" not in text

    await v06_app.state.storage.purge_context(b)
    resp = await api.post(f"/contexts/{c}/recall", json={"query": "fact"})
    assert resp.status_code == 200
    assert resp.json()["linked_contexts"] == []


async def test_commits_do_not_copy_linked_team_memory(api, v06_app):
    playbook = await create_context(api, "Playbook")
    await add_bullet(api, playbook, "Book a kickoff call within 48 hours.")
    project = await create_context(api, "Acme", linked_context_ids=[playbook])
    resp = await api.post(f"/contexts/{project}/commit", json={
        "agent_id": "a",
        "content": "- Book a kickoff call within 48 hours.\n- Acme's ad budget is $40,000.",
    })
    assert resp.status_code == 200, resp.text
    contents = [b.content for b in await v06_app.state.storage.list_bullets(project)]
    assert contents == ["Acme's ad budget is $40,000."]


async def test_paraphrased_team_rules_are_judged_and_deviations_kept(api, v06_app):
    import json as _json

    llm = v06_app.state.fake_llm
    original = llm.complete
    judged = []

    async def complete(prompt="", *args, **kwargs):
        if "Shared team rules" in prompt:
            judged.append(prompt)
            insight = prompt.split("New insight:", 1)[1].split("\n", 1)[0]
            restates = "Acme does not" not in insight
            return _json.dumps({"restates": restates})
        return await original(prompt, *args, **kwargs)

    llm.complete = complete
    playbook = await create_context(api, "Playbook")
    await add_bullet(api, playbook, "Launch every campaign with exactly three creative variants.")
    project = await create_context(api, "Acme", linked_context_ids=[playbook])
    await api.post(f"/contexts/{project}/commit", json={"agent_id": "a", "content": (
        "- Agency standard: launch each campaign with exactly three creative variants.\n"
        "- Acme does not launch with three creative variants; it launches with one.\n"
    )})
    contents = [b.content for b in await v06_app.state.storage.list_bullets(project)]
    assert contents == ["Acme does not launch with three creative variants; it launches with one."]
    assert len(judged) == 2


async def test_rule_plus_exception_is_not_dropped_on_similarity_alone(api, v06_app):
    # A team rule with a short client-specific clause is very similar to the
    # rule by embedding; it must reach the judge and be kept, not auto-dropped.
    import json as _json

    llm = v06_app.state.fake_llm
    original = llm.complete

    async def complete(prompt="", *args, **kwargs):
        if "Shared team rules" in prompt:
            insight = prompt.split("New insight:", 1)[1].split("\n", 1)[0]
            return _json.dumps({"restates": "except" not in insight})
        return await original(prompt, *args, **kwargs)

    llm.complete = complete
    playbook = await create_context(api, "Playbook")
    await add_bullet(api, playbook, "Refunds are allowed within 30 days of purchase")
    project = await create_context(api, "Acme", linked_context_ids=[playbook])
    await api.post(f"/contexts/{project}/commit", json={"agent_id": "a", "content": (
        "- Refunds are allowed within 30 days of purchase except Acme\n"
    )})
    contents = [b.content for b in await v06_app.state.storage.list_bullets(project)]
    assert contents == ["Refunds are allowed within 30 days of purchase except Acme"]


async def test_legacy_concepts_survive_linking_a_team_context(api, v06_app):
    from engram.core.models import ConceptNode, ConceptType

    storage = v06_app.state.storage
    team = await create_context(api, "Team")
    await add_bullet(api, team, "Kickoff call happens within 48 hours of signing")
    old = await create_context(api, "Old project", linked_context_ids=[team])
    await storage.add_concept(uuid.UUID(old), ConceptNode(
        type=ConceptType.FACT, content="Legacy fact: the client prefers weekly calls"))
    resp = await api.post(f"/contexts/{old}/recall", json={"query": "calls kickoff"})
    assert resp.status_code == 200, resp.text
    text = resp.json()["context"]
    assert "Legacy fact: the client prefers weekly calls" in text
    assert "Kickoff call happens within 48 hours" in text


async def test_rollback_marker_lookup_uses_storage_query(api, v06_app):
    storage = v06_app.state.storage
    ctx = await create_context(api, "Rollback")
    await add_bullet(api, ctx, "A fact that will be rolled back")
    batches = await storage.list_delta_batches(ctx)
    assert not await storage.delta_batch_trigger_exists(ctx, f"rollback:{batches[0].id}")
    resp = await api.post(f"/contexts/{ctx}/deltas/{batches[0].id}/rollback")
    assert resp.status_code == 200, resp.text
    assert await storage.delta_batch_trigger_exists(ctx, f"rollback:{batches[0].id}")
    # The generic fallback for custom backends agrees.
    from engram.storage.base import StorageBackend

    assert await StorageBackend.delta_batch_trigger_exists(
        storage, ctx, f"rollback:{batches[0].id}")
