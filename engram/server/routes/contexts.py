"""Context management API routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request

from engram.core.delta import DeltaEngine
from engram.core.models import (
    CommitRequest,
    CommitResponse,
    ConsolidateRequest,
    Context,
    ContextHealthResponse,
    ContextListItem,
    CreateContextRequest,
    CreateContextResponse,
    DeltaBatch,
    DeltaOperation,
    DeltaOpType,
    DeltaSource,
    IntentAnchor,
    InvalidateRequest,
    SharingConfig,
    UpdateContextRequest,
)
from engram.server.security import check_write, get_actor, load_context, require_write

router = APIRouter()


async def _validated_links(
    request: Request, links: list[str], self_id: str | None,
    already_linked: frozenset[str] = frozenset(),
) -> list[str]:
    """Normalize linked context ids; every new link must name another existing context.

    A link that is already stored but whose target has since been purged is
    dropped rather than rejected, so one dead link cannot block every later
    link update (clients send the whole list back).
    """
    storage = request.app.state.storage
    normalized: list[str] = []
    for raw in links:
        try:
            linked_id = str(uuid.UUID(str(raw)))
        except ValueError as exc:
            raise HTTPException(422, f"Linked context id {raw!r} is not a UUID") from exc
        if linked_id == self_id:
            raise HTTPException(422, "A context cannot link to itself")
        if await storage.get_context(uuid.UUID(linked_id)) is None:
            if linked_id in already_linked:
                continue
            raise HTTPException(422, f"Linked context {linked_id} does not exist")
        if linked_id not in normalized:
            normalized.append(linked_id)
    return normalized


def _clean_names(names: list[str]) -> list[str]:
    return list(dict.fromkeys(n.strip() for n in names if n and n.strip()))


@router.post("", response_model=CreateContextResponse, status_code=201)
async def create_context(req: CreateContextRequest, request: Request) -> CreateContextResponse:
    """Create a new context with an intent anchor."""
    storage = request.app.state.storage
    intent = IntentAnchor(
        objective=req.intent.objective,
        success_criteria=req.intent.success_criteria,
        constraints=req.intent.constraints,
    )
    context = Context(
        name=req.name,
        description=req.description,
        owner=req.owner,
        intent=intent,
        sharing=SharingConfig(
            linked_context_ids=await _validated_links(request, req.linked_context_ids, None),
            maintainers=_clean_names(req.maintainers),
        ),
    )
    created = await storage.create_context(context)
    return CreateContextResponse(
        id=created.id,
        name=created.name,
        description=created.description,
        owner=created.owner,
        intent=created.intent,
        created_at=created.created_at,
        sharing=created.sharing,
    )


@router.get("", response_model=list[ContextListItem])
async def list_contexts(
    request: Request,
    owner: str | None = None,
    status: str | None = None,
) -> list[ContextListItem]:
    """List all contexts, optionally filtered by owner or intent status."""
    storage = request.app.state.storage
    if status == "all":
        status = None
    contexts = await storage.list_contexts(owner=owner, status=status)
    items: list[ContextListItem] = []
    for ctx in contexts:
        concept_count = await storage.count_concepts(ctx.id)
        bullet_count = await storage.count_bullets(str(ctx.id))
        schema_count = len(await storage.list_schemas(str(ctx.id)))
        items.append(
            ContextListItem(
                id=ctx.id,
                name=ctx.name,
                description=ctx.description,
                owner=ctx.owner,
                status=ctx.intent.status,
                concept_count=concept_count,
                bullet_count=bullet_count,
                schema_count=schema_count,
                created_at=ctx.created_at,
                updated_at=ctx.updated_at,
                sharing=ctx.sharing,
            )
        )
    return items


@router.get("/{context_id}")
async def get_context(context_id: uuid.UUID, request: Request) -> Context:
    """Get context metadata by ID."""
    return await load_context(request, context_id)


@router.patch("/{context_id}")
async def update_context(
    context_id: uuid.UUID, req: UpdateContextRequest, request: Request,
) -> Context:
    """Update name, description, linked team contexts, or maintainers.

    Only a maintainer may change a maintained context (including its
    maintainer list). Linking to another context needs no permission on it:
    links are read-only.
    """
    storage = request.app.state.storage
    lock_manager = getattr(request.app.state, "lock_manager", None)

    # Validate links up front: the transaction handle must be the only storage
    # handle this task uses while the transaction is open.
    stored = await load_context(request, context_id)
    links = (
        await _validated_links(
            request, req.linked_context_ids, str(context_id),
            frozenset(stored.sharing.linked_context_ids),
        )
        if req.linked_context_ids is not None else None
    )

    async def apply() -> Context:
        async with storage.transaction(str(context_id)) as tx:
            ctx = await tx.get_context(context_id)
            if ctx is None:
                raise HTTPException(404, f"Context {context_id} not found")
            check_write(ctx, request)
            if req.name is not None:
                if not req.name.strip():
                    raise HTTPException(422, "Context name cannot be empty")
                ctx.name = req.name.strip()
            if req.description is not None:
                ctx.description = req.description
            if links is not None:
                ctx.sharing.linked_context_ids = links
            if req.maintainers is not None:
                maintainers = _clean_names(req.maintainers)
                actor = get_actor(request)
                if maintainers and actor not in maintainers:
                    raise HTTPException(
                        422,
                        "Include yourself (your X-Engram-Actor) in maintainers, "
                        "or you will lock yourself out of this context",
                    )
                ctx.sharing.maintainers = maintainers
            return await tx.update_context(ctx)

    if lock_manager is not None:
        async with lock_manager.acquire(str(context_id)):
            updated = await apply()
    else:
        updated = await apply()
    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus is not None:
        event_bus.emit(
            str(context_id), event_type="context_updated", agent_id=get_actor(request),
            data={"sharing": updated.sharing.model_dump()},
        )
    return updated


@router.post("/{context_id}/commit", response_model=CommitResponse)
async def commit_content(
    context_id: uuid.UUID, req: CommitRequest, request: Request
) -> CommitResponse:
    """Ingest raw content — triggers Reflector → Curator → Delta pipeline."""
    await require_write(request, context_id)

    ingestion = request.app.state.ingestion
    commit_kwargs = dict(
        context_id=context_id,
        agent_id=req.agent_id,
        content=req.content,
        content_type=req.content_type,
        session_id=req.session_id,
        feedback=req.feedback,
        materialization_id=req.materialization_id,
        source_model=req.source_model,
    )
    if hasattr(ingestion, "commit_with_activity"):
        batch, activity_id = await ingestion.commit_with_activity(**commit_kwargs)
    else:  # third-party ingestion engines implementing the original API
        batch = await ingestion.commit(**commit_kwargs)
        activities = await request.app.state.storage.list_activities(context_id, limit=1)
        activity_id = activities[0].id if activities else uuid.uuid4()

    return CommitResponse(
        delta_batch_id=batch.id,
        bullets_added=batch.bullets_added,
        bullets_updated=batch.bullets_updated,
        bullets_removed=batch.bullets_removed,
        bullets_merged=batch.bullets_merged,
        activity_id=activity_id,
    )


@router.get("/{context_id}/activity")
async def get_activity(
    context_id: uuid.UUID,
    request: Request,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """Get the activity ledger for a context."""
    storage = request.app.state.storage
    await load_context(request, context_id)
    activities = await storage.list_activities(context_id, limit=limit, offset=offset)
    return [a.model_dump(mode="json") for a in activities]


@router.post("/{context_id}/invalidate")
async def invalidate_concepts(
    context_id: uuid.UUID, req: InvalidateRequest, request: Request
) -> dict:
    """Mark concepts or bullets as invalid (soft delete).

    Bullet invalidation is a REMOVE_BULLET delta batch, so it is audited,
    serialized with other writers, and can be rolled back.
    """
    storage = request.app.state.storage
    await require_write(request, context_id)

    result: dict = {"invalidated_concepts": [], "invalidated_bullets": []}

    # Legacy concept invalidation
    if req.concept_ids:
        graph = request.app.state.graph
        invalidated = await graph.invalidate_concepts(
            context_id, req.concept_ids, req.reason
        )
        result["invalidated_concepts"] = [str(uid) for uid in invalidated]

    if req.bullet_ids:
        ctx_id = str(context_id)
        targets = []
        for bullet_id in dict.fromkeys(req.bullet_ids):
            bullet = await storage.get_bullet(bullet_id)
            if bullet and bullet.context_id == ctx_id and bullet.is_active:
                targets.append(bullet_id)
        if targets:
            batch = DeltaBatch(
                context_id=ctx_id,
                trigger="invalidate",
                operations=[
                    DeltaOperation(
                        op_type=DeltaOpType.REMOVE_BULLET,
                        target_id=bullet_id,
                        reasoning=f"Invalidated: {req.reason}",
                        source=DeltaSource.USER,
                        agent_id=get_actor(request),
                    )
                    for bullet_id in targets
                ],
            )
            lock_manager = getattr(request.app.state, "lock_manager", None)
            if lock_manager is not None:
                async with lock_manager.acquire(ctx_id):
                    applied = await DeltaEngine(storage).apply_batch(batch)
            else:
                applied = await DeltaEngine(storage).apply_batch(batch)
            result["invalidated_bullets"] = [
                op.target_id for op in applied.operations
                if not (op.rollback_state or {}).get("noop")
            ]
            result["delta_batch_id"] = applied.id

    return result


@router.post("/{context_id}/consolidate")
async def consolidate(
    context_id: uuid.UUID, req: ConsolidateRequest, request: Request
) -> dict:
    """Run the consolidation engine (sleep cycle) on this context."""
    await require_write(request, context_id)

    consolidation = request.app.state.consolidation
    report = await consolidation.consolidate(
        context_id=str(context_id),
        config=req.config,
    )
    return report.model_dump(mode="json")


@router.get("/{context_id}/health", response_model=ContextHealthResponse)
async def get_health(
    context_id: uuid.UUID, request: Request
) -> ContextHealthResponse:
    """Get health metrics for a context — bullet stats, staleness, etc."""
    storage = request.app.state.storage
    ctx = await load_context(request, context_id)

    ctx_id_str = str(context_id)
    all_bullets = await storage.list_bullets(ctx_id_str, include_archived=True)
    active_bullets = [b for b in all_bullets if b.is_active and not b.is_archived]
    archived_bullets = [b for b in all_bullets if b.is_archived]
    stale = [b for b in active_bullets if b.salience < 0.1]
    schemas = await storage.list_schemas(ctx_id_str)
    edges = await storage.get_edges(context_id)
    total_activities = await storage.count_activities(ctx_id_str)

    avg_salience = (
        sum(b.salience for b in active_bullets) / len(active_bullets)
        if active_bullets else 0.0
    )
    avg_effective = (
        sum(b.effective_salience for b in active_bullets) / len(active_bullets)
        if active_bullets else 0.0
    )

    # Count bullets by section
    section_counts: dict[str, int] = {}
    for b in active_bullets:
        section_counts[b.section] = section_counts.get(b.section, 0) + 1
    top_sections = [
        {"section": k, "count": v}
        for k, v in sorted(section_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    ]

    # v0.3: Capacity status
    capacity = await storage.get_capacity_status(
        ctx_id_str, ctx.lifecycle_config.max_active_bullets
    )

    return ContextHealthResponse(
        context_id=ctx_id_str,
        total_bullets=len(all_bullets),
        active_bullets=len(active_bullets),
        archived_bullets=len(archived_bullets),
        avg_salience=round(avg_salience, 4),
        avg_effective_salience=round(avg_effective, 4),
        stale_bullet_count=len(stale),
        schema_count=len(schemas),
        total_edges=len(edges),
        total_activities=total_activities,
        last_consolidation=ctx.last_consolidation,
        top_sections=top_sections,
        capacity=capacity,
    )
