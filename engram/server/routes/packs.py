"""Memory pack routes — export, import (pull), and Markdown authoring (v0.6)."""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from engram.core.models import (
    Context,
    ImportPackRequest,
    ImportPackResult,
    IntentAnchor,
    MemoryPack,
    SharingConfig,
)
from engram.core.packs import build_pack, import_pack, markdown_to_pack, slugify
from engram.server.security import get_actor, load_context, require_write

logger = logging.getLogger(__name__)

router = APIRouter()


class ImportMarkdownRequest(BaseModel):
    markdown: str
    # Stable id so re-importing an edited document updates instead of duplicating.
    pack_id: str | None = None
    name: str | None = None
    prune: bool = True
    dry_run: bool = False


class CreateFromPackRequest(BaseModel):
    pack: MemoryPack
    name: str | None = None
    owner: str = "default"
    maintainers: list[str] = Field(default_factory=list)


async def _run_import(
    request: Request, context_id: str, req: ImportPackRequest,
) -> ImportPackResult:
    try:
        return await import_pack(
            request.app.state.storage, request.app.state.llm, context_id, req,
            actor=get_actor(request),
            lock_manager=getattr(request.app.state, "lock_manager", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _emit(request: Request, context_id: str, result: ImportPackResult) -> None:
    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus is not None and not result.dry_run and result.delta_batch_id:
        event_bus.emit(
            context_id, event_type="pack_imported", agent_id=get_actor(request),
            data=result.model_dump(mode="json"),
        )


@router.get("/{context_id}/export", response_model=MemoryPack)
async def export_pack(
    context_id: uuid.UUID,
    request: Request,
    bullet_types: list[str] = Query(default_factory=list),
    sections: list[str] = Query(default_factory=list),
) -> MemoryPack:
    """Export a context's curated memory as a portable pack (no embeddings/stats)."""
    ctx = await load_context(request, context_id)
    bullets = await request.app.state.storage.list_bullets(str(context_id))
    return build_pack(ctx, bullets, bullet_types=bullet_types, sections=sections)


@router.post("/{context_id}/import", response_model=ImportPackResult)
async def import_pack_route(
    context_id: uuid.UUID, req: ImportPackRequest, request: Request,
) -> ImportPackResult:
    """Import or re-import (pull) a pack. Idempotent; one rollback-able delta batch."""
    await require_write(request, context_id)
    result = await _run_import(request, str(context_id), req)
    _emit(request, str(context_id), result)
    return result


@router.post("/{context_id}/import-markdown", response_model=ImportPackResult)
async def import_markdown(
    context_id: uuid.UUID, req: ImportMarkdownRequest, request: Request,
) -> ImportPackResult:
    """Turn a Markdown document (playbook, brand guide, SOP) into bullets, no LLM."""
    await require_write(request, context_id)
    pack_id = req.pack_id or f"md:{slugify(req.name or 'document')}"
    pack = markdown_to_pack(req.markdown, pack_id=pack_id, name=req.name)
    if not pack.bullets:
        raise HTTPException(status_code=422, detail="No bullets found in the document")
    result = await _run_import(
        request, str(context_id),
        ImportPackRequest(pack=pack, prune=req.prune, dry_run=req.dry_run),
    )
    _emit(request, str(context_id), result)
    return result


@router.post("/from-pack", status_code=201)
async def create_from_pack(req: CreateFromPackRequest, request: Request) -> dict:
    """Create a new context from a pack (intent, core memory and bullets)."""
    storage = request.app.state.storage
    pack = req.pack
    ctx = await storage.create_context(Context(
        name=req.name or pack.name,
        description=pack.description,
        owner=req.owner,
        intent=IntentAnchor(
            objective=pack.objective or f"Shared knowledge: {pack.name}",
            success_criteria=pack.success_criteria,
            constraints=pack.constraints,
        ),
        sharing=SharingConfig(
            maintainers=list(dict.fromkeys(m.strip() for m in req.maintainers if m.strip())),
        ),
    ))
    try:
        result = await _run_import(
            request, str(ctx.id), ImportPackRequest(pack=pack, import_core_memory=True),
        )
    except BaseException:
        # Don't leave an empty, half-made context behind (a retry would
        # otherwise create another one).
        try:
            await storage.delete_context(ctx.id)
        except Exception:  # pragma: no cover - best effort cleanup
            logger.exception("Could not remove context %s after failed import", ctx.id)
        raise
    created = await load_context(request, ctx.id)
    return {
        "context": created.model_dump(mode="json"),
        "import": result.model_dump(mode="json"),
    }
