"""Delta operations API routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request

from engram.server.security import require_write

router = APIRouter()


@router.get("/{context_id}/deltas")
async def list_deltas(
    context_id: uuid.UUID,
    request: Request,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    """List delta batches for a context (audit trail)."""
    storage = request.app.state.storage
    ctx = await storage.get_context(context_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"Context {context_id} not found")

    batches = await storage.list_delta_batches(
        str(context_id), limit=limit, offset=offset
    )
    return [b.model_dump(mode="json") for b in batches]


@router.get("/{context_id}/deltas/{delta_id}")
async def get_delta(
    context_id: uuid.UUID, delta_id: str, request: Request
) -> dict:
    """Get a specific delta batch by ID."""
    storage = request.app.state.storage
    batch = await storage.get_delta_batch(delta_id)
    if batch is None or batch.context_id != str(context_id):
        raise HTTPException(status_code=404, detail=f"Delta batch {delta_id} not found")
    return batch.model_dump(mode="json")


@router.post("/{context_id}/deltas/{delta_id}/rollback")
async def rollback_delta(
    context_id: uuid.UUID, delta_id: str, request: Request
) -> dict:
    """Roll back a delta batch — undo its operations."""
    storage = request.app.state.storage
    await require_write(request, context_id)

    batch = await storage.get_delta_batch(delta_id)
    if batch is None or batch.context_id != str(context_id):
        raise HTTPException(status_code=404, detail=f"Delta batch {delta_id} not found")

    delta_engine = request.app.state.delta_engine
    lock_manager = getattr(request.app.state, "lock_manager", None)
    if lock_manager is not None:
        async with lock_manager.acquire(str(context_id)):
            success = await delta_engine.rollback_batch(delta_id)
    else:
        success = await delta_engine.rollback_batch(delta_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Delta batch {delta_id} not found or has no rollback data")

    event_bus = getattr(request.app.state, "event_bus", None)
    if event_bus is not None:
        event_bus.emit(
            str(context_id), event_type="rollback", data={"delta_batch_id": delta_id},
        )
    return {"status": "rolled_back", "delta_batch_id": delta_id}
