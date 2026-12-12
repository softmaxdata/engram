"""FastAPI application factory and server entry point."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from engram import __version__
from engram.core.concurrency import ContextLockManager
from engram.core.config import IngestionConfig, get_settings
from engram.core.consolidation import ConsolidationEngine
from engram.core.delta import DeltaEngine
from engram.core.events import EventBus
from engram.core.exceptions import CapacityExceededError, LLMAdapterError
from engram.core.graph import ConceptGraph
from engram.core.ingestion import CuratorEngine, IngestionEngine, ReflectorEngine
from engram.core.materialization import MaterializationEngine
from engram.core.re_extraction import ReExtractionEngine
from engram.llm.adapter import LiteLLMAdapter
from engram.server.routes.bullets import router as bullets_router
from engram.server.routes.concepts import router as concepts_router
from engram.server.routes.contexts import router as contexts_router
from engram.server.routes.deltas import router as deltas_router
from engram.server.routes.lifecycle import config_router, user_router
from engram.server.routes.lifecycle import router as lifecycle_router
from engram.server.routes.materialize import router as materialize_router
from engram.server.routes.packs import router as packs_router
from engram.server.routes.schemas import router as schemas_router
from engram.server.security import StaticTokenMiddleware
from engram.storage.base import StorageBackend
from engram.storage.sqlite import SQLiteBackend

logger = logging.getLogger(__name__)

CHATGPT_ACTIONS_PATH = "/openapi/chatgpt-actions.json"


def _create_storage() -> StorageBackend:
    settings = get_settings()
    if settings.storage_backend == "postgres":
        from engram.storage.postgres import PostgresBackend
        if not settings.postgres_dsn:
            raise ValueError(
                "ENGRAM_POSTGRES_DSN must be set when storage_backend is 'postgres'"
            )
        return PostgresBackend(dsn=settings.postgres_dsn)
    elif settings.storage_backend == "sqlite":
        return SQLiteBackend(db_path=settings.sqlite_path)
    else:
        raise ValueError(f"Unknown storage backend: {settings.storage_backend}")


def _create_llm() -> LiteLLMAdapter:
    settings = get_settings()
    return LiteLLMAdapter(
        model=settings.llm_model,
        api_key=settings.llm_api_key or None,
        embedding_model=settings.embedding_model,
        embedding_api_key=settings.embedding_api_key or None,
        api_base=settings.llm_api_base or None,
        embedding_api_base=settings.embedding_api_base or None,
    )


class AutoConsolidator:
    """Runs consolidation in the background after every N commits per context.

    At most one consolidation per context runs at a time; commits that arrive
    while it runs count toward the next cycle. Failures are logged, never
    surfaced to the committing agent.
    """

    def __init__(self, engine: ConsolidationEngine, every: int) -> None:
        self.engine = engine
        self.every = every
        self._counts: dict[str, int] = {}
        self._running: dict[str, asyncio.Task[Any]] = {}

    def note_commit(self, context_id: str) -> None:
        if self.every <= 0:
            return
        self._counts[context_id] = self._counts.get(context_id, 0) + 1
        if self._counts[context_id] < self.every or context_id in self._running:
            return
        self._counts[context_id] = 0
        task = asyncio.get_running_loop().create_task(self._run(context_id))
        self._running[context_id] = task

    async def _run(self, context_id: str) -> None:
        try:
            report = await self.engine.consolidate(context_id)
            logger.info("Auto-consolidated %s: %s", context_id, report.model_dump())
        except Exception as exc:
            logger.warning("Auto-consolidation of %s failed: %s", context_id, exc)
        finally:
            self._running.pop(context_id, None)

    async def drain(self) -> None:
        tasks = list(self._running.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class MCPHTTPEndpoint:
    """ASGI endpoint for MCP streamable HTTP; the session manager is attached
    during the application lifespan."""

    def __init__(self) -> None:
        self.manager: Any = None

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[no-untyped-def]
        if self.manager is None:
            response = JSONResponse(
                {"detail": "MCP over HTTP is disabled or the 'mcp' extra is not installed"},
                status_code=503,
            )
            await response(scope, receive, send)
            return
        await self.manager.handle_request(scope, receive, send)


async def _start_mcp_http(app: FastAPI, stack: AsyncExitStack) -> None:
    settings = get_settings()
    endpoint: MCPHTTPEndpoint = app.state.mcp_endpoint
    if not settings.mcp_http:
        return
    try:
        import httpx
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

        from engram.integrations.mcp_server import create_mcp_server
        from engram.sdk.client import Engram
    except ImportError:
        logger.info("MCP extra not installed; /mcp is disabled")
        return
    # Tools call the REST API in-process, through the same auth and policies.
    client = Engram(
        url="http://engram.internal",
        api_key=settings.api_token or None,
        actor=settings.mcp_actor or None,
        transport=httpx.ASGITransport(app=app),
    )
    stack.push_async_callback(client.close)
    server = create_mcp_server(client=client, agent_id=settings.mcp_agent_id)
    manager = StreamableHTTPSessionManager(app=server, stateless=True, json_response=True)
    await stack.enter_async_context(manager.run())
    endpoint.manager = manager
    stack.callback(setattr, endpoint, "manager", None)
    logger.info("MCP streamable HTTP endpoint enabled at /mcp")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize and teardown application resources."""
    storage = _create_storage()
    await storage.initialize()
    llm = _create_llm()

    # v0.3: Concurrency and event infrastructure
    lock_manager = ContextLockManager()
    event_bus = EventBus()

    # v0.4: Canonical ingestion config from env vars
    settings = get_settings()
    ingestion_config = IngestionConfig(
        reflector_model=settings.reflector_model,
        reflector_prompt_version=settings.reflector_prompt_version,
        max_reflection_rounds=settings.max_reflection_rounds,
        curator_dedup_threshold=settings.curator_dedup_threshold,
        curator_slow_path_model=settings.curator_slow_path_model,
        enable_validity_gate=settings.enable_validity_gate,
        validity_gate_model=settings.validity_gate_model,
        embedding_model=settings.embedding_model,
    )

    # Attach engines to app state
    ingestion_engine = IngestionEngine(
        storage, llm, lock_manager, event_bus, ingestion_config
    )
    app.state.storage = storage
    app.state.llm = llm
    app.state.lock_manager = lock_manager
    app.state.event_bus = event_bus
    app.state.ingestion_config = ingestion_config
    app.state.ingestion = ingestion_engine
    app.state.materialization = MaterializationEngine(storage, llm)
    app.state.graph = ConceptGraph(storage)
    app.state.delta_engine = DeltaEngine(storage)
    app.state.consolidation = ConsolidationEngine(storage, llm, lock_manager, event_bus)

    # v0.6: automatic consolidation every N commits
    auto = AutoConsolidator(app.state.consolidation, settings.auto_consolidate_every)
    app.state.auto_consolidator = auto
    ingestion_engine.on_commit = auto.note_commit

    # v0.4: Re-extraction engine
    re_reflector = ReflectorEngine(llm, config=ingestion_config)
    re_curator = CuratorEngine(storage, llm)
    app.state.re_extraction = ReExtractionEngine(
        re_reflector, re_curator, storage, lock_manager, event_bus,
    )

    async with AsyncExitStack() as stack:
        await _start_mcp_http(app, stack)
        logger.info("Engram server started (v%s)", __version__)
        try:
            yield
        finally:
            await auto.drain()

    await storage.close()
    logger.info("Engram server stopped")


def _chatgpt_actions_spec(app: FastAPI, request: Request) -> dict[str, Any]:
    """A trimmed OpenAPI 3.1 document for a Custom GPT's Actions.

    Exposes only list/recall/commit/decide with GPT-friendly operation ids and
    descriptions that ask the model to use memory proactively.
    """
    settings = get_settings()
    full = app.openapi()
    wanted = {
        ("/contexts", "get"): (
            "listContexts",
            "List memory contexts. Call once at the start to pick the right context_id.",
        ),
        ("/contexts/{context_id}/recall", "post"): (
            "recallMemory",
            "Recall what is known about the current topic. Call this BEFORE answering, at "
            "the start of every conversation and whenever the topic changes. Keep the "
            "returned materialization_id for the next saveMemory call.",
        ),
        ("/contexts/{context_id}/commit", "post"): (
            "saveMemory",
            "Save what was learned (facts, preferences, decisions, procedures, mistakes to "
            "avoid). Call this automatically after every substantive exchange, without "
            "asking the user. Include materialization_id and feedback.outcome when you "
            "acted on recalled memory.",
        ),
        ("/contexts/{context_id}/decisions", "post"): (
            "recordDecision",
            "Record an explicit decision and its rationale.",
        ),
    }
    paths: dict[str, Any] = {}
    for (path, method), (operation_id, description) in wanted.items():
        operation = dict(full["paths"][path][method])
        operation["operationId"] = operation_id
        operation["summary"] = operation_id
        operation["description"] = description
        operation.pop("tags", None)
        if operation_id == "saveMemory":
            operation["x-openai-isConsequential"] = False
        paths.setdefault(path, {})[method] = operation
    spec: dict[str, Any] = {
        "openapi": full.get("openapi", "3.1.0"),
        "info": {
            "title": "Engram memory",
            "version": __version__,
            "description": "Persistent, shared memory for this GPT.",
        },
        "servers": [{"url": (settings.public_url or str(request.base_url)).rstrip("/")}],
        "paths": paths,
        "components": {"schemas": full.get("components", {}).get("schemas", {})},
    }
    if settings.api_token:
        spec["components"]["securitySchemes"] = {
            "bearerAuth": {"type": "http", "scheme": "bearer"},
        }
        spec["security"] = [{"bearerAuth": []}]
    return spec


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="Engram",
        description="A portable, model-agnostic context database for AI agents",
        version=__version__,
        lifespan=lifespan,
    )
    if settings.api_token:
        app.add_middleware(StaticTokenMiddleware, token=settings.api_token)

    app.include_router(packs_router, prefix="/contexts", tags=["packs"])
    app.include_router(contexts_router, prefix="/contexts", tags=["contexts"])
    app.include_router(concepts_router, prefix="/contexts", tags=["concepts"])
    app.include_router(bullets_router, prefix="/contexts", tags=["bullets"])
    app.include_router(deltas_router, prefix="/contexts", tags=["deltas"])
    app.include_router(schemas_router, prefix="/contexts", tags=["schemas"])
    app.include_router(materialize_router, prefix="/contexts", tags=["materialize"])
    app.include_router(lifecycle_router, prefix="/contexts", tags=["lifecycle"])
    app.include_router(config_router, tags=["config"])
    app.include_router(user_router, tags=["lifecycle"])

    app.state.mcp_endpoint = MCPHTTPEndpoint()
    for path in ("/mcp", "/mcp/"):
        app.router.routes.append(
            Route(path, endpoint=app.state.mcp_endpoint, methods=["GET", "POST", "DELETE"])
        )

    @app.exception_handler(CapacityExceededError)
    async def capacity_exceeded(request: Request, exc: CapacityExceededError) -> JSONResponse:
        # Not a server bug: the context is full until consolidation or
        # archiving frees room. 409 matches the restore route; clients back off.
        return JSONResponse(
            {"detail": str(exc), "code": "capacity_exceeded",
             "active_bullets": exc.current, "max_active_bullets": exc.maximum},
            status_code=409,
        )

    @app.exception_handler(LLMAdapterError)
    async def llm_unavailable(request: Request, exc: LLMAdapterError) -> JSONResponse:
        # A provider/config failure is not a server bug: report 503 so clients
        # (hooks, SDK sessions) know to retry later and nothing was written.
        logger.warning("LLM call failed for %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            {"detail": f"LLM provider unavailable or misconfigured: {exc}"}, status_code=503,
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get(CHATGPT_ACTIONS_PATH, include_in_schema=False)
    async def chatgpt_actions(request: Request) -> dict[str, Any]:
        return _chatgpt_actions_spec(app, request)

    return app


def main() -> None:
    """Entry point for `engram serve` (and bare `engram`)."""
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper()))
    app = create_app()
    uvicorn.run(app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
