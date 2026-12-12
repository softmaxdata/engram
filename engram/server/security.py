"""Request identity and write-policy helpers for the self-hosted server.

The OSS server has no user accounts. Two lightweight mechanisms cover the
common self-hosted team setups:

* ``ENGRAM_API_TOKEN`` — when set, every request except ``/health`` must carry
  ``Authorization: Bearer <token>`` (or ``X-API-Key: <token>``). Use this
  before exposing the server beyond localhost, e.g. to ChatGPT or Claude.ai
  through a tunnel. One shared token per server; per-user accounts belong to
  the hosted edition.
* ``X-Engram-Actor`` — a self-declared name for the person (or service) making
  a request. Contexts with ``sharing.maintainers`` only accept writes from
  those actors. This protects a team playbook against accidental writes from
  everyone's auto-capturing agents; it is not authentication.
"""

from __future__ import annotations

import hmac
import uuid

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import JSONResponse, Response

from engram.core.models import Context

ACTOR_HEADER = "X-Engram-Actor"

# Paths reachable without the API token. /health is used by load balancers and
# the package smoke test; it reveals nothing beyond the server version.
PUBLIC_PATHS = frozenset({"/health", "/openapi/chatgpt-actions.json"})


class StaticTokenMiddleware(BaseHTTPMiddleware):
    """Reject requests that do not present the configured shared API token."""

    def __init__(self, app, token: str) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self._token = token.encode()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path in PUBLIC_PATHS or request.method == "OPTIONS":
            return await call_next(request)
        presented = request.headers.get("x-api-key", "")
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            presented = auth[7:].strip()
        if not presented or not hmac.compare_digest(presented.encode(), self._token):
            return JSONResponse(
                {"detail": "Missing or invalid API token"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)


def get_actor(request: Request) -> str | None:
    try:  # internal callers and tests may pass minimal request objects
        headers = request.headers
    except (AttributeError, KeyError):
        return None
    actor = (headers.get(ACTOR_HEADER) or "").strip()
    return actor or None


def parse_context_id(context_id: str | uuid.UUID) -> uuid.UUID:
    if isinstance(context_id, uuid.UUID):
        return context_id
    try:
        return uuid.UUID(str(context_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=f"Context {context_id} not found") from exc


async def load_context(request: Request, context_id: str | uuid.UUID) -> Context:
    ctx = await request.app.state.storage.get_context(parse_context_id(context_id))
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"Context {context_id} not found")
    return ctx


def check_write(ctx: Context, request: Request) -> None:
    actor = get_actor(request)
    if not ctx.sharing.allows_write(actor):
        who = f"actor '{actor}'" if actor else f"a request without an {ACTOR_HEADER} header"
        raise HTTPException(
            status_code=403,
            detail=(
                f"Context '{ctx.name}' is maintained by {', '.join(ctx.sharing.maintainers)}; "
                f"{who} cannot write to it. Recall from it (read-only) by linking it to "
                "your own context instead."
            ),
        )


async def require_write(request: Request, context_id: str | uuid.UUID) -> Context:
    """Load a context for mutation, enforcing its maintainer write policy."""
    ctx = await load_context(request, context_id)
    check_write(ctx, request)
    return ctx
