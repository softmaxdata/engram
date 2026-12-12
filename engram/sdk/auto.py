"""Automatic memory for agents built with the SDK.

Calling ``commit`` by hand after every exchange is the step people forget —
and an LLM asked to call a memory tool forgets it too. :class:`MemorySession`
moves both halves of the loop into the host application:

* ``await session.recall(user_message)`` before the model runs returns the
  relevant memory to put in the prompt (and remembers the receipt);
* ``session.add("user", ...)`` / ``session.add("assistant", ...)`` buffers the
  conversation, which is committed automatically once enough text has
  accumulated and when the session closes — with the recall receipt and the
  task outcome, so useful memories are reinforced.

Example::

    async with Engram(url=...) as engram:
        async with engram.session(context_id, agent_id="support-bot") as memory:
            context = await memory.recall(user_message)
            reply = await call_llm(system=context, user=user_message)
            memory.add("user", user_message)
            memory.add("assistant", reply)
            await memory.maybe_flush()
            memory.set_outcome("success")
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import TYPE_CHECKING, Any

from engram.redact import redact_secrets

if TYPE_CHECKING:
    from engram.sdk.client import Engram

logger = logging.getLogger(__name__)

OUTCOMES = ("success", "failure", "partial", "unknown")


def format_transcript(turns: list[tuple[str, str]]) -> str:
    return "\n\n".join(f"{role.capitalize()}: {text.strip()}" for role, text in turns if text)


class MemorySession:
    def __init__(
        self,
        client: Engram,
        context_id: uuid.UUID | str,
        agent_id: str = "sdk",
        *,
        session_id: uuid.UUID | str | None = None,
        source_model: str | None = None,
        min_chars: int = 1200,
        token_budget: int = 1500,
        target_model: str = "claude",
        redact: bool = True,
        raise_errors: bool = False,
    ) -> None:
        self.client = client
        self.context_id = str(context_id)
        self.agent_id = agent_id
        self.session_id = uuid.UUID(str(session_id)) if session_id else uuid.uuid4()
        self.source_model = source_model
        self.min_chars = min_chars
        self.token_budget = token_budget
        self.target_model = target_model
        self.redact = redact
        # Memory must never take an application down: by default network and
        # server errors are logged and swallowed.
        self.raise_errors = raise_errors
        self.materialization_id: str | None = None
        self.outcome: str | None = None
        self._turns: list[tuple[str, str]] = []
        self._flush_lock = asyncio.Lock()
        self.commits: list[dict[str, Any]] = []

    # ── Recall ─────────────────────────────────────────────────────────

    async def recall(self, query: str, token_budget: int | None = None) -> str:
        """Return memory relevant to ``query`` ("" if unavailable)."""
        try:
            result = await self.client.recall_full(
                self.context_id, redact_secrets(query) if self.redact else query,
                token_budget=token_budget or self.token_budget,
                target_model=self.target_model,
            )
        except Exception as exc:
            if self.raise_errors:
                raise
            logger.warning("Engram recall failed: %s", exc)
            return ""
        self.materialization_id = result.get("materialization_id") or self.materialization_id
        return result.get("context", "")

    # ── Capture ────────────────────────────────────────────────────────

    def add(self, role: str, content: str) -> None:
        if content and content.strip():
            self._turns.append((role, content))

    def add_messages(self, messages: list[dict[str, Any]]) -> None:
        """Buffer OpenAI/Anthropic-style messages (text parts only)."""
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and part.get("type") in ("text", "input_text",
                                                                       "output_text")
                )
            if isinstance(content, str) and message.get("role") in ("user", "assistant"):
                self.add(message["role"], content)

    def set_outcome(self, outcome: str) -> None:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        self.outcome = outcome

    @property
    def pending_chars(self) -> int:
        return sum(len(text) for _, text in self._turns)

    async def maybe_flush(self) -> dict[str, Any] | None:
        """Commit if at least ``min_chars`` of conversation is buffered."""
        if self.pending_chars >= self.min_chars:
            return await self.flush()
        return None

    async def flush(self, outcome: str | None = None) -> dict[str, Any] | None:
        """Commit everything buffered. Returns the commit response, if any."""
        async with self._flush_lock:
            if not self._turns:
                return None
            # Take the buffer before awaiting: turns added while the commit is
            # in flight belong to the next flush, and must not be cleared.
            turns, self._turns = self._turns, []
            transcript = format_transcript(turns)
            if self.redact:
                transcript = redact_secrets(transcript)
            outcome = outcome or self.outcome
            feedback = None
            receipt = self.materialization_id
            if receipt:
                feedback = {"outcome": outcome or "unknown"}
            try:
                result = await self.client.commit(
                    self.context_id,
                    agent_id=self.agent_id,
                    content=transcript,
                    session_id=self.session_id,
                    feedback=feedback,
                    materialization_id=receipt,
                    source_model=self.source_model,
                )
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                permanent = (status is not None and 400 <= status < 500
                             and status not in (408, 409, 425, 429))
                if not permanent or self.raise_errors:
                    # Keep the text for the next flush, ahead of newer turns
                    # (with raise_errors the caller decides what to do).
                    self._turns = turns + self._turns
                if self.raise_errors:
                    raise
                if permanent:
                    # e.g. 403 not a maintainer, 422: retrying would resend an
                    # ever-growing transcript and fail every time.
                    logger.warning("Engram rejected the commit (%s); dropping %d turns: %s",
                                   status, len(turns), exc)
                else:
                    logger.warning("Engram commit failed; keeping %d turns buffered: %s",
                                   len(turns), exc)
                return None
            # A receipt is consumed once; the next recall issues a new one.
            if self.materialization_id == receipt:
                self.materialization_id = None
            self.commits.append(result)
            return result

    async def __aenter__(self) -> MemorySession:
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        await self.flush(outcome="failure" if exc_type is not None else None)
