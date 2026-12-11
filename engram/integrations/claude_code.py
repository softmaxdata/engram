"""Claude Code hooks: automatic recall and capture for Engram projects.

Installed by ``engram init --claude`` (or ``engram install claude``). Inside
any directory with a ``.engram.json`` project file:

* SessionStart      → recalls project memory (and linked team playbooks) and
                      injects it as context; also after /compact and /clear.
* UserPromptSubmit  → recalls memory relevant to the prompt, injecting only
                      memories not already shown this session.
* Stop              → once enough new conversation has accumulated, commits
                      it to Engram in a detached background process.
* PreCompact /
  SessionEnd        → flushes whatever is pending.

Hooks never block or fail the session: every error is swallowed (and logged
to ``~/.cache/engram/claude-code/hooks.log``), network calls use short
timeouts, and commits run in the background.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from engram.project import ProjectConfig, load_project
from engram.redact import redact_secrets

logger = logging.getLogger("engram.hooks")

AGENT_ID = "claude-code"
MAX_MESSAGE_CHARS = 4000
MAX_COMMIT_CHARS = 16000
# Flushes at session end / pre-compaction ignore trivial leftovers.
MIN_FINAL_FLUSH_CHARS = 200
MIN_PROMPT_CHARS = 12
# Longest wait between capture retries after server-side failures.
MAX_BACKOFF_SECONDS = 3600
# Prepended to captured transcripts. Recalled memory is injected by the hooks
# but deliberately left out of the saved text, so without this note the
# Reflector sees the assistant cite knowledge "from nowhere" and records
# misleading notes about memory being missing, or re-extracts team rules.
CAPTURE_NOTE = (
    "[Captured automatically by Engram from a Claude Code session. The assistant was "
    "given recalled project memory and linked team knowledge that is not shown here; "
    "facts it cites from there are already stored. Extract only what is new in this "
    "conversation, and do not record observations about memory, files or tools being "
    "present or missing.]\n\n"
)
RECALL_TIMEOUT = 8.0

# Transcript entries that are not new conversation: subagent side chains,
# meta messages, and the summary Claude Code writes after compaction (it
# restates text that was already captured).
_SKIP_FLAGS = ("isSidechain", "isMeta", "isCompactSummary", "isVisibleInTranscriptOnly")

_NOISE_BLOCKS = re.compile(
    r"<(system-reminder|engram_memory|command-name|command-message|command-args|"
    r"local-command-stdout|local-command-stderr|local-command-caveat)>.*?</\1>",
    re.S,
)


# ── State ──────────────────────────────────────────────────────────────────


def state_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = base / "engram" / "claude-code"
    # Private to the user: session state and the hook log live here.
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def _state_path(session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", session_id or "unknown")
    return state_dir() / f"{safe}.json"


def load_state(session_id: str) -> dict[str, Any]:
    try:
        return json.loads(_state_path(session_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"offset": 0, "injected": [], "materialization_id": None}


def save_state(session_id: str, state: dict[str, Any]) -> None:
    path = _state_path(session_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def _file_lock(path: Path):  # type: ignore[no-untyped-def]
    """Exclusive lock on ``path`` (blocking), on POSIX and Windows."""
    with open(path, "a+") as handle:
        if os.name == "nt":  # pragma: no cover - exercised on Windows only
            import msvcrt

            handle.seek(0)
            while True:
                try:
                    # LK_LOCK retries for ~10 seconds, then raises: keep waiting.
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                handle.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def session_lock(session_id: str):  # type: ignore[no-untyped-def]
    """Serialize flushes for one session (Stop and SessionEnd may overlap).

    Held for the whole (slow) commit; state changes use :func:`update_state`.
    """
    return _file_lock(_state_path(session_id).with_suffix(".lock"))


def update_state(session_id: str, change) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """Atomic read-modify-write of the session state under a short lock, so
    concurrent hooks never overwrite each other's fields."""
    with _file_lock(_state_path(session_id).with_suffix(".state-lock")):
        state = load_state(session_id)
        change(state)
        save_state(session_id, state)
        return state


def _prune_state(max_age_days: int = 30) -> None:
    """Delete state of sessions untouched for a month (and stray job files)."""
    cutoff = time.time() - max_age_days * 86400
    with contextlib.suppress(OSError):
        for path in state_dir().iterdir():
            if path.name == "hooks.log":
                if path.stat().st_size > 5_000_000:
                    path.write_text("")
                continue
            with contextlib.suppress(OSError):
                if path.stat().st_mtime < cutoff:
                    path.unlink()


def _project_for(payload: dict[str, Any]) -> ProjectConfig | None:
    # Claude Code sets CLAUDE_PROJECT_DIR to the project the hooks belong to.
    # Resolving from it (not the shell's current cwd) means an .engram.json in
    # a cloned or vendored subdirectory can't redirect the API key or the
    # transcript to a different server.
    return load_project(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd"))


# ── Transcript parsing ─────────────────────────────────────────────────────


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def clean_message(text: str) -> str:
    text = _NOISE_BLOCKS.sub("", text).strip()
    if len(text) > MAX_MESSAGE_CHARS:
        text = text[:MAX_MESSAGE_CHARS].rstrip() + " …[truncated]"
    return text


def _read_turns(
    path: str | os.PathLike[str], offset: int = 0,
) -> tuple[list[tuple[str, str, int]], int, str | None]:
    """Return ([(role, text, line_after)], total_lines, model) after ``offset``.

    ``line_after`` is the offset that marks that turn as consumed.
    """
    turns: list[tuple[str, str, int]] = []
    model: str | None = None
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    # Only complete lines: the last one may still be being written. Split on
    # "\n" only: str.splitlines() also breaks on U+2028/U+2029, which JSON
    # leaves unescaped inside message text.
    lines = raw.split("\n")[:-1]
    if offset > len(lines):
        offset = 0  # the transcript was rewritten and is shorter: start over
    for index in range(offset, len(lines)):
        try:
            entry = json.loads(lines[index])
        except ValueError:
            continue
        if not isinstance(entry, dict) or any(entry.get(flag) for flag in _SKIP_FLAGS):
            continue
        kind = entry.get("type")
        if kind not in ("user", "assistant"):
            continue
        message = entry.get("message") or {}
        if kind == "assistant" and message.get("model"):
            model = message["model"]
        text = clean_message(_text_of(message.get("content")))
        if text:
            turns.append((kind, text, index + 1))
    return turns, len(lines), model


def read_transcript(
    path: str | os.PathLike[str], offset: int = 0,
) -> tuple[list[tuple[str, str]], int, str | None]:
    """Return (turns, new_offset, model) for transcript lines after ``offset``.

    Only user and assistant *text* is kept: tool calls/results, thinking,
    sidechains (subagents), meta messages and compaction summaries are
    skipped, as is Engram's own injected memory, so recalled or already
    captured text is never re-committed as new input.
    """
    turns, total, model = _read_turns(path, offset)
    return [(role, text) for role, text, _ in turns], total, model


def _chunk_turns(turns: list[tuple[str, str, int]]) -> list[tuple[str, int]]:
    """Render turns as (chunk, line_after) pairs of at most MAX_COMMIT_CHARS."""
    chunks: list[tuple[str, int]] = []
    current: list[str] = []
    size = end = 0
    for role, text, line_after in turns:
        piece = f"{'User' if role == 'user' else 'Assistant'}: {text}"
        if current and size + len(piece) > MAX_COMMIT_CHARS:
            chunks.append(("\n\n".join(current), end))
            current, size = [], 0
        current.append(piece)
        size += len(piece) + 2
        end = line_after
    if current:
        chunks.append(("\n\n".join(current), end))
    return chunks


def format_turns(turns: list[tuple[str, str]]) -> list[str]:
    """Render turns as transcript chunks of at most MAX_COMMIT_CHARS."""
    return [chunk for chunk, _ in _chunk_turns([(r, t, 0) for r, t in turns])]


# ── Engram calls ───────────────────────────────────────────────────────────


def _client(project: ProjectConfig, timeout: float) -> httpx.Client:
    headers = {}
    if os.environ.get("ENGRAM_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['ENGRAM_API_KEY']}"
    if os.environ.get("ENGRAM_ACTOR"):
        headers["X-Engram-Actor"] = os.environ["ENGRAM_ACTOR"]
    return httpx.Client(base_url=project.server.rstrip("/"), headers=headers, timeout=timeout)


def recall(project: ProjectConfig, query: str, token_budget: int) -> dict[str, Any] | None:
    with _client(project, RECALL_TIMEOUT) as client:
        resp = client.post(
            f"/contexts/{project.context_id}/recall",
            json={"query": query, "token_budget": token_budget, "target_model": "claude"},
        )
        resp.raise_for_status()
        return resp.json()


def commit(project: ProjectConfig, content: str, session_id: str | None,
           materialization_id: str | None, model: str | None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "agent_id": AGENT_ID,
        "content": content,
        "content_type": "conversation",
        "source_model": model,
    }
    if materialization_id:
        body["materialization_id"] = materialization_id
        body["feedback"] = {"outcome": "unknown"}
    # Commits run the Reflector LLM call server-side; allow it time.
    with _client(project, 180.0) as client:
        resp = client.post(f"/contexts/{project.context_id}/commit", json=body)
        resp.raise_for_status()
        return resp.json()


def _wrap(text: str, project: ProjectConfig, heading: str) -> str:
    name = f' project="{project.name}"' if project.name else ""
    return (
        f"<engram_memory{name}>\n{heading}\n\n{text}\n</engram_memory>\n"
        "Engram saves this conversation automatically; you do not need to call "
        "memory tools to remember things. Prefer this memory over assumptions, "
        "and point out if it looks outdated."
    )


# ── Hook handlers ──────────────────────────────────────────────────────────


def _output(event: str, context: str) -> None:
    print(json.dumps({
        "hookSpecificOutput": {"hookEventName": event, "additionalContext": context},
    }))


def handle_session_start(payload: dict[str, Any], project: ProjectConfig) -> None:
    session_id = payload.get("session_id", "")
    source = payload.get("source")
    if source in ("clear", "compact"):
        # the model no longer sees earlier injections
        update_state(session_id, lambda state: state.update(injected=[]))
    elif source == "resume" and not _state_path(session_id).exists():
        # A resumed conversation under a new session id starts with a
        # transcript that already holds the earlier (already captured)
        # history: capture only what comes after this point.
        transcript = payload.get("transcript_path")
        if transcript and Path(transcript).is_file():
            seen = _read_turns(transcript, 0)[1]
            update_state(session_id, lambda state: state.update(offset=seen))
    if not project.auto.recall_on_start:
        return
    query = (
        f"Starting a work session on {project.name or 'this project'}. What matters most: "
        "goals, current status, decisions, conventions, procedures and known pitfalls."
    )
    result = recall(project, query, project.auto.start_token_budget)
    if result and result.get("context", "").strip():
        included = _included_ids(result)

        def remember(state: dict[str, Any]) -> None:
            state["materialization_id"] = result.get("materialization_id")
            state["injected"] = sorted(set(state.get("injected", [])) | included)

        update_state(session_id, remember)
        _output("SessionStart", _wrap(result["context"], project, "Project memory from Engram:"))


def _included_ids(result: dict[str, Any]) -> set[str]:
    included = set(result.get("bullets_included") or [])
    if not included and result.get("context", "").strip():
        # Servers before 0.6 (and the hosted API) return only rendered text:
        # dedupe on its content instead of bullet ids.
        included = {"text:" + hashlib.sha256(result["context"].encode()).hexdigest()[:16]}
    return included


def handle_user_prompt(payload: dict[str, Any], project: ProjectConfig) -> None:
    prompt = (payload.get("prompt") or "").strip()
    if not project.auto.recall_on_prompt or len(prompt) < MIN_PROMPT_CHARS:
        return
    if prompt.startswith("/"):
        return
    session_id = payload.get("session_id", "")
    # Redact before truncating, so a cut can't hide a secret from the patterns.
    query = redact_secrets(prompt)[:2000]
    result = recall(project, query, project.auto.prompt_token_budget)
    if not result:
        return
    included = _included_ids(result)
    fresh = False

    def remember(state: dict[str, Any]) -> None:
        nonlocal fresh
        injected = set(state.get("injected", []))
        if not included or included <= injected:
            return  # nothing new beyond what the model has already seen
        fresh = True
        state["injected"] = sorted(injected | included)
        state["materialization_id"] = result.get("materialization_id")

    update_state(session_id, remember)
    if not fresh:
        return
    _output("UserPromptSubmit", _wrap(result["context"], project, "Relevant memory from Engram:"))


def flush(payload: dict[str, Any], project: ProjectConfig, min_chars: int) -> int:
    """Commit transcript text added since the last flush. Returns chars committed."""
    session_id = payload.get("session_id", "")
    transcript = payload.get("transcript_path")
    if not transcript or not Path(transcript).is_file():
        return 0
    with session_lock(session_id):
        state = load_state(session_id)
        if float(state.get("retry_at") or 0) > time.time():
            return 0  # backing off after server-side failures
        offset = int(state.get("offset", 0))
        turns, new_offset, model = _read_turns(transcript, offset)
        total = sum(len(text) for _, text, _ in turns)
        if total < max(min_chars, 1):
            return 0
        first_receipt = receipt = state.get("materialization_id")

        def advance_to(line: int):  # type: ignore[no-untyped-def]
            def advance(current: dict[str, Any]) -> None:
                # Only our own fields: prompt hooks may have updated the rest.
                current["offset"] = line
                current["last_flush"] = time.time()
                current["failures"] = 0
                current["retry_at"] = 0
                if current.get("materialization_id") == first_receipt:
                    current["materialization_id"] = None
            return advance

        committed = 0
        try:
            for chunk, line_after in _chunk_turns(turns):
                commit(project, CAPTURE_NOTE + redact_secrets(chunk), session_id, receipt,
                       model)
                receipt = None  # a receipt closes the loop once
                committed += len(chunk)
                # Record progress per chunk: if a later chunk fails, the retry
                # must not send this one again.
                update_state(session_id, advance_to(line_after))
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if not (400 <= status < 500) or status in (408, 409, 425, 429):
                # Transient (or 409 context full): keep the text pending,
                # but back off exponentially, because each attempt costs the
                # server an LLM call before it can fail.
                failures = int(state.get("failures") or 0) + 1

                def backoff(current: dict[str, Any]) -> None:
                    current["failures"] = failures
                    current["retry_at"] = time.time() + min(
                        MAX_BACKOFF_SECONDS, 30 * 2 ** failures,
                    )

                update_state(session_id, backoff)
                raise
            # Permanent rejection (e.g. 403 not a maintainer, 422): retrying
            # would fail on every Stop forever, so skip this text.
            logger.warning("Engram rejected session %s text (%s); skipping it",
                           session_id, status)
            total = 0

        update_state(session_id, advance_to(new_offset))
        return total


def pending_chars(payload: dict[str, Any]) -> int:
    transcript = payload.get("transcript_path")
    if not transcript or not Path(transcript).is_file():
        return 0
    state = load_state(payload.get("session_id", ""))
    turns, _, _ = read_transcript(transcript, int(state.get("offset", 0)))
    return sum(len(text) for _, text in turns)


def spawn_flush(payload: dict[str, Any], min_chars: int) -> None:
    """Commit in a detached process so the session never waits on the LLM."""
    path = state_dir() / f"pending-{os.getpid()}-{int(time.time() * 1000)}.json"
    # Only what the background flush needs to find the transcript: never the
    # prompt or any other content of the hook payload.
    job = {key: payload.get(key) for key in ("session_id", "transcript_path", "cwd")}
    path.write_text(json.dumps({"payload": job, "min_chars": min_chars}), encoding="utf-8")
    detach: dict[str, Any] = {"start_new_session": True}
    if os.name == "nt":  # pragma: no cover - Windows has no sessions
        detach = {"creationflags": (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )}
    with open(state_dir() / "hooks.log", "a", encoding="utf-8") as log:
        subprocess.Popen(
            [sys.executable, "-m", "engram.cli", "hook", "_flush", str(path)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            cwd=payload.get("cwd") or None, **detach,
        )


def run_background_flush(job_file: str) -> None:
    path = Path(job_file)
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    finally:
        with contextlib.suppress(OSError):
            path.unlink()
    payload = job["payload"]
    project = _project_for(payload)
    if project is None:
        return
    committed = flush(payload, project, int(job.get("min_chars", 0)))
    if committed:
        logger.info("Committed %d chars from session %s", committed, payload.get("session_id"))


def handle_hook(event: str, stdin_text: str) -> int:
    """Entry point for ``engram hook <event>``. Always returns 0."""
    try:
        logging.basicConfig(
            filename=str(state_dir() / "hooks.log"), level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
        )
        # One INFO line per HTTP request would grow hooks.log without bound.
        logging.getLogger("httpx").setLevel(logging.WARNING)
    except Exception:  # an unwritable cache dir must not break the session
        pass
    try:
        if event == "_flush":
            run_background_flush(stdin_text)
            return 0
        payload = json.loads(stdin_text or "{}")
        project = _project_for(payload)
        if project is None:
            return 0  # not an Engram project: do nothing
        match event:
            case "session-start":
                _prune_state()
                handle_session_start(payload, project)
            case "user-prompt-submit":
                handle_user_prompt(payload, project)
            case "stop":
                if project.auto.capture and pending_chars(payload) >= max(
                    project.auto.min_capture_chars, 1,
                ):
                    spawn_flush(payload, project.auto.min_capture_chars)
            case "pre-compact" | "session-end":
                if project.auto.capture:
                    spawn_flush(payload, MIN_FINAL_FLUSH_CHARS)
            case _:
                logger.warning("Unknown hook event %r", event)
    except Exception as exc:  # hooks must never break the agent session
        logger.warning("engram hook %s failed: %s", event, exc)
    return 0


# ── Installation ───────────────────────────────────────────────────────────

HOOK_EVENTS = {
    "SessionStart": ("session-start", 20),
    "UserPromptSubmit": ("user-prompt-submit", 15),
    "Stop": ("stop", 15),
    "PreCompact": ("pre-compact", 15),
    "SessionEnd": ("session-end", 15),
}


def hook_command(event_arg: str, portable: bool) -> str:
    if portable:
        return f"engram hook {event_arg}"
    return f'"{sys.executable}" -m engram.cli hook {event_arg}'


_ENGRAM_HOOK = re.compile(
    r"engram(?:\.cli|\.exe)?[\"']?\s+hook\s+(?:"
    + "|".join(re.escape(arg) for arg, _ in HOOK_EVENTS.values())
    + r")\b"
)


def _is_engram_hook(hook: Any) -> bool:
    # Exactly Engram's own commands: another tool's hook that merely mentions
    # "engram" (a path, a repo name) must never be touched.
    return isinstance(hook, dict) and bool(_ENGRAM_HOOK.search(str(hook.get("command", ""))))


def _load_settings(settings_path: Path) -> dict[str, Any]:
    try:
        settings = (json.loads(settings_path.read_text(encoding="utf-8"))
                    if settings_path.exists() else {})
    except ValueError as exc:
        raise ValueError(f"{settings_path} is not valid JSON; fix it and retry") from exc
    if not isinstance(settings, dict) or not isinstance(settings.get("hooks", {}), dict):
        raise ValueError(f"{settings_path} has an unexpected shape; fix it and retry")
    return settings


def _without_engram(groups: Any) -> list[Any]:
    """Drop only Engram's own entries; keep other hooks and groups as they are."""
    kept_groups: list[Any] = []
    for group in groups if isinstance(groups, list) else []:
        entries = group.get("hooks") if isinstance(group, dict) else None
        if not isinstance(entries, list) or not entries:
            kept_groups.append(group)
            continue
        kept = [h for h in entries if not _is_engram_hook(h)]
        if kept:
            kept_groups.append({**group, "hooks": kept})
    return kept_groups


def install_hooks(settings_path: Path, portable: bool = False) -> bool:
    """Merge Engram hooks into a Claude Code settings file. Idempotent.

    Returns True when the file changed. Existing non-Engram hooks are kept.
    """
    settings = _load_settings(settings_path)
    before = json.dumps(settings, sort_keys=True)
    hooks = settings.setdefault("hooks", {})
    for event, (arg, timeout) in HOOK_EVENTS.items():
        groups = _without_engram(hooks.get(event, []))
        groups.append({"hooks": [{
            "type": "command", "command": hook_command(arg, portable), "timeout": timeout,
        }]})
        hooks[event] = groups
    if json.dumps(settings, sort_keys=True) == before:
        return False
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return True


def remove_hooks(settings_path: Path) -> bool:
    """Remove Engram's hooks from a settings file. Returns True when it changed."""
    if not settings_path.exists():
        return False
    settings = _load_settings(settings_path)
    before = json.dumps(settings, sort_keys=True)
    hooks = settings.get("hooks", {})
    for event in HOOK_EVENTS:
        if event in hooks:
            groups = _without_engram(hooks[event])
            if groups:
                hooks[event] = groups
            else:
                del hooks[event]
    if json.dumps(settings, sort_keys=True) == before:
        return False
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return True


def install_mcp(mcp_path: Path, context_id: str, portable: bool = False) -> bool:
    """Register the Engram MCP server in a project .mcp.json. Idempotent."""
    try:
        config = json.loads(mcp_path.read_text(encoding="utf-8")) if mcp_path.exists() else {}
    except ValueError as exc:
        raise ValueError(f"{mcp_path} is not valid JSON; fix it and retry") from exc
    before = json.dumps(config, sort_keys=True)
    command, args = (("engram", ["mcp"]) if portable
                     else (sys.executable, ["-m", "engram.integrations.mcp_server"]))
    config.setdefault("mcpServers", {})["engram"] = {
        "command": command,
        "args": args,
        # Hooks already capture the conversation; the MCP instructions then
        # only ask for explicit decisions, avoiding double capture.
        "env": {"ENGRAM_CONTEXT_ID": context_id, "ENGRAM_MCP_CAPTURE": "hooks"},
    }
    if json.dumps(config, sort_keys=True) == before:
        return False
    mcp_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return True
