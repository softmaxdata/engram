"""Engram project configuration (``.engram.json``).

A project file marks a directory tree as an *Engram project*: agents working
anywhere inside it recall from, and automatically save to, one context. The
file holds no secrets, so it is meant to be committed — everyone on the team
who clones the repository then shares the same project memory, and the
project context's ``linked_context_ids`` pull in shared team playbooks.

Example::

    {
      "context_id": "6f1c...",
      "server": "http://localhost:5820",
      "name": "Acme website relaunch",
      "auto": {"recall_on_start": true, "recall_on_prompt": true,
               "capture": true, "min_capture_chars": 1200}
    }

Secrets stay in the environment: ``ENGRAM_API_KEY`` (the server's
``ENGRAM_API_TOKEN``) and ``ENGRAM_ACTOR`` (your name, for maintained team
contexts).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_FILE = ".engram.json"
DEFAULT_SERVER = "http://localhost:5820"


class AutoSettings(BaseModel):
    # Inject recalled memory when an agent session starts.
    recall_on_start: bool = True
    # Inject memory relevant to each user prompt (skips memories already shown).
    recall_on_prompt: bool = True
    # Save the conversation transcript to Engram automatically.
    capture: bool = True
    # Batch small turns: only commit once this much new text has accumulated
    # (session end and pre-compaction always flush what is pending).
    min_capture_chars: int = Field(default=1200, ge=0)
    # Token budgets for injected memory.
    start_token_budget: int = Field(default=2000, ge=100)
    prompt_token_budget: int = Field(default=800, ge=100)


class ProjectConfig(BaseModel):
    context_id: str
    server: str = DEFAULT_SERVER
    name: str | None = None
    auto: AutoSettings = Field(default_factory=AutoSettings)

    # Set when loaded from disk; not serialized.
    path: Path | None = Field(default=None, exclude=True)

    @property
    def root(self) -> Path | None:
        return self.path.parent if self.path else None

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.model_dump(mode="json"), indent=2) + "\n",
                        encoding="utf-8")
        self.path = path


def find_project_file(start: str | os.PathLike[str] | None = None) -> Path | None:
    """Walk up from ``start`` (default: cwd) to find ``.engram.json``."""
    here = Path(start or os.getcwd()).resolve()
    for directory in (here, *here.parents):
        candidate = directory / PROJECT_FILE
        if candidate.is_file():
            return candidate
    return None


def read_project_file(path: Path) -> ProjectConfig:
    """Read ``.engram.json`` exactly as committed, without env overrides."""
    config = ProjectConfig(**json.loads(path.read_text(encoding="utf-8")))
    config.path = path
    return config


def load_project(start: str | os.PathLike[str] | None = None) -> ProjectConfig | None:
    """Load the nearest project config; ``ENGRAM_CONTEXT_ID`` overrides it.

    Returns None when neither exists. A malformed file is reported as None
    rather than raising, because callers include hooks that must never break
    the host agent.
    """
    env_context = os.environ.get("ENGRAM_CONTEXT_ID")
    path = find_project_file(start)
    config: ProjectConfig | None = None
    if path is not None:
        try:
            config = read_project_file(path)
        except (OSError, ValueError, TypeError):
            config = None
    if env_context:
        if config is None:
            config = ProjectConfig(context_id=env_context)
        else:
            config.context_id = env_context
    if config is not None and os.environ.get("ENGRAM_API_URL"):
        config.server = os.environ["ENGRAM_API_URL"]
    return config
