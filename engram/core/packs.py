"""Memory packs — portable, curated memory that a team can share.

A pack is a JSON snapshot of a context's curated knowledge (bullets, core
memory, intent) without embeddings or usage statistics. One person curates a
"playbook" context; teammates import (and later re-import, i.e. *pull*) the
pack into their own server or context. Re-imports are idempotent: every
imported bullet remembers its origin (``<pack_id>:<bullet_id>``), so changed
bullets are updated in place, new ones added, and — with ``prune`` — bullets
deleted upstream are removed. Locally learned bullets are never touched.

Packs can also be written by hand in Markdown (see :func:`markdown_to_pack`),
which is the easiest way to turn an existing onboarding doc or brand guide
into shared agent memory.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid

from engram.core.delta import DeltaEngine, capacity_checked_transaction
from engram.core.models import (
    ActionType,
    Activity,
    Bullet,
    BulletType,
    Context,
    DeltaBatch,
    DeltaOperation,
    DeltaOpType,
    DeltaSource,
    ImportPackRequest,
    ImportPackResult,
    MemoryPack,
    PackBullet,
    cap_core_memory,
)
from engram.llm.adapter import LLMAdapter
from engram.storage.base import StorageBackend

logger = logging.getLogger(__name__)

IMPORT_AGENT_ID = "engram-pack-import"


def origin_for(pack_id: str, bullet_id: str) -> str:
    # The bullet part never contains ":", so the pack part is everything
    # before the last ":" — pack ids themselves may contain ":" (md:team).
    return f"{pack_id}:{bullet_id.replace(':', '_')}"


def _from_pack(origin: str | None, pack_id: str) -> bool:
    return bool(origin) and origin.rsplit(":", 1)[0] == pack_id  # type: ignore[union-attr]


def _type_value(bullet: Bullet) -> str:
    bt = bullet.bullet_type
    return bt.value if hasattr(bt, "value") else str(bt)


# ── Export ─────────────────────────────────────────────────────────────────


def build_pack(
    ctx: Context,
    bullets: list[Bullet],
    bullet_types: list[str] | None = None,
    sections: list[str] | None = None,
) -> MemoryPack:
    """Snapshot a context's active bullets as a pack whose id is the context id."""
    wanted_types = set(bullet_types or [])
    wanted_sections = set(sections or [])
    pack_bullets = [
        PackBullet(
            id=b.id,
            content=b.content,
            section=b.section,
            bullet_type=b.bullet_type,
            salience=round(b.salience, 4),
            confidence=round(b.confidence, 4),
        )
        for b in sorted(bullets, key=lambda b: (b.section, b.created_at, b.id))
        if b.is_active and not b.is_archived
        and (not wanted_types or _type_value(b) in wanted_types)
        and (not wanted_sections or b.section in wanted_sections)
    ]
    return MemoryPack(
        pack_id=str(ctx.id),
        name=ctx.name,
        description=ctx.description,
        objective=ctx.intent.objective,
        success_criteria=list(ctx.intent.success_criteria),
        constraints=list(ctx.intent.constraints),
        core_memory=ctx.core_memory,
        bullets=pack_bullets,
    )


# ── Import ─────────────────────────────────────────────────────────────────


async def _embed(llm: LLMAdapter, text: str) -> list[float] | None:
    try:
        return await llm.embed(text)
    except Exception as exc:  # embeddings are repairable; never block a sync
        logger.warning("Pack import embedding failed: %s", exc)
        return None


def _plan(
    req: ImportPackRequest, existing: list[Bullet], current_core: str,
) -> tuple[list[tuple[PackBullet, Bullet | None]], list[Bullet], int, bool]:
    """Diff a pack against previously imported bullets.

    Returns (changes, removals, unchanged_count, core_changes) where each change
    pairs a pack bullet with the local bullet it updates (None = add).
    """
    pack = req.pack
    by_origin = {
        b.origin: b for b in existing
        if _from_pack(b.origin, pack.pack_id) and b.is_active
    }
    changes: list[tuple[PackBullet, Bullet | None]] = []
    unchanged = 0
    seen: set[str] = set()
    for pb in pack.bullets:
        origin = origin_for(pack.pack_id, pb.id)
        if origin in seen or not pb.content.strip():
            continue
        seen.add(origin)
        local = by_origin.get(origin)
        if local is None:
            changes.append((pb, None))
        elif (local.content != pb.content or local.section != pb.section
              or _type_value(local) != pb.bullet_type.value or local.is_archived):
            # An archived copy is restored: the pack still carries this memory.
            changes.append((pb, local))
        else:
            unchanged += 1
    removals = []
    if req.prune:
        removals = [
            b for origin, b in sorted(by_origin.items())
            if origin not in seen and not b.is_archived
        ]
    new_core = cap_core_memory(pack.core_memory) if pack.core_memory else ""
    core_changes = bool(req.import_core_memory and new_core and new_core != current_core)
    return changes, removals, unchanged, core_changes


async def import_pack(
    storage: StorageBackend,
    llm: LLMAdapter,
    context_id: str,
    req: ImportPackRequest,
    actor: str | None = None,
    lock_manager=None,  # type: ignore[no-untyped-def]
) -> ImportPackResult:
    """Sync a pack into a context as one auditable, rollback-able delta batch."""
    ctx = await storage.get_context(uuid.UUID(context_id))
    if ctx is None:
        raise ValueError(f"Context {context_id} not found")
    if req.pack.pack_id == context_id:
        raise ValueError("A context cannot import its own pack")

    def summarize(plan) -> ImportPackResult:  # type: ignore[no-untyped-def]
        changes, removals, unchanged, _ = plan
        return ImportPackResult(
            context_id=context_id,
            pack_id=req.pack.pack_id,
            added=sum(1 for _, local in changes if local is None),
            updated=sum(1 for _, local in changes if local is not None),
            removed=len(removals),
            unchanged=unchanged,
            dry_run=req.dry_run,
        )

    async def current_plan(reader=storage):  # type: ignore[no-untyped-def]
        existing = await reader.list_bullets(context_id, include_archived=True)
        current = await reader.get_context(uuid.UUID(context_id))
        return _plan(req, existing, current.core_memory if current else "")

    plan = await current_plan()
    result = summarize(plan)
    if req.dry_run or not (plan[0] or plan[1] or plan[3]):
        return result

    # Provider calls happen before the transaction, as in the commit path; the
    # plan is recomputed inside it and reuses them.
    embeddings: dict[str, list[float] | None] = {}

    async def embed_needed(changes) -> None:  # type: ignore[no-untyped-def]
        for pb, local in changes:
            if (local is None or local.content != pb.content) and pb.content not in embeddings:
                embeddings[pb.content] = await _embed(llm, pb.content)

    await embed_needed(plan[0])

    async def apply() -> ImportPackResult:
        async with capacity_checked_transaction(storage, context_id) as tx:
            # Re-plan inside the transaction (the database's own lock, so it
            # also holds across server processes): a concurrent import of the
            # same pack may have landed since the first plan, and must not be
            # duplicated.
            locked_plan = await current_plan(tx)
            changes, removals, _, core_changes = locked_plan
            locked_result = summarize(locked_plan)
            if not (changes or removals or core_changes):
                return locked_result
            await embed_needed(changes)  # only when the plan changed under us
            batch, salience_by_id = _build_batch(req, context_id, changes, removals,
                                                 core_changes, embeddings)
            for _, local in changes:
                if local is not None and local.is_archived:
                    await tx.restore_bullet(context_id, local.id)
            applied = await DeltaEngine(tx).apply_batch(batch)
            for bullet_id, (salience, confidence) in salience_by_id.items():
                bullet = await tx.get_bullet(bullet_id)
                if bullet is not None:
                    bullet.salience = salience
                    bullet.confidence = confidence
                    await tx.update_bullet(bullet)
            who = f" by {actor}" if actor else ""
            await tx.add_activity(uuid.UUID(context_id), Activity(
                agent_id=IMPORT_AGENT_ID,
                action_type=ActionType.CONTEXT_MERGED,
                summary=(
                    f"Imported memory pack '{req.pack.name}' ({req.pack.pack_id}){who}: "
                    f"+{locked_result.added} ~{locked_result.updated} "
                    f"-{locked_result.removed}"
                ),
                delta_batch_id=applied.id,
            ))
        locked_result.delta_batch_id = applied.id
        return locked_result

    if lock_manager is not None:
        async with lock_manager.acquire(context_id):
            return await apply()
    return await apply()


def _build_batch(
    req: ImportPackRequest,
    context_id: str,
    changes: list[tuple[PackBullet, Bullet | None]],
    removals: list[Bullet],
    core_changes: bool,
    embeddings: dict[str, list[float] | None],
) -> tuple[DeltaBatch, dict[str, tuple[float, float]]]:
    operations: list[DeltaOperation] = []
    salience_by_id: dict[str, tuple[float, float]] = {}
    source = f"pack:{req.pack.pack_id}"
    for pb, local in changes:
        content_changed = local is None or local.content != pb.content
        embedding = embeddings.get(pb.content) if content_changed else None
        if local is None:
            bullet_id = str(uuid.uuid4())[:8]
            operations.append(DeltaOperation(
                op_type=DeltaOpType.ADD_BULLET,
                target_id=bullet_id,
                section=pb.section,
                content=pb.content,
                bullet_type=pb.bullet_type.value,
                embedding=embedding,
                confidence=pb.confidence,
                reasoning=f"Imported from memory pack '{req.pack.name}'",
                source=DeltaSource.USER,
                agent_id=IMPORT_AGENT_ID,
                session_id=source,
                origin=origin_for(req.pack.pack_id, pb.id),
            ))
            salience_by_id[bullet_id] = (pb.salience, pb.confidence)
        else:
            operations.append(DeltaOperation(
                op_type=DeltaOpType.UPDATE_BULLET,
                target_id=local.id,
                section=pb.section,
                content=pb.content,
                bullet_type=pb.bullet_type.value,
                embedding=embedding,
                reasoning=f"Updated from memory pack '{req.pack.name}'",
                source=DeltaSource.USER,
                agent_id=IMPORT_AGENT_ID,
                session_id=source,
            ))
    for bullet in removals:
        operations.append(DeltaOperation(
            op_type=DeltaOpType.REMOVE_BULLET,
            target_id=bullet.id,
            reasoning=f"No longer present in memory pack '{req.pack.name}'",
            source=DeltaSource.USER,
            agent_id=IMPORT_AGENT_ID,
            session_id=source,
        ))
    if core_changes:
        operations.append(DeltaOperation(
            op_type=DeltaOpType.UPDATE_CORE_MEMORY,
            target_id=context_id,
            content=cap_core_memory(req.pack.core_memory),
            reasoning=f"Core memory imported from memory pack '{req.pack.name}'",
            source=DeltaSource.USER,
            agent_id=IMPORT_AGENT_ID,
            session_id=source,
        ))

    batch = DeltaBatch(
        context_id=context_id, operations=operations,
        trigger=f"pack_import:{req.pack.pack_id}",
    )
    return batch, salience_by_id



# ── Markdown authoring ─────────────────────────────────────────────────────

_TYPE_TAG = re.compile(
    r"^\[(fact|decision|strategy|warning|procedure|exception|principle|episodic)\]\s*",
    re.IGNORECASE,
)
_TABLE_DIVIDER = re.compile(r"^:?-{2,}:?$")
# Inline markup. Every quantifier is bounded and every class excludes its own
# delimiter, so matching stays linear on hostile input (Markdown arrives over
# the API).
_BOLD = re.compile(r"\*\*([^*\n]{1,500})\*\*|__([^_\n]{1,500})__")
_CODE = re.compile(r"`([^`\n]{1,500})`")
_LINK = re.compile(r"\[([^\[\]\n]{1,300})\]\(([^()\s]{1,1000})\)")


def _parse_heading(raw: str) -> tuple[int, str] | None:
    """``## Title ##`` -> (2, "Title"). Parsed by hand: no backtracking."""
    level = len(raw) - len(raw.lstrip("#"))
    if not 1 <= level <= 6 or len(raw) == level or not raw[level].isspace():
        return None
    return level, raw[level:].strip().rstrip("#").rstrip()


def _parse_list_item(raw: str) -> tuple[int, str, str] | None:
    """``  - text`` / ``1. text`` -> (indent, marker, text)."""
    body = raw.lstrip()
    indent = len(raw[: len(raw) - len(body)].expandtabs(4))
    if body[:1] in ("-", "*", "+"):
        marker, rest = body[0], body[1:]
    else:
        digits = len(body) - len(body.lstrip("0123456789"))
        if not 1 <= digits <= 9 or body[digits:digits + 1] not in (".", ")"):
            return None
        marker, rest = body[:digits + 1], body[digits + 1:]
    if not rest[:1].isspace():
        return None
    return indent, marker, rest.strip()


def _is_rule(stripped: str) -> bool:
    """A horizontal rule: three or more of the same ``-``, ``*`` or ``_``."""
    marks = stripped.replace(" ", "").replace("\t", "")
    return len(marks) >= 3 and marks[0] in "-*_" and marks == marks[0] * len(marks)

_SECTION_HINTS: list[tuple[re.Pattern[str], BulletType]] = [
    (re.compile(r"principle|philosoph|value|belief|voice|tone|brand", re.I), BulletType.PRINCIPLE),
    (re.compile(r"step|how[ -]to|process|procedure|onboard|checklist|playbook|workflow|setup",
                re.I), BulletType.PROCEDURE),
    (re.compile(r"decision|policy|policies|rule", re.I), BulletType.DECISION),
    (re.compile(r"warning|pitfall|avoid|don'?t|never|gotcha|mistake", re.I), BulletType.WARNING),
    (re.compile(r"strateg|tactic|tip|best practice", re.I), BulletType.STRATEGY),
]
_WARNING_LEAD = re.compile(r"^(never|don'?t|do not|avoid|warning:|caution:)\b", re.I)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:64] or "general"


def _clean_inline(text: str) -> str:
    text = _BOLD.sub(lambda m: m.group(1) or m.group(2), text)
    text = _CODE.sub(r"\1", text)
    text = _LINK.sub(r"\1 (\2)", text)
    return " ".join(text.split())


def _classify(text: str, section_type: BulletType | None, numbered: bool) -> tuple[str, BulletType]:
    tag = _TYPE_TAG.match(text)
    if tag:
        return text[tag.end():].strip(), BulletType(tag.group(1).lower())
    if _WARNING_LEAD.match(text):
        return text, BulletType.WARNING
    if section_type is not None:
        return text, section_type
    if numbered:
        return text, BulletType.PROCEDURE
    return text, BulletType.FACT


def markdown_to_pack(
    markdown: str,
    *,
    pack_id: str,
    name: str | None = None,
    description: str = "",
) -> MemoryPack:
    """Convert a Markdown document into a memory pack — no LLM involved.

    * The first ``#`` heading names the pack (unless ``name`` is given).
    * ``##``/``###`` headings become sections; section names hint the bullet
      type ("Brand philosophy" → principle, "Onboarding steps" → procedure,
      "Pitfalls" → warning, ...).
    * Each list item or paragraph becomes one bullet. Nested list items are
      folded into their parent, keeping multi-step instructions together.
    * An explicit ``[warning]``/``[decision]``/... prefix overrides the type.
    * Bullet ids are content hashes, so re-importing an edited document
      updates only what changed (removed lines are pruned on import).
    """
    title = name
    section = "general"
    section_type: BulletType | None = None
    items: list[tuple[str, str, BulletType]] = []  # (section, text, type)
    paragraph: list[str] = []
    current_item: dict[str, object] | None = None
    in_fence = False

    def flush_paragraph() -> None:
        if paragraph:
            text = _clean_inline(" ".join(paragraph))
            if text:
                content, btype = _classify(text, section_type, numbered=False)
                items.append((section, content, btype))
            paragraph.clear()

    def flush_item() -> None:
        nonlocal current_item
        if current_item is not None:
            text = _clean_inline(str(current_item["text"]))
            children = [c for c in current_item["children"] if c]  # type: ignore[union-attr]
            if children:
                text = f"{text.rstrip(':')}: " + "; ".join(children)
            if text:
                content, btype = _classify(text, section_type, bool(current_item["numbered"]))
                items.append((section, content, btype))
            current_item = None

    table_header: list[str] | None = None
    lines = markdown.splitlines()
    if lines and lines[0].strip() == "---":  # skip YAML front matter
        try:
            end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
            lines = lines[end + 1:]
        except StopIteration:
            pass

    for raw in lines:
        if raw.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        heading = _parse_heading(raw)
        if heading:
            flush_paragraph()
            flush_item()
            level, text = heading[0], _clean_inline(heading[1])
            if level == 1 and title is None:
                title = text
                continue
            section = slugify(text)
            section_type = next((t for rx, t in _SECTION_HINTS if rx.search(text)), None)
            continue
        stripped = raw.strip()
        if _is_rule(stripped):  # horizontal rule: a break, not content
            flush_paragraph()
            flush_item()
            table_header = None
            continue
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1:
            flush_paragraph()
            flush_item()
            cells = [_clean_inline(c) for c in stripped[1:-1].split("|")]
            if all(_TABLE_DIVIDER.match(c) for c in cells if c) and any(cells):
                continue  # |---|---| divider row
            if table_header is None:
                table_header = cells  # first row names the columns
                continue
            pairs = [
                f"{head}: {cell}" if head else cell
                for head, cell in zip(table_header, cells, strict=False) if cell
            ]
            if pairs:
                content, btype = _classify("; ".join(pairs), section_type, False)
                items.append((section, content, btype))
            continue
        table_header = None
        item = _parse_list_item(raw)
        if item:
            flush_paragraph()
            indent, marker, text = item
            if indent >= 2 and current_item is not None:
                current_item["children"].append(_clean_inline(text))  # type: ignore[union-attr]
                continue
            flush_item()
            current_item = {"text": text, "numbered": marker[0].isdigit(), "children": []}
            continue
        if not raw.strip():
            flush_paragraph()
            flush_item()
            continue
        if current_item is not None and raw.startswith((" ", "\t")):
            current_item["text"] = f"{current_item['text']} {raw.strip()}"
            continue
        flush_item()
        if raw.lstrip().startswith(">"):
            raw = raw.lstrip()[1:]
        paragraph.append(raw.strip())
    flush_paragraph()
    flush_item()

    bullets: list[PackBullet] = []
    seen: set[str] = set()
    for sec, content, btype in items:
        digest = hashlib.sha256(f"{sec}\n{content.casefold()}".encode()).hexdigest()[:12]
        if digest in seen:
            continue
        seen.add(digest)
        salience = 0.7 if btype in (BulletType.PRINCIPLE, BulletType.DECISION,
                                     BulletType.WARNING) else 0.6
        bullets.append(PackBullet(
            id=digest, content=content, section=sec, bullet_type=btype,
            salience=salience, confidence=0.9,
        ))
    return MemoryPack(
        pack_id=pack_id,
        name=title or pack_id,
        description=description,
        bullets=bullets,
    )
