"""The ``engram`` command line.

``engram`` with no arguments (or ``engram serve``) starts the server, as in
earlier releases. Other commands talk to a running server:

    engram init [--claude]          make this directory an Engram project
    engram status                   show the project, server and context
    engram link <context-id>        recall a team context with this project
    engram unlink <context-id>
    engram recall "query"           print recalled memory
    engram remember "text"          commit text to project memory
    engram pack export [<ctx>] [-o file.json]
    engram pack import <file|url> [--into <ctx> | --new]
    engram pack markdown <file.md> [--into <ctx>] [--pack-id ID]
    engram install claude           (re)install Claude Code hooks + MCP
    engram hook <event>             Claude Code hook entry point (internal)
    engram mcp                      run the MCP stdio server

Connection settings come from ``.engram.json`` and the environment:
ENGRAM_API_URL, ENGRAM_API_KEY, ENGRAM_ACTOR, ENGRAM_CONTEXT_ID.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from engram.project import (
    DEFAULT_SERVER,
    PROJECT_FILE,
    ProjectConfig,
    find_project_file,
    load_project,
    read_project_file,
)


class CLIError(Exception):
    pass


def _server(args: argparse.Namespace, project: ProjectConfig | None) -> str:
    return (getattr(args, "server", None) or os.environ.get("ENGRAM_API_URL")
            or (project.server if project else DEFAULT_SERVER))


def _client(server: str):  # type: ignore[no-untyped-def]
    from engram.sdk.client import Engram

    return Engram(url=server, api_key=os.environ.get("ENGRAM_API_KEY"), timeout=180.0)


def _require_project() -> ProjectConfig:
    project = load_project()
    if project is None:
        found = find_project_file()
        if found is not None:
            raise CLIError(f"{found} is not a valid {PROJECT_FILE}; fix it or run "
                           "`engram init --force`.")
        raise CLIError(f"No {PROJECT_FILE} found here or above. Run `engram init` first.")
    return project


def _context_arg(value: str | None) -> str:
    if value and value != ".":
        return value
    return _require_project().context_id


async def _http_error(exc: Exception) -> CLIError:
    import httpx

    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = exc.response.text
        return CLIError(f"Server returned {exc.response.status_code}: {detail}")
    if isinstance(exc, httpx.TransportError):
        return CLIError(f"Cannot reach the Engram server ({exc}). Is `engram serve` running?")
    return CLIError(str(exc))


# ── Commands ───────────────────────────────────────────────────────────────


async def cmd_init(args: argparse.Namespace) -> None:
    root = Path(args.dir).resolve()
    path = root / PROJECT_FILE
    if path.exists() and not args.force and not args.claude:
        raise CLIError(f"{path} already exists (use --force to recreate, --claude to add hooks)")
    # Read the committed file itself: ENGRAM_CONTEXT_ID / ENGRAM_API_URL are a
    # developer's personal overrides and must not be written into it.
    existing: ProjectConfig | None = None
    if path.exists():
        try:
            existing = read_project_file(path)
        except (OSError, ValueError, TypeError) as exc:
            if not args.force:
                raise CLIError(f"{path} is not valid ({exc}); use --force to recreate") from exc
    server = _server(args, existing)
    async with _client(server) as engram:
        if args.context_id:
            ctx = await engram.get_context(args.context_id)
            context_id, name = str(ctx.id), ctx.name
        elif existing is not None and not args.force:
            context_id, name = existing.context_id, existing.name
        else:
            name = args.name or root.name
            ctx = await engram.create_context(
                name=name,
                intent={
                    "objective": args.objective or f"Project memory for {name}",
                    "success_criteria": [],
                },
                linked_context_ids=args.link or [],
            )
            context_id = str(ctx.id)
            print(f"Created context '{name}' ({context_id})")
        if args.link and (args.context_id or (existing is not None and not args.force)):
            for shared in args.link:
                await engram.link_context(context_id, shared)
    config = existing if (existing and not args.force) else ProjectConfig(
        context_id=context_id, server=args.server or server, name=name,
    )
    config.context_id, config.name = context_id, name
    if args.server:
        config.server = args.server
    config.save(path)
    print(f"Wrote {path} (commit it so your team shares this project memory)")
    if args.claude:
        _install_claude(root, config, portable=args.portable)


def _install_claude(root: Path, config: ProjectConfig, portable: bool) -> None:
    from engram.integrations.claude_code import install_hooks, install_mcp, remove_hooks

    names = ("settings.json", "settings.local.json")
    settings = root / ".claude" / names[0 if portable else 1]
    other = root / ".claude" / names[1 if portable else 0]
    changed = install_hooks(settings, portable=portable)
    print(f"{'Installed' if changed else 'Already installed'} Claude Code hooks in {settings}")
    # Hooks in both files would run twice (and capture everything twice).
    if remove_hooks(other):
        print(f"Removed the earlier Engram hooks from {other}")
    try:
        import mcp  # noqa: F401
    except ImportError:
        print("MCP extra not installed; skipped .mcp.json (pip install 'engram-contextdb[mcp]')")
        return
    mcp_path = root / ".mcp.json"
    changed = install_mcp(mcp_path, config.context_id, portable=portable)
    verb = "Registered" if changed else "Already registered"
    print(f"{verb} the Engram MCP server in {mcp_path}")


async def cmd_install(args: argparse.Namespace) -> None:
    project = _require_project()
    if project.path is not None:
        # The committed file, not this shell's ENGRAM_CONTEXT_ID override:
        # the context id is written into the shared .mcp.json.
        project = read_project_file(project.path)
    _install_claude(project.root or Path.cwd(), project, portable=args.portable)


async def cmd_status(args: argparse.Namespace) -> None:
    project = load_project()
    server = _server(args, project)
    print(f"Project file: {project.path if project and project.path else '(none)'}")
    print(f"Server:       {server}")
    async with _client(server) as engram:
        health = (await engram._client.get("/health")).json()
        print(f"Server:       ok (v{health.get('version')})")
        if project is None:
            return
        ctx = (await engram.get_context(project.context_id)).raw
        stats = await engram.get_health(project.context_id)
        sharing = ctx.get("sharing", {})
        print(f"Context:      {ctx['name']} ({ctx['id']})")
        print(f"Memories:     {stats['active_bullets']} active, "
              f"{stats['archived_bullets']} archived, {stats['total_activities']} activities")
        for linked in sharing.get("linked_context_ids", []):
            try:
                other = await engram.get_context(linked)
                print(f"Linked:       {other.name} ({linked})")
            except Exception:
                print(f"Linked:       {linked} (missing)")
        if sharing.get("maintainers"):
            print(f"Maintainers:  {', '.join(sharing['maintainers'])}")
        print(f"Auto:         {project.auto.model_dump()}")


async def cmd_link(args: argparse.Namespace) -> None:
    context_id = _context_arg(args.context)
    async with _client(_server(args, load_project())) as engram:
        if args.unlink:
            await engram.unlink_context(context_id, args.shared)
            print(f"Unlinked {args.shared}")
        else:
            shared = await engram.get_context(args.shared)
            await engram.link_context(context_id, args.shared)
            print(f"Linked '{shared.name}': its memory is now recalled with this context")


async def cmd_recall(args: argparse.Namespace) -> None:
    context_id = _context_arg(args.context)
    async with _client(_server(args, load_project())) as engram:
        result = await engram.recall_full(context_id, args.query, token_budget=args.budget)
        print(result.get("context", ""))


async def cmd_remember(args: argparse.Namespace) -> None:
    context_id = _context_arg(args.context)
    text = args.text if args.text != "-" else sys.stdin.read()
    async with _client(_server(args, load_project())) as engram:
        if args.direct:
            result = await engram.add_bullet(
                context_id, text, section=args.section, bullet_type=args.type, agent_id="cli",
            )
            print(f"Saved bullet {result['bullet_id']}")
        else:
            result = await engram.commit(context_id, agent_id="cli", content=text,
                                         content_type="document")
            print(f"Committed: +{result['bullets_added']} added, "
                  f"~{result['bullets_updated']} updated")


async def _load_pack(source: str, engram: Any) -> dict[str, Any]:
    if source.startswith(("http://", "https://")):
        import httpx

        headers = {}
        if os.environ.get("ENGRAM_PACK_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['ENGRAM_PACK_TOKEN']}"
        async with httpx.AsyncClient(timeout=60, headers=headers) as http:
            resp = await http.get(source)
            resp.raise_for_status()
            return resp.json()
    if os.path.exists(source):
        return json.loads(Path(source).read_text(encoding="utf-8"))
    # A bare context id on the same server: pull its live export.
    return await engram.export_pack(source)


async def cmd_pack(args: argparse.Namespace) -> None:
    project = load_project()
    async with _client(_server(args, project)) as engram:
        if args.pack_command == "export":
            pack = await engram.export_pack(
                _context_arg(args.context), bullet_types=args.type, sections=args.section,
            )
            text = json.dumps(pack, indent=2) + "\n"
            if args.output:
                Path(args.output).write_text(text)
                print(f"Wrote {len(pack['bullets'])} bullets to {args.output}")
            else:
                sys.stdout.write(text)
        elif args.pack_command == "import":
            if args.new and args.dry_run:
                raise CLIError("--dry-run cannot be combined with --new "
                               "(creating a context is not a dry run)")
            pack = await _load_pack(args.source, engram)
            if args.new:
                created = await engram.create_context_from_pack(
                    pack, name=args.name, maintainers=args.maintainer,
                )
                ctx, result = created["context"], created["import"]
                print(f"Created context '{ctx['name']}' ({ctx['id']})")
            else:
                result = await engram.import_pack(
                    _context_arg(args.into), pack, prune=not args.no_prune,
                    import_core_memory=args.core_memory, dry_run=args.dry_run,
                )
            _print_import(result)
        elif args.pack_command == "markdown":
            markdown = Path(args.file).read_text(encoding="utf-8")
            pack_id = args.pack_id or _markdown_pack_id(Path(args.file))
            result = await engram.import_markdown(
                _context_arg(args.into), markdown, pack_id=pack_id, name=args.name,
                prune=not args.no_prune, dry_run=args.dry_run,
            )
            _print_import(result)


def _markdown_pack_id(file: Path) -> str:
    """Default pack id for a Markdown file: its path within the project.

    The path (not just the file name) keeps ``a/playbook.md`` and
    ``b/playbook.md`` apart; otherwise importing one would prune the other.
    """
    from engram.core.packs import slugify

    resolved = file.resolve()
    project = load_project()
    for base in (project.root if project else None, Path.cwd()):
        if base is not None:
            try:
                relative = resolved.relative_to(base.resolve())
            except ValueError:
                continue
            return f"md:{slugify(str(relative.with_suffix('')))}"
    return f"md:{slugify(resolved.stem)}"


def _print_import(result: dict[str, Any]) -> None:
    prefix = "Would import" if result.get("dry_run") else "Imported"
    print(f"{prefix} pack {result['pack_id']}: +{result['added']} added, "
          f"~{result['updated']} updated, -{result['removed']} removed, "
          f"{result['unchanged']} unchanged")
    if result.get("delta_batch_id"):
        print(f"Delta batch {result['delta_batch_id']} (roll back with the deltas API)")


# ── Parser ─────────────────────────────────────────────────────────────────


def _version() -> str:
    from engram import __version__

    return __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="engram", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", help="Engram server URL (default: project or env)")
    parser.add_argument("--version", action="version", version=f"engram {_version()}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("serve", help="Run the Engram server")
    sub.add_parser("mcp", help="Run the MCP stdio server")

    p = sub.add_parser("init", help="Make a directory an Engram project")
    p.add_argument("--dir", default=".")
    p.add_argument("--name")
    p.add_argument("--objective")
    p.add_argument("--context-id", help="Use an existing context instead of creating one")
    p.add_argument("--link", action="append", metavar="CONTEXT_ID",
                   help="Link a shared team context (repeatable)")
    p.add_argument("--claude", action="store_true",
                   help="Install Claude Code hooks and MCP server for automatic memory")
    p.add_argument("--portable", action="store_true",
                   help="Write shareable settings (.claude/settings.json, bare `engram`)")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("install", help="Install integrations for this project")
    p.add_argument("target", choices=["claude"])
    p.add_argument("--portable", action="store_true")

    sub.add_parser("status", help="Show project, server and context status")

    for name, unlink in (("link", False), ("unlink", True)):
        p = sub.add_parser(name, help=f"{name.capitalize()} a shared team context")
        p.add_argument("shared", help="Shared context id")
        p.add_argument("--context", help="Context to change (default: project)")
        p.set_defaults(unlink=unlink)

    p = sub.add_parser("recall", help="Print memory relevant to a query")
    p.add_argument("query")
    p.add_argument("--context")
    p.add_argument("--budget", type=int, default=2000)

    p = sub.add_parser("remember", help="Save text to memory ('-' reads stdin)")
    p.add_argument("text")
    p.add_argument("--context")
    p.add_argument("--direct", action="store_true",
                   help="Store verbatim as one bullet (no LLM extraction)")
    p.add_argument("--section", default="general")
    p.add_argument("--type", default="fact")

    p = sub.add_parser("pack", help="Share memory as portable packs")
    pack_sub = p.add_subparsers(dest="pack_command", required=True)
    e = pack_sub.add_parser("export", help="Export a context as a pack")
    e.add_argument("context", nargs="?")
    e.add_argument("-o", "--output")
    e.add_argument("--type", action="append", help="Only these bullet types")
    e.add_argument("--section", action="append", help="Only these sections")
    i = pack_sub.add_parser("import", help="Import or pull a pack (file, URL, or context id)")
    i.add_argument("source")
    i.add_argument("--into", help="Target context (default: project)")
    i.add_argument("--new", action="store_true", help="Create a new context from the pack")
    i.add_argument("--name")
    i.add_argument("--maintainer", action="append", default=[])
    i.add_argument("--no-prune", action="store_true")
    i.add_argument("--core-memory", action="store_true", help="Also import core memory")
    i.add_argument("--dry-run", action="store_true")
    m = pack_sub.add_parser("markdown", help="Import a Markdown playbook as bullets")
    m.add_argument("file")
    m.add_argument("--into")
    m.add_argument("--pack-id")
    m.add_argument("--name")
    m.add_argument("--no-prune", action="store_true")
    m.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("hook", help="Claude Code hook entry point")
    p.add_argument("event")
    p.add_argument("job", nargs="?")
    return parser


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve" or not argv:  # bare `engram` runs the server
        from engram.server.app import main as serve

        serve()
        return
    if args.command == "hook":
        from engram.integrations.claude_code import handle_hook

        data = args.job if args.event == "_flush" else sys.stdin.read()
        sys.exit(handle_hook(args.event, data or ""))
    if args.command == "mcp":
        from engram.integrations.mcp_server import run_mcp_server

        asyncio.run(run_mcp_server())
        return
    handlers = {
        "init": cmd_init, "install": cmd_install, "status": cmd_status,
        "link": cmd_link, "unlink": cmd_link, "recall": cmd_recall,
        "remember": cmd_remember, "pack": cmd_pack,
    }
    if args.command not in handlers:
        parser.print_help()
        return

    async def run() -> None:
        try:
            await handlers[args.command](args)
        except CLIError:
            raise
        except Exception as exc:
            raise await _http_error(exc) from exc

    try:
        asyncio.run(run())
    except CLIError as exc:
        print(f"engram: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
