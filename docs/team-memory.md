# Team memory

Engram 0.6 lets a team share a base of knowledge (how you onboard clients,
your brand philosophy, the steps for launching an ad campaign) while every
person, project or agent keeps its own working memory on top.

There are two ways to share, and they combine:

| | **Linked contexts** (live) | **Memory packs** (copy) |
|---|---|---|
| What it is | A project context *reads through* to one or more shared contexts at recall time | A versioned JSON snapshot of a context, imported into another |
| Freshness | Always current: edits by the maintainer show up on the next recall | Updated when you pull again (`engram pack import …`) |
| Where it works | Contexts on the same Engram server | Across servers, repos, organizations, air-gapped setups |
| Local changes | Never touch the shared context | Imported bullets live in your context; local stats (hits, salience) survive re-pulls |
| Best for | One team on one server | Distributing playbooks, templates, starter kits |

## The example: a marketing agency

Alice maintains the agency playbook. Everyone else works on client projects.

### 1. Create the shared playbook (Alice)

Write the playbook as ordinary Markdown; Engram turns it into memory bullets:

```markdown
# Agency Playbook

## Brand philosophy
- Clarity beats cleverness.
- Never promise guaranteed ROAS.

## Client onboarding
1. Send the welcome packet.
2. Book a kickoff call within 48 hours:
   - confirm budget
   - confirm KPIs

## Ad launch steps
1. Verify conversion tracking before spending.
2. [decision] Start every campaign with three creative variants.

## Pitfalls
- Launching before the pixel fires on the thank-you page.
```

```bash
export ENGRAM_ACTOR=alice
mkdir agency-playbook && cd agency-playbook
engram init --name "Agency Playbook"
# Only Alice may write to it from now on:
curl -X PATCH localhost:5820/contexts/$(jq -r .context_id .engram.json) \
  -H 'X-Engram-Actor: alice' -H 'Content-Type: application/json' \
  -d '{"maintainers": ["alice"]}'
engram pack markdown playbook.md
```

How Markdown becomes memory:

* `#` sets the pack name. `##` and `###` headings become sections.
* Each list item becomes one bullet, and nested items fold into their parent.
  Paragraphs become one bullet each. Code blocks and front matter are skipped.
* Types are inferred: numbered lists and "steps/process/how to" sections become
  `procedure`; "philosophy/principles/values/brand" sections become
  `principle`; "decisions" sections become `decision`; "pitfalls/don'ts" and
  items starting with *Never/Don't/Avoid* become `warning`. Override with a tag
  such as `- [decision] …` (`fact`, `principle`, `procedure`, `decision`,
  `warning`, `strategy`, `exception`, `episodic`).
* Re-running `engram pack markdown playbook.md` syncs edits. Changed items
  are updated and deleted items are removed (`--no-prune` keeps them).
  Unchanged items are left alone. Each sync is one delta batch you can roll
  back.

You can also add memory any other way (`engram remember`, the SDK, MCP tools,
or Alice's own agent sessions). The playbook is a normal context.

### 2. Use it in client projects (everyone)

```bash
cd acme-campaign
engram init --name "Acme" --link <playbook-context-id> --claude
```

Every recall from the Acme context now includes the playbook:

```text
<procedures>
  <concept>[Agency Playbook] Book a kickoff call within 48 hours: confirm budget; confirm KPIs</concept>
  <concept>Acme's kickoff is booked for Tuesday with Dana.</concept>
</procedures>
```

* Shared memories are ranked together with the project's own memories by
  relevance. They are labelled with the source context's name so the model knows
  where each rule comes from.
* The shared context's core memory is included too.
* Links are one level deep: if the playbook itself links to something, that
  is not pulled in, and cycles are harmless.
* Feedback from project sessions (hits, misses, reconsolidation) only touches
  the project's own bullets, so one team member's sessions never reshape the
  shared playbook.
* Pass `"include_linked": false` to `/recall` or `/materialize` to recall a
  context on its own.

Commit `.engram.json` to the project repository and teammates get the same
setup when they clone it.

Link or unlink later with `engram link <id>` / `engram unlink <id>`, or
`PATCH /contexts/{id}` with `{"linked_context_ids": [...]}`.

### 3. Distribute it as a pack (optional)

To share outside your server (another office, a client, a public template):

```bash
engram pack export <playbook-id> -o agency-playbook.json   # or GET /contexts/{id}/export
engram pack import agency-playbook.json --into <ctx>      # or POST /contexts/{id}/import
engram pack import https://example.com/agency-playbook.json --new --name "Playbook"
engram pack import <context-id-on-this-server> --into <ctx>
```

Packs are plain JSON (`"format": "engram-pack"`) with no embeddings,
usage stats or raw history, so they are safe to review in a pull request. Each
imported bullet records its origin (`<pack_id>:<bullet_id>`), so pulling a
newer version of the same pack updates changed bullets, adds new ones and
removes deleted ones without duplicating anything, while keeping your local
usage statistics. Use `--dry-run` to preview, `--core-memory` to also
replace core memory, and `--no-prune` to keep bullets the pack no longer
contains. Export can be filtered with `--type principle --type procedure` or
`--section onboarding`.

When a pack URL needs auth, set `ENGRAM_PACK_TOKEN` and it is sent as a Bearer
token.

## Maintainers and actors

`maintainers` is a list of actor names. When it is non-empty, only those
actors may write to the context. This covers commits, bullets, decisions,
invalidation, consolidation, pack imports, archive/restore/purge, rollback,
re-extraction and settings changes. Reading is never restricted. Maintainers
cannot remove themselves (to avoid lockout), and contexts without maintainers
behave exactly as before.

The actor comes from the `X-Engram-Actor` header. The SDK and CLI send
`ENGRAM_ACTOR`; the HTTP MCP endpoint uses `ENGRAM_MCP_ACTOR`.

> **Maintainers are a guardrail, not access control.** The open-source server
> has no user accounts: anyone who can reach it can send any actor name. It
> stops honest mistakes, such as an agent writing project notes into the team
> playbook. To keep people out, protect the server: bind it to localhost or
> a private network, set `ENGRAM_API_TOKEN`, or put it behind your SSO proxy.
> The hosted edition at engram.so enforces this with real accounts and teams.

## API summary

| Endpoint | Method | |
|---|---|---|
| `/contexts` | POST | `linked_context_ids`, `maintainers` accepted on create |
| `/contexts/{id}` | PATCH | Update name, description, links, maintainers |
| `/contexts/{id}/export` | GET | Export a pack (`?bullet_types=…&sections=…`) |
| `/contexts/{id}/import` | POST | Import or pull a pack: `{pack, prune, import_core_memory, dry_run}` |
| `/contexts/{id}/import-markdown` | POST | `{markdown, pack_id?, name?, prune, dry_run}` |
| `/contexts/from-pack` | POST | Create a new context from a pack: `{pack, name?, owner?, maintainers?}` |
| `/contexts/{id}/recall`, `/materialize` | POST | `include_linked` (default `true`); responses list `linked_contexts` |

SDK equivalents: `create_context(..., linked_context_ids=, maintainers=)`,
`update_context`, `link_context`, `unlink_context`, `export_pack`,
`import_pack`, `import_markdown`, `create_context_from_pack`.
