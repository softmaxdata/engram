# Changelog

## 0.6.0

### Team memory

- **Linked contexts.** A project context can link shared team contexts
  (a playbook, brand guide, SOPs). Recall includes the linked memory live,
  labelled by source; commits never copy it into the project. Links are one
  level deep.
- **Maintainers.** A context can name maintainers. Only they can change it;
  everyone else can read and link it. The `X-Engram-Actor` header identifies
  the caller. It is a guardrail against accidental edits, not authentication.
- **Memory packs.** Export a context's curated memory as a portable pack and
  import or re-pull it elsewhere. Pulls update in place, prune removed
  entries, restore archived ones and are one rollback-able delta batch.
  Markdown documents import as packs with no LLM call.

See [docs/team-memory.md](docs/team-memory.md).

### Automatic memory

- **`engram` CLI** with `init`, `install`, `status`, `link`, `recall`,
  `remember`, `pack`, `serve` and `mcp`. A bare `engram` still runs the server.
- **Claude Code hooks** (`engram init --claude`) recall memory at session
  start and on each prompt, and save the conversation in the background.
- **`.engram.json`** marks a directory as an Engram project.
- **MCP** servers now send instructions asking clients to recall and save
  without being asked. MCP is also served over streamable HTTP at `/mcp`.
- **ChatGPT.** A Custom GPT Actions schema at `/openapi/chatgpt-actions.json`.
- **`MemorySession`** in the SDK does recall and capture for your own agents.
- **Secret redaction** on everything captured automatically and on recall
  queries.
- **Background consolidation** every N commits
  (`ENGRAM_AUTO_CONSOLIDATE_EVERY`).

See [docs/automatic-memory.md](docs/automatic-memory.md) and
[docs/chatgpt.md](docs/chatgpt.md).

### Configuration

- `ENGRAM_API_TOKEN`: optional shared bearer token for every route except
  `/health` and the ChatGPT Actions schema. Set it before exposing the server.
- `ENGRAM_LLM_API_BASE`, `ENGRAM_EMBEDDING_API_BASE`: base URL for a LiteLLM
  gateway, an OpenAI-compatible server or a remote Ollama (#2).
- `ENGRAM_MCP_HTTP`, `ENGRAM_MCP_AGENT_ID`, `ENGRAM_MCP_ACTOR`,
  `ENGRAM_PUBLIC_URL`.

### Fixes

- Forgetting-curve decay was compounded when consolidation ran more than once
  a day, and was lost entirely on frequent runs. It is now measured from a
  per-context checkpoint.
- Per-context lifecycle settings (`archive_after_days`,
  `archive_salience_below`) now govern archiving; aggressive mode is never
  less aggressive than they are.
- Rolling back the same delta batch twice is a no-op, and rollbacks appear in
  the delta history.
- Re-extraction no longer duplicates insights on repeated runs.
- A context at capacity returns 409 instead of 500; an LLM provider failure
  returns 503.
- Memory text is escaped in the Claude renderer.

### Upgrade notes

- **Database.** Existing SQLite and Postgres databases are migrated in place
  at startup (new columns only). Back up first, as with any upgrade.
- **`EngramToolHandler.handle_tool_call`** now returns errors to the model as
  `{"error": ...}` JSON instead of raising. Pass `raise_errors=True` to keep
  the 0.5 behaviour.
- **Console script.** `engram` now points at the CLI. With no arguments it
  runs the server as before.
- **`mcp` extra** now requires `mcp>=1.8`.
- **Custom storage backends** keep working. Implementing
  `mark_consolidated` and `delta_batch_trigger_exists` is optional but
  recommended.
- **Docker.** The image installs the `mcp` extra, and `docker-compose.yml`
  passes the new settings through.
