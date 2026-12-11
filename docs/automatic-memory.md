# Automatic memory

Before 0.6 memory was opt-in per turn: the model had to remember to call
`engram_commit`, and the user often had to say "save this to Engram". In an
Engram project it is now automatic. Recall happens before the model answers,
and the conversation is saved after it does, with no tool call and no prompt
needed.

How it works depends on where your agent runs:

| Surface | Recall | Capture | Setup |
|---|---|---|---|
| **Claude Code** | Hooks inject memory at session start and with each prompt | Hooks save the transcript in the background | `engram init --claude` |
| **Claude Desktop / other MCP clients** | Server instructions tell the model to recall first | Instructions tell the model to save as it goes | Run the MCP bridge inside a project, or set `ENGRAM_CONTEXT_ID` |
| **ChatGPT** | GPT instructions + `recallMemory` action / MCP connector | `saveMemory` marked non-consequential so it runs without a confirmation prompt | [docs/chatgpt.md](chatgpt.md) |
| **Your own agent (SDK)** | `memory.recall()` before the model call | `MemorySession` buffers and commits | `engram.session(...)` |
| **OpenAI function calling** | `system_prompt()` + proactive tool descriptions | Same | `get_engram_tools(default_context_id=…)` |

Claude Code hooks and the SDK session are deterministic: the host does the
work, so nothing depends on the model deciding to call a tool. The MCP and
ChatGPT paths rely on instructions the model follows reliably, but they are
still the model's choice.

## Engram projects

A project is any directory with a `.engram.json` file (found by walking up
from the working directory, like `.git`):

```json
{
  "context_id": "26bf5593-9402-402d-8cb7-38b3695a8cb6",
  "server": "http://localhost:5820",
  "name": "Acme",
  "auto": {
    "recall_on_start": true,
    "recall_on_prompt": true,
    "capture": true,
    "min_capture_chars": 1200,
    "start_token_budget": 2000,
    "prompt_token_budget": 800
  }
}
```

`engram init` creates the context and the file. Commit the file so teammates
and CI share the project memory. `ENGRAM_CONTEXT_ID` and `ENGRAM_API_URL`
override it, and `ENGRAM_API_KEY` / `ENGRAM_ACTOR` are read from the
environment, never from the file.

## Claude Code

```bash
cd my-project
engram init --claude                 # new context, hooks and MCP for this project
engram init --claude --link <team-context-id>   # also recall the team playbook
engram install claude                # (re)install hooks in an existing project
```

This writes `.claude/settings.local.json` (your machine only). Use
`--portable` to write `.claude/settings.json` with plain `engram` commands
that teammates can commit. Existing hooks and settings are preserved, and
re-running replaces Engram's hooks instead of duplicating them (switching
between the two modes moves the hooks rather than installing them twice).

It also registers the MCP server in `.mcp.json`. Without `--portable` that
entry holds the path of your own Python, so don't commit it; with
`--portable` it uses the plain `engram` command and is safe to share.

| Hook | What happens |
|---|---|
| `SessionStart` | Recalls project and linked team memory (goals, decisions, conventions, pitfalls) and adds it as context; also after `/clear` and `/compact`. |
| `UserPromptSubmit` | Recalls memory relevant to the prompt and injects it only when it contains something the model hasn't been shown this session (the injected block then repeats the relevant memories together). Skips short prompts and slash commands. |
| `Stop` | When ≥ `min_capture_chars` of new conversation has built up, commits it in a detached background process. |
| `PreCompact`, `SessionEnd` | Flushes what is pending before context is compacted or the session ends. |

What gets saved is the user and assistant text only. Tool calls, tool output,
thinking, subagent chatter and Engram's own injected memory are dropped,
secrets are redacted, and long transcripts are split into chunks. The server's
Reflector then extracts durable insights (not a transcript dump) and dedupes
them against what is already known.

The hooks never get in your way. Outside an Engram project they do nothing.
Recall has an 8-second timeout. Commits run in the background, so the session
never waits on the LLM. Every error is swallowed and logged to
`~/.cache/engram/claude-code/hooks.log`. If the server is down, nothing
breaks: unsaved text stays pending and goes with the next successful flush
in that session. After repeated server errors the hooks wait longer between
attempts (up to an hour). Text still unsaved when a session ends while the
server is unreachable is not retried later.

With hooks installed, the MCP server runs in `ENGRAM_MCP_CAPTURE=hooks` mode.
Its instructions tell Claude that saving is automatic, so it doesn't also
commit the same conversation by hand. Claude still uses `engram_recall` for
deeper lookups and `engram_decide` for explicit decisions.

## MCP (Claude Desktop, Cursor, ChatGPT connectors, …)

The MCP server now ships instructions that clients show to the model. In
short: recall first, save as you go, don't ask permission, don't narrate
memory operations, and never save secrets. When the bridge runs inside an
Engram project (or with `ENGRAM_CONTEXT_ID` set), `context_id` becomes
optional in every tool, so the model can't pick the wrong context.

Recall results include a `materialization_id` receipt. Passing it back on the
next commit with an outcome reinforces memories that helped and weakens ones
that didn't.

The server also serves MCP over streamable HTTP at `/mcp` (on by default
when the `mcp` extra is installed; `ENGRAM_MCP_HTTP=false` disables it). Point
any remote-MCP client at `http://<host>:5820/mcp`. No separate bridge process
is needed.

## Your own agent: `MemorySession`

```python
from engram.sdk.client import Engram

async with Engram(url="http://localhost:5820") as engram:
    async with engram.session(context_id, agent_id="support-bot") as memory:
        for user_message in conversation:
            context = await memory.recall(user_message)       # memory for the prompt
            reply = await llm(system=SYSTEM + context, user=user_message)
            memory.add("user", user_message)
            memory.add("assistant", reply)
            await memory.maybe_flush()                         # commits past min_chars
        memory.set_outcome("success")
    # on exit: remaining text is committed with the outcome
    # (an exception inside the block is recorded as "failure")
```

`add_messages()` accepts OpenAI/Anthropic-style message lists and keeps only
user/assistant text. Secrets are redacted by default (`redact=False` to
opt out). Memory errors are logged rather than raised (`raise_errors=True` to
opt out), and unsaved text is kept for the next attempt.

## OpenAI function calling

```python
from engram.integrations.openai_tools import EngramToolHandler, get_engram_tools, system_prompt

tools = get_engram_tools(default_context_id=ctx)        # context_id optional, proactive wording
handler = EngramToolHandler(engram, default_context_id=ctx)
messages = [{"role": "system", "content": MY_PROMPT + "\n\n" + system_prompt(ctx)}, ...]
```

Tool failures come back to the model as `{"error": ...}` instead of raising.

## Keeping memory tidy: auto-consolidation

Automatic capture means more commits. Set `ENGRAM_AUTO_CONSOLIDATE_EVERY=20`
to run a consolidation pass (decay, dedup, schema formation, archiving) in the
background after every 20 commits to a context. Runs never overlap for the
same context and never slow down commits. The default `0` keeps
consolidation manual (`POST /contexts/{id}/consolidate`).

## Privacy

`engram.redact.redact_secrets` runs on everything the hooks and
`MemorySession` capture. It strips private keys, provider API keys (OpenAI,
Anthropic, AWS, GitHub, Slack, Google, Engram), JWTs, bearer tokens, passwords
in URLs, and `password=` / `api_key: …`-style assignments. It is a safety net,
not a guarantee. Set `"capture": false` in `.engram.json` for projects whose
conversations must never leave the machine, and remove anything already saved
with `POST /contexts/{id}/invalidate` or a purge.
