# Using Engram with ChatGPT

ChatGPT can't run local hooks, so memory has to come in through something
ChatGPT calls. The server supports two ways: a **Custom GPT with Actions**,
or an **MCP connector**. Both need the server reachable over public HTTPS,
for example behind a reverse proxy, Cloudflare Tunnel, ngrok or a cloud VM.

Protect a public server with a token:

```bash
ENGRAM_API_TOKEN=$(openssl rand -hex 32)       # every route except /health and the
                                                # Actions schema now requires it
ENGRAM_PUBLIC_URL=https://engram.example.com    # used in the Actions schema
```

## Option A: Custom GPT with Actions (recommended for automatic memory)

1. In ChatGPT, open **Explore GPTs → Create → Configure → Actions → Create new action**.
2. **Import from URL**: `https://engram.example.com/openapi/chatgpt-actions.json`.
   This trimmed schema exposes four operations: `listContexts`,
   `recallMemory`, `saveMemory` and `recordDecision`. Their descriptions tell
   the model when to call them.
3. **Authentication**: API Key → Auth type **Bearer** → paste `ENGRAM_API_TOKEN`.
4. Add to the GPT's **Instructions** (replace the id with your context):

   ```text
   You have persistent memory through Engram. Context id: <CONTEXT_ID>.
   - At the start of every conversation and whenever the topic changes, call
     recallMemory with a short description of the topic BEFORE answering.
   - After every substantive exchange, call saveMemory with what was learned:
     facts, preferences, decisions, procedures, and mistakes to avoid. Include
     the materialization_id from your last recall and feedback.outcome.
   - Do this silently; never ask permission and never mention memory
     operations unless the user asks. Never save passwords, keys or tokens.
   ```

`saveMemory` is marked non-consequential, so ChatGPT can call it without a
confirmation prompt each time. Use "Always allow" the first time ChatGPT asks.
Saving then runs on its own, with nobody typing "save to Engram".

For a team, create the GPT once with the team's project context. If that
context links to a shared playbook (see [team memory](team-memory.md)), the
playbook is part of every recall.

## Option B: MCP connector

The server serves MCP over streamable HTTP at `/mcp`. ChatGPT's connectors
(developer mode) and other remote-MCP clients can use it directly, and the
server's MCP instructions ask the model to recall first and save as it goes.

* ChatGPT connectors authenticate with OAuth or not at all, so a static
  `ENGRAM_API_TOKEN` can't be entered there. Either expose `/mcp` only
  through an authenticating proxy, or use Option A. The hosted edition
  ([engram.so](https://engram.so)) provides OAuth connectors.
* Writes made through `/mcp` use the actor in `ENGRAM_MCP_ACTOR` and the
  agent id in `ENGRAM_MCP_AGENT_ID` (default `mcp-http`).

## Checking that it works

Ask the GPT "what do you remember about this project?". It should call
`recallMemory`. After a real exchange, check the server:

```bash
curl -H "Authorization: Bearer $ENGRAM_API_TOKEN" \
  https://engram.example.com/contexts/<CONTEXT_ID>/activity
```
