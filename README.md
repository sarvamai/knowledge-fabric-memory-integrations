# Knowledge Fabric memory integrations

Plugins and adapters that give agent harnesses Knowledge Fabric (KF) memory. KF does the work: it
stores each conversation, extracts memories in the background and answers recall. Each integration
here is a thin client that calls KF at the right points in its harness.

| Folder | Harness | Status |
|---|---|---|
| [`hermes/`](hermes/) | [Hermes Agent](https://github.com/NousResearch/hermes-agent) memory provider | v0.1 |
| [`openclaw/`](openclaw/) | [OpenClaw](https://github.com/openclaw/openclaw) memory plugin | v0.1 |

## How every integration maps to KF

| Harness moment | KF route |
|---|---|
| Session start: what the agent knows about the user | `GET /api/v1/collections/:id/context` |
| Before each turn: memories for the user's message | `POST /api/v1/collections/:id/recall` |
| After each turn: the user's and the agent's messages | `POST /api/v1/collections/:id/messages` |
| The model asks for more, or the user asks to save, change or forget | KF's memory MCP tools (`/mcp/memory`) |

Recall and the context block fail soft: when KF is slow or down the agent answers without memory.
Turns KF couldn't take are kept on disk and sent later.

## Conventions

- One folder per harness. Inside it, `src/client` talks to KF and `src/plugin` is the harness glue, which
  calls the client; `tests` sits beside `src`, and `release_jobs` is added with the first release script.
- A client is shared between harnesses once two of them use the same language.
- No dependencies beyond the language's standard library where the harness pins its own (Hermes).
- Tests run without the harness or KF: each folder has stand-ins for both.
- Tool names and descriptions are KF's, unchanged (each integration's `tools.json` is a copy of KF's MCP
  tools/list; refresh them when KF changes the tools).

The `Dockerfile` is the org template's; CI's security scan reads it.
