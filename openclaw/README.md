# Sarvam Knowledge Fabric memory for OpenClaw

An OpenClaw memory plugin (`kind: "memory"`, id `sarvam-knowledge-fabric`). One OpenClaw install is one
person's memory, kept in one KF memory collection of its own.

- **Before your turn** (`before_prompt_build`) it puts KF's context block ahead of a session's first
  message, and memories recalled for each message as a `<recalled-memories>` block.
- **After your turn** (`agent_end`) it sends your message and the agent's final reply to KF, which
  extracts memories in the background.
- **Tools**: KF's `memory_find`, `memory_read`, `memory_write`, `memory_modify`, `memory_delete`.
- **Rules** for using memory go into the system prompt through OpenClaw's memory section, built from
  the tools the turn really has.

## Install

From ClawHub:

```bash
openclaw plugins install @sarvam/sarvam-knowledge-fabric --accept-capabilities
```

From source, build and install the packed plugin (linking the checkout with `--link` loads but fails
at run time):

```bash
cd openclaw && npm ci --ignore-scripts && npm run build && npm pack
openclaw plugins install ./sarvam-sarvam-knowledge-fabric-0.1.0.tgz --force --accept-capabilities
```

The plugin reads and adds to the conversation, so it declares `conversationAccess: ["read"]`;
`--accept-capabilities` approves that. Then set your key and, if you like, your names:

```json
{
  "plugins": {
    "slots": { "memory": "sarvam-knowledge-fabric" },
    "entries": {
      "sarvam-knowledge-fabric": {
        "enabled": true,
        "config": { "apiKey": "sk_...", "userNames": ["Asha Rao", "Asha"] }
      }
    }
  }
}
```

The key can instead come from `SARVAM_KNOWLEDGE_FABRIC_API_KEY` in the Gateway's environment.

Two OpenClaw settings can leave memory off without an error:

- **You are not the owner on your chat platform.** Being allowed to message the agent does not make you its
  owner. If `openclaw doctor` says "No channel command owner is configured", add your id to
  `commands.ownerAllowFrom`, e.g. `["telegram:123456789"]`. The CLI and the local Control UI need nothing.
- **A narrow tool profile.** `tools.profile` `minimal`, `coding` and `messaging` leave out this plugin's
  tools, and without `memory_find` there is no memory; the Gateway log says so once. Add them, or set
  `memoryTools` to `false`:

```json
{
  "tools": {
    "profile": "coding",
    "alsoAllow": ["memory_find", "memory_read", "memory_write", "memory_modify", "memory_delete"]
  }
}
```

## Config

| Key | Default | |
|---|---|---|
| `apiKey` | `SARVAM_KNOWLEDGE_FABRIC_API_KEY` | KF API key |
| `baseUrl` | `https://api.sarvam.ai/knowledge-fabric` | KF's URL; `https` only (plain `http` for a KF on this machine) |
| `collectionId` | created on first use | paste an existing id to reuse a memory, e.g. from another machine |
| `userNames` | | names you go by, full name first (set when the collection is created) |
| `timeZone` | KF's default | your IANA time zone, e.g. `Asia/Kolkata` (set when the collection is created) |
| `recallLimit` | `5` | memories recalled per turn |
| `recallTimeoutMs` | `1500` | a slower recall is skipped for that turn; 500 to 5000 |
| `memoryTools` | `true` | offer KF's memory tools; `false` still recalls and saves, and the memory rules go in with the context block |

A collection is reused only by its id: an API key belongs to an org, so two people on one key each
get their own. The created id is saved to the plugin's `collectionId` in your OpenClaw config.

## When Knowledge Fabric is slow or down

The agent answers without memory; nothing here blocks a turn for long.

- The first turn ever does not wait for the collection to be made; it gets the memory rules only.
- Recall has one deadline for the whole call. A turn waits at most 1 second for the context block; one
  that arrives later is used from the next turn. A memory tool has 10 seconds; a change that gets no
  answer says it may still have been saved.
- The context block is fetched once for all sessions and again after 10 minutes. A session gets it once:
  OpenClaw keeps it with the first message and resends it, so the prompt cache holds. It is put in again
  after a compaction drops it.
- After two failed calls in a row, Knowledge Fabric is not called for 30 seconds. Reads (recall, the
  context block, tools) and sends are counted apart, so one can pause while the other goes on. A 429 is
  waited out for as long as its `Retry-After` says, up to 5 minutes.
- If the collection id cannot be saved to the OpenClaw config, the log says so with the id; set
  `collectionId` yourself, or the next start makes a new collection.
- A refused key or a missing collection turns memory off until the Gateway restarts, and turns are kept
  on disk until you fix it.
- Redirects are never followed. Calls go out the way OpenClaw's do, through its proxy if you set one
  (`proxy.proxyUrl`).

## Who gets memory

One memory per OpenClaw install, for its owner, and only in a turn the owner starts. OpenClaw decides who
the owner is (`commands.ownerAllowFrom`); this plugin does not guess.

- The memory tools are offered only when OpenClaw says the sender is the owner. OpenClaw then runs the
  plugin's prompt hook with the turn's final tool list, and without `memory_find` in it nothing is
  recalled, no context block is added, the system prompt gets no memory rules and the turn is not stored.
  So a stranger's message, first or later, gets nothing. Denying `memory_find` in your tool policy turns
  memory off the same way. With `memoryTools: false` the plugin still asks OpenClaw for the tools and
  gives none, and the same answer decides.
- No memory in a group or channel session, a subagent's session (its answer goes back to whoever started
  it) or an incognito one.
- A cron job's own session gets the tools that read memory, if you set the job up (OpenClaw marks one set up
  by anyone else); nothing is recalled or stored there. Where the job delivers its answer is up to you.
- No memory for a chat-platform message while `session.groupScope` is `"main"` (globally or on a
  binding): groups then share your main session and nothing tells them from a direct chat.
- Only a turn you started counts: a heartbeat, a cron job, an event or another session's message gets no
  recall and is not stored, and the tools that change memory refuse there.
- Once someone else has spoken in a session, the plugin adds nothing more of yours to its prompt by itself.
  On your own turns there the agent still has the memory tools, and what it looks up goes into the
  conversation you share.

**If other people can message your agent directly**, set both of these:

- `session.dmScope: "per-channel-peer"`, so each of them has their own session. In a session you share with
  someone, what went into the conversation before they spoke stays in it, memory included.
- `tools.sessions.visibility: "tree"` (or `"self"`). OpenClaw's default, `"all"`, lets a session read and
  message every other one, so someone else's session could read yours, memory included, or send a message
  into it.

## What is sent to KF

For each of your turns: your message and the agent's final reply, with the session id and the platform
it came from. Not tool calls or tool output, not the context OpenClaw wraps around a chat-platform
message (sender and conversation details), not messages OpenClaw writes itself, and not its "say
nothing" replies (`NO_REPLY`, `HEARTBEAT_OK`). A memory already shown in the
conversation is not recalled into it again, since OpenClaw sends every earlier recall block with each
request. Turns KF could not take are kept in `<state dir>/sarvam-knowledge-fabric/unsent.jsonl`
(readable by you only) and sent after a later turn, 20 at a time; a turn does not wait for them. A
Gateway that stops keeps what it had not sent. A turn still unsent after 7 days is deleted, and the file
is capped at 8 MiB.

## Layout

`src/client` talks to KF; `src/plugin` is the OpenClaw entry and hooks, and calls it.

## Development

```bash
npm ci --ignore-scripts
npm run typecheck && npm test && npm run build
```

Tests stub `fetch` and the plugin API; type-checking runs against the real `openclaw` SDK.
