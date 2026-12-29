# Sarvam Knowledge Fabric memory for OpenClaw

An OpenClaw memory plugin (`kind: "memory"`, id `sarvam-knowledge-fabric`). One OpenClaw install is one
person's memory, kept in one KF memory collection of its own.

- **Before each turn** (`before_prompt_build`) it adds the memory rules and KF's context block to the
  system prompt, and memories recalled for your message as a `<recalled-memories>` block.
- **After each turn** (`agent_end`) it sends your message and the agent's final reply to KF, which
  extracts memories in the background.
- **Tools**: KF's `memory_find`, `memory_read`, `memory_write`, `memory_modify`, `memory_delete`.

## Install

Until it is on ClawHub, build and install the packed plugin:

```bash
cd openclaw && npm ci --ignore-scripts && npm run build && npm pack
openclaw plugins install ./sarvam-sarvam-knowledge-fabric-0.1.0.tgz --force --accept-capabilities
```

(Linking the checkout with `--link` loads but fails at run time: install the tarball.)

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

## Config

| Key | Default | |
|---|---|---|
| `apiKey` | `SARVAM_KNOWLEDGE_FABRIC_API_KEY` | KF API key |
| `baseUrl` | `https://api.sarvam.ai/knowledge-fabric` | KF's URL; `https` only (plain `http` for a KF on this machine) |
| `collectionId` | created on first use | paste an existing id to reuse a memory, e.g. from another machine |
| `userNames` | | names you go by, full name first (set when the collection is created) |
| `recallLimit` | `5` | memories recalled per turn |
| `recallTimeoutMs` | `1500` | a slower recall is skipped for that turn; kept between 500 and 5000 |

A collection is reused only by its id: an API key belongs to an org, so two people on one key each
get their own. The created id is saved to the plugin's `collectionId` in your OpenClaw config.

## When Knowledge Fabric is slow or down

The agent answers without memory; nothing here blocks a turn for long.

- The first turn ever does not wait for the collection to be made; it gets the memory rules only.
- Recall has one deadline for the whole call. A turn waits at most 1 second for the context block; one
  that arrives later is used from the next turn. A memory tool has 10 seconds.
- In a long session the context block is fetched again every 10 minutes, in the background.
- After two failed calls in a row, Knowledge Fabric is not called for 30 seconds. Reads (recall, the
  context block, tools) and sends are counted apart, so one can pause while the other goes on. A 429 is
  waited out for as long as its `Retry-After` says, up to 5 minutes.
- If the collection id cannot be saved to the OpenClaw config, the log says so with the id; set
  `collectionId` yourself, or the next start makes a new collection.
- A refused key or a missing collection turns memory off until the Gateway restarts, and turns are kept
  on disk until you fix it.
- Redirects are never followed.

## Who gets memory

One memory per OpenClaw install, for its owner. The owner's own sessions read and write it:

- A group or channel session gets no memory at all: nothing read, nothing stored, no tools.
- Once someone other than the owner has spoken in a session, nothing of the owner's goes into its prompt.
- A memory tool is not offered when OpenClaw says the requester is not the owner.
- A message OpenClaw marks as sent by someone else is not stored.
- Incognito sessions get no memory, and neither does a session OpenClaw marks as not the owner's
  (its `memoryAudience`, when it provides one).
- Cron, heartbeat and subagent runs read memory but store nothing and get no write tools. A cron or
  heartbeat run, and OpenClaw's own `/new` prompt, get the context block but no recall: nobody asked anything.

**If other people can message your agent directly**, give each of them their own session (OpenClaw's
`session.dmScope: "per-channel-peer"`). Two cases are not covered:

- OpenClaw does not tell a plugin who sent the message a prompt is being built for, only who sent the
  earlier ones. So someone else's first message in a direct session can still be answered with your memory
  in the prompt.
- In a session you share with someone, memory that went into the prompt before they spoke stays in the
  transcript.

## What is sent to KF

For each of your turns: your message and the agent's final reply, with the session id. Not tool calls
or tool output, not the context OpenClaw wraps around a chat-platform message (sender and conversation
details), and not its "say nothing" replies (`NO_REPLY`, `HEARTBEAT_OK`). A memory already shown in the
conversation is not recalled into it again, since OpenClaw sends every earlier recall block with each
request. Turns KF could not take are kept in `<state dir>/sarvam-knowledge-fabric/unsent.jsonl`
(readable by you only) and sent with a later turn. A turn still unsent after 7 days is deleted, and the
file is capped at 8 MiB.

## Layout

`src/client` talks to KF; `src/plugin` is the OpenClaw entry and hooks, and calls it.

## Development

```bash
npm ci --ignore-scripts
npm run typecheck && npm test && npm run build
```

Tests stub `fetch` and the plugin API; type-checking runs against the real `openclaw` SDK.
