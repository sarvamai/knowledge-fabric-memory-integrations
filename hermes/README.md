# Knowledge Fabric memory for Hermes Agent

A Hermes memory provider (`memory.provider: knowledge-fabric`). One Hermes profile is one person's
memory, kept in one KF memory collection of its own (`hermes-<profile>-<random>`).

- **Before each turn** it recalls memories for your message and adds them as a `<recalled-memories>` block.
- **After each turn** it sends your message and the agent's reply to KF, which extracts memories in the background.
- **System prompt**: the memory rules and KF's context block (who you are, rules, recent memories).
- **Tools**: KF's `memory_find`, `memory_read`, `memory_write`, `memory_modify`, `memory_delete`.

## Install

Until it is in the Hermes plugin catalog, install the folder by hand:

```bash
git clone https://github.com/sarvamai/knowledge-fabric-memory-integrations
cp -r knowledge-fabric-memory-integrations/hermes/src ~/.hermes/plugins/knowledge-fabric
hermes memory setup        # pick knowledge-fabric
```

Setup asks for your KF API key (saved to `$HERMES_HOME/.env` as `KNOWLEDGE_FABRIC_API_KEY`), the names
you go by, and, if you talk to Hermes on a messaging platform, your ids there. It then creates your
memory collection.

To use the same memory on another machine or after a reinstall, give setup the `collection_id` from the
first machine's config. A collection is only ever reused by its id: an API key belongs to an org, so two
people on one key each get their own.

## Config

`$HERMES_HOME/knowledge-fabric/config.json`:

| Key | Default | |
|---|---|---|
| `base_url` | `https://api.sarvam.ai/knowledge-fabric` | KF's URL |
| `collection_id` | set by setup | your memory collection; paste an existing id to reuse one |
| `user_names` | | names you go by, full name first (set when the collection is created) |
| `owner_ids` | | messaging platforms: your ids as `platform:id`, e.g. `telegram:123456` |
| `recall_limit` | `5` | memories recalled per turn |
| `recall_timeout_seconds` | `1.5` | a slower recall is skipped for that turn |
| `memory_tools` | `true` | offer KF's memory tools |

## Who gets memory

- On the CLI, TUI, desktop and ACP: always.
- On messaging platforms: only you (`owner_ids`), and only in a direct chat (Hermes' `chat_type` is `dm`). Anyone else, and every group
  chat, gets Hermes without memory: nothing of theirs is stored and none of yours is shown.
- Subagents and cron runs read memory but store nothing and get no write tools.

## What is sent to KF

Every turn of yours in a chat that has memory: your message and the agent's reply, with the session id
and the platform name. Not tool calls or tool output. Turns KF could not take are kept in
`$HERMES_HOME/knowledge-fabric/unsent.jsonl` (readable by you only) and sent by a later turn; so are
turns still unsent when Hermes exits.

## Layout

`src/` is the folder Hermes installs: `src/client` talks to KF, `src/plugin` is the provider and calls it.

## Development

```bash
uv run --python 3.12 --with pytest --with ruff --no-project -- sh -c 'ruff check . && pytest -q'
```

Tests use a fake KF server and stand-ins for the Hermes modules, so they need neither. With Hermes on
`PYTHONPATH` they run against the real modules instead.
