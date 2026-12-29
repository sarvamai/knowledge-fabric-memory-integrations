# Sarvam Knowledge Fabric memory for Hermes Agent

A Hermes memory provider (`memory.provider: sarvam-knowledge-fabric`), built on Hermes' Python plugin SDK. One Hermes profile is one person's
memory, kept in one KF memory collection of its own (`hermes-<profile>-<random>`).

- **Before each turn** it recalls memories for your message and adds them as a `<recalled-memories>` block.
- **After each turn** it sends your message and the agent's reply to KF, which extracts memories in the background.
- **System prompt**: the memory rules and KF's context block (who you are, rules, recent memories).
- **Tools**: KF's `memory_find`, `memory_read`, `memory_write`, `memory_modify`, `memory_delete`.

## Install

Until it is in the Hermes plugin catalog, install the folder by hand:

```bash
git clone https://github.com/sarvamai/knowledge-fabric-memory-integrations
cp -r knowledge-fabric-memory-integrations/hermes/src ~/.hermes/plugins/sarvam-knowledge-fabric
hermes memory setup        # pick sarvam-knowledge-fabric
```

Setup asks for your KF API key (saved to `$HERMES_HOME/.env` as `SARVAM_KNOWLEDGE_FABRIC_API_KEY`), the names
you go by, and, if you talk to Hermes on a messaging platform, your ids there. It then creates your
memory collection.

To use the same memory on another machine or after a reinstall, give setup the `collection_id` from the
first machine's config. A collection is only ever reused by its id: an API key belongs to an org, so two
people on one key each get their own.

## Config

`$HERMES_HOME/sarvam-knowledge-fabric/config.json`:

| Key | Default | |
|---|---|---|
| `base_url` | `https://api.sarvam.ai/knowledge-fabric` | KF's URL; `https` only (plain `http` for a KF on this machine) |
| `collection_id` | set by setup | your memory collection; paste an existing id to reuse one |
| `user_names` | | names you go by, full name first (set when the collection is created) |
| `owner_ids` | | messaging platforms: your ids as `platform:id`, e.g. `telegram:123456`; an id without its platform is ignored |
| `recall_limit` | `5` | memories recalled per turn |
| `recall_timeout_seconds` | `1.5` | a slower recall is skipped for that turn; kept between 0.5 and 5 |
| `memory_tools` | `true` | offer KF's memory tools |

## When Knowledge Fabric is slow or down

The agent answers without memory; nothing here blocks a turn for long.

- Starting a session never waits for the network: the collection (on a first run) and the context
  block are fetched in the background. A block that arrives late is used from the next prompt build.
- Recall has a fixed time budget on the clock (`recall_timeout_seconds`); a memory tool has 10 seconds,
  a send 3.
- A memory already shown in the conversation is not recalled into it again: Hermes sends every earlier
  recall block with each request. The list starts over after `/new`, `/resume` or a compaction.
- After two failed calls in a row, Knowledge Fabric is not called for 30 seconds. Reads (recall, the
  context block, tools) and sends are counted apart, so one can pause while the other goes on. A 429 is
  waited out for as long as its `Retry-After` says, up to 5 minutes.
- A refused key or a missing collection turns memory off for the session, and turns are kept on disk
  until you fix it.
- A `config.json` that cannot be read (say, a stray comma) turns memory off. It is never replaced with
  defaults, since it may hold your collection id.
- Connections are kept open and reused. Redirects are never followed. An `http://` proxy in
  `HTTPS_PROXY` is used, and `NO_PROXY` is honoured.

## Who gets memory

- On the CLI, TUI, desktop and ACP: always.
- On messaging platforms: only you (`owner_ids`), and only in a direct chat (Hermes' `chat_type` is `dm`). Anyone else, and every group
  chat, gets Hermes without memory: nothing of theirs is stored and none of yours is shown.
- Subagents and cron runs read memory but store nothing and get no write tools.

## What this plugin does with your data

- **Network:** it calls one service, Sarvam's Knowledge Fabric, at `https://api.sarvam.ai/knowledge-fabric`
  (or the `base_url` you set). Nothing else is contacted, and there is no telemetry.
- **Every turn is sent:** in a chat that has memory, your message and the agent's reply go to Knowledge
  Fabric after each turn, with the session id and the platform name. It stores them and extracts memories
  from them. Tool calls and tool output are not sent.
- **Your messages are also sent for recall:** before each turn, your message is sent as a search query,
  and the memories found are added to the prompt.
- **Memory tools** send what the model passes them (a search query, or the text of a memory to save,
  change or delete) to the same service.
- **On disk:** turns Knowledge Fabric could not take, and turns still unsent when Hermes exits, are kept in
  `$HERMES_HOME/sarvam-knowledge-fabric/unsent.jsonl` (readable by you only) and sent by a later turn. A
  turn still unsent after 7 days is deleted the next time the plugin runs, and the file is capped at 8 MiB.
  If you stop using the plugin, delete that folder yourself. Your settings and collection id are in
  `config.json` beside it.
- **Credential:** your API key is stored by Hermes in `$HERMES_HOME/.env` and read through Hermes' secrets.
  Usage is billed to the key's organisation.
- **Background work:** none of its own. Turns are sent on the memory worker Hermes already runs; recall and
  the first context fetch each use a short-lived thread.

## Layout

`src/` is the folder Hermes installs: `src/client` talks to KF, `src/plugin` is the provider and calls it.

## Development

```bash
uv run --python 3.12 --with pytest==9.2.0 --with ruff==0.17.8 --no-project -- sh -c 'ruff check . && pytest -q'
```

Tests use a fake KF server and stand-ins for the Hermes modules, so they need neither. With Hermes on
`PYTHONPATH` they run against the real modules instead.
