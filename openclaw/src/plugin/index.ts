// Knowledge Fabric memory for OpenClaw.
//
// One OpenClaw install is one person's memory: one KF memory collection.
// KF's context block and recall before a turn, the turn sent to KF after it,
// and KF's memory tools, only in turns OpenClaw says the owner started. A
// scheduled job the owner set up can read memory.

import { createHash, randomBytes } from "node:crypto";
import { appendFileSync, closeSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { definePluginEntry, type OpenClawPluginApi } from "openclaw/plugin-sdk/plugin-entry";
import { isCronSessionKey, isIncognitoSessionKey, isSubagentSessionKey } from "openclaw/plugin-sdk/routing";
import { textResult } from "openclaw/plugin-sdk/tool-results";
import { DEFAULT_BASE_URL, KFClient, KFError, type Message } from "../client/kf.js";
import { isSessionStart, isSilentReply, ownWords, recalled, rules, shownBefore, USER_MEMORY_OPEN, userMemory, WRITE_TOOLS } from "./render.js";

export const ID = "sarvam-knowledge-fabric";
const API_KEY_ENV = "SARVAM_KNOWLEDGE_FABRIC_API_KEY";
const CREATE_TIMEOUT_MS = 3_000;
const CONTEXT_TIMEOUT_MS = 3_000;
const CONTEXT_WAIT_MS = 1_000; // how long a turn waits for the context block
const CONTEXT_MAX_AGE_MS = 10 * 60_000; // a session that starts later gets a block fetched again
const BREAKER_FAILURES = 2;
const BREAKER_COOLDOWN_MS = 30_000;
const RETRY_AFTER_MAX_MS = 300_000;
const QUERY_MIN_CHARS = 3;
const TOOL_TIMEOUT_MS = 10_000;
const QUERY_MAX_CHARS = 2_000;
const SPOOL_MAX_BYTES = 8 << 20;
const SPOOL_MAX_AGE_MS = 7 * 24 * 3600 * 1000;
const LOCK_STALE_MS = 5_000;
const FLUSH_MAX = 20; // kept turns resent after one turn
const RUNS_MAX = 500;
const READ_TOOL = "memory_find";

type BundledTool = { name: string; description: string; parameters: Record<string, unknown> };
type Audience = { kind: string; agentId?: string } | undefined;
type Turn = { sessionId: string; messages: Message[] };
type Kept = Turn & { keptAt?: number };

// KF's memory tools: a copy of KF's MCP tools/list.
const TOOLS = JSON.parse(readFileSync(new URL("../../tools.json", import.meta.url), "utf8")) as BundledTool[];

type Config = {
  apiKey: string;
  baseUrl: string;
  collectionId: string;
  userNames: string[];
  recallLimit: number;
  recallTimeoutMs: number;
  timeZone: string;
  memoryTools: boolean;
};

function readConfig(raw: Record<string, unknown> = {}): Config {
  const names = Array.isArray(raw.userNames) ? raw.userNames : String(raw.userNames ?? "").split(",");
  return {
    apiKey: String(raw.apiKey ?? process.env[API_KEY_ENV] ?? "").trim(),
    baseUrl: String(raw.baseUrl ?? "") || DEFAULT_BASE_URL,
    collectionId: String(raw.collectionId ?? "").trim(),
    userNames: names.map((n) => String(n).trim()).filter(Boolean),
    recallLimit: clamp(Number(raw.recallLimit) || 5, 1, 20),
    recallTimeoutMs: clamp(Number(raw.recallTimeoutMs) || 1_500, 500, 5_000),
    timeZone: String(raw.timeZone ?? "").trim(),
    memoryTools: raw.memoryTools !== false,
  };
}

type ToolCtx = {
  memoryAudience?: Audience;
  agentId?: string;
  sessionKey?: string;
  senderIsOwner?: boolean;
  messageChannel?: string;
  runId?: string;
};

/** A session of one person, as far as its key says: not a group or channel, an
 * incognito session, a subagent's (its answer goes back to whoever started it) or a cron job's. */
function privateSession(key = ""): boolean {
  if (isIncognitoSessionKey(key) || isSubagentSessionKey(key) || isCronSessionKey(key)) return false;
  return !/:(group|channel):/.test(key);
}

/** `session.groupScope: "main"`, globally or on a binding, puts a group's messages into the main session. */
function groupsShareMain(config: unknown): boolean {
  const c = config as { session?: { groupScope?: string }; bindings?: { session?: { groupScope?: string } }[] } | undefined;
  const bindings = Array.isArray(c?.bindings) ? c.bindings : [];
  return c?.session?.groupScope === "main" || bindings.some((b) => b?.session?.groupScope === "main");
}

/** A turn a person started: not a cron job, heartbeat or other run of OpenClaw's own, and not another session's message. */
function userTurn(ctx: { trigger?: string; inputProvenance?: { kind?: string } }): boolean {
  return ctx.trigger === "user" && (ctx.inputProvenance?.kind ?? "external_user") === "external_user";
}

type Stamped = { provenance?: { kind?: string }; __openclaw?: { senderIsOwner?: boolean } } | null;

const kindOf = (message: unknown) => (message as Stamped)?.provenance?.kind;

/** A message a person sent: OpenClaw stamps it with no provenance. A kind it may add later is not stored as theirs. */
function fromPerson(message: unknown): boolean {
  return (kindOf(message) ?? "external_user") === "external_user";
}

/** A user message OpenClaw wrote itself (a system event, a cron reminder, a subagent's
 * report, "continue from the transcript"), which it marks as not the owner's. */
function hostWritten(message: unknown): boolean {
  return kindOf(message) === "internal_system" || kindOf(message) === "inter_session";
}

/** Someone other than the owner has spoken in this session, so what is put in its prompt reaches them too.
 * A kind OpenClaw may add later counts as someone. */
function othersPresent(messages: readonly unknown[]): boolean {
  return messages.some((m) => !hostWritten(m) && (m as Stamped)?.__openclaw?.senderIsOwner === false);
}

function textOf(message: unknown): string {
  const content = (message as { content?: unknown } | null)?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((b) => (b?.type === "text" && typeof b.text === "string" ? b.text : ""))
    .filter(Boolean)
    .join("\n");
}

/** A message as the model is sent it: OpenClaw keeps what a hook prepended apart from the person's text. */
function modelText(message: unknown): string {
  const projected = (message as { __openclaw?: { modelPromptProjection?: { text?: unknown } } } | null)?.__openclaw
    ?.modelPromptProjection?.text;
  return typeof projected === "string" ? projected : textOf(message);
}

/** The person's last message and the agent's last reply after it, as KF messages. */
export function lastTurn(messages: readonly unknown[], sessionId: string, metadata: Record<string, string>): Message[] {
  const role = (i: number) => (messages[i] as { role?: unknown } | null)?.role;
  let user = -1;
  for (let i = messages.length - 1; i >= 0 && user < 0; i--) {
    if (role(i) === "user" && fromPerson(messages[i]) && ownWords(textOf(messages[i]))) user = i;
  }
  if (user < 0 || isSessionStart(ownWords(textOf(messages[user])))) return [];
  // A message OpenClaw marks as someone else's is not the owner's to remember.
  if ((messages[user] as { __openclaw?: { senderIsOwner?: boolean } }).__openclaw?.senderIsOwner === false) return [];
  let agent = -1;
  for (let i = messages.length - 1; i > user && agent < 0; i--) {
    if (role(i) === "assistant" && textOf(messages[i]).trim()) agent = i;
  }
  if (agent >= 0 && isSilentReply(textOf(messages[agent]))) agent = -1;
  const now = Date.now();
  const build = (i: number, kfRole: Message["role"], text: string, fallbackAt: number): Message => {
    const stamp = Number((messages[i] as { timestamp?: unknown }).timestamp);
    const at = Number.isFinite(stamp) && stamp > 0 ? stamp : fallbackAt;
    // The same id on a resend, so KF stores the message once.
    const id = createHash("sha256").update(`${sessionId}\0${kfRole}\0${at}\0${text}`).digest("hex").slice(0, 32);
    return { id, role: kfRole, text, occurred_at: at, metadata };
  };
  const out = [build(user, "user", ownWords(textOf(messages[user])), now)];
  if (agent >= 0) out.push(build(agent, "agent", textOf(messages[agent]).trim(), now + 1));
  return out;
}

function withoutCollection(schema: Record<string, unknown>): Record<string, unknown> {
  const { collection_id: _drop, ...properties } = (schema.properties ?? {}) as Record<string, unknown>;
  const required = ((schema.required ?? []) as string[]).filter((r) => r !== "collection_id");
  return { ...schema, properties, required };
}

function clamp(value: number, low: number, high: number): number {
  return Math.min(Math.max(value, low), high);
}

type Kind = "read" | "send";

/** Stops calling a KF that is down: two failures in a row, then no call for 30 s
 * and one probe. Reads (recall, context, tools) and sends are counted apart, so
 * sends that work do not hide a recall that does not. A refused key or a missing
 * collection turns all of memory off until restart. */
class Breaker {
  private failures = { read: 0, send: 0 };
  private openUntil = { read: 0, send: 0 };
  private down = { read: false, send: false };
  latched = false;

  constructor(private readonly warn: (message: string) => void) {}

  allows(kind: Kind): boolean {
    return !this.latched && Date.now() >= this.openUntil[kind];
  }

  succeeded(kind: Kind): void {
    this.failures[kind] = 0;
    this.down[kind] = false;
  }

  failed(kind: Kind, err: unknown): void {
    const status = err instanceof KFError ? err.status : 0;
    if (status === 401 || status === 403 || status === 404) {
      if (!this.latched) this.warn(`KF refused the key or the collection (${status}); memory is off`);
      this.latched = true;
    } else if (status === 429 && (err as KFError).retryAfter) {
      // The limit is the key's: every kind of call waits.
      const until = Date.now() + Math.min((err as KFError).retryAfter * 1_000, RETRY_AFTER_MAX_MS);
      this.openUntil = { read: until, send: until };
    } else if (status === 0 || status === 429 || status >= 500) {
      if (++this.failures[kind] < BREAKER_FAILURES) return;
      this.openUntil[kind] = Date.now() + BREAKER_COOLDOWN_MS;
      // Once per outage, not once per probe.
      if (!this.down[kind]) this.warn(`KF is not answering ${kind} calls (${describe(err)}); they are paused and retried every 30 s`);
      this.down[kind] = true;
    }
  }
}

function savedCollectionId(config: unknown): string {
  const id = (config as Record<string, any> | undefined)?.plugins?.entries?.[ID]?.config?.collectionId;
  return typeof id === "string" ? id.trim() : "";
}

export function register(api: OpenClawPluginApi): void {
  const config = readConfig(api.pluginConfig);
  const log = api.logger;
  // Claim the memory slot. OpenClaw builds the rules into the system prompt with the
  // turn's real tool list: without the memory tools (not the owner) there are none.
  api.registerMemoryCapability({
    promptBuilder: ({ availableTools }) => {
      const tools = TOOLS.map((t) => t.name).filter((name) => availableTools.has(name));
      return tools.includes(READ_TOOL) ? rules(tools).split("\n") : [];
    },
  });
  if (!config.apiKey) {
    log.warn(`${ID}: no API key (plugin config apiKey or ${API_KEY_ENV}); memory is off`);
    return;
  }
  let kf: KFClient;
  try {
    kf = new KFClient(config.baseUrl, config.apiKey);
  } catch (err) {
    log.warn(`${ID}: ${describe(err)}; memory is off`);
    return;
  }
  const breaker = new Breaker((message) => log.warn(`${ID}: ${message}`));
  let timeZone = config.timeZone;
  try {
    if (timeZone) new Intl.DateTimeFormat("en", { timeZone });
  } catch {
    // KF refuses a collection whose zone it does not know.
    log.warn(`${ID}: timeZone is not an IANA time zone name; left out`);
    timeZone = "";
  }
  // Asked for on first use: OpenClaw also loads a plugin where it has no runtime (its CLI help).
  let dir = "";
  const stateDir = () => (dir ||= join(api.runtime.state.resolveStateDir(), ID));
  const spoolFile = () => join(stateDir(), "unsent.jsonl");
  // Turns OpenClaw let read memory, by run: the owner's own. Only these are stored and may change memory.
  const ownerRuns = new Set<string>();
  // Runs whose tools OpenClaw built for the owner, whether the tools are given or not (memoryTools false).
  const offeredRuns = new Set<string>();
  const remember = (runs: Set<string>, runId: string) => {
    if (runs.size >= RUNS_MAX) runs.delete(runs.values().next().value as string);
    runs.add(runId);
  };
  const said = new Set<string>();
  const once = (message: string) => {
    if (said.has(message)) return;
    said.add(message);
    log.warn(`${ID}: ${message}`);
  };
  const pending = new Set<Turn>(); // taken from a turn, neither sent nor kept yet
  let context: { text: string; at: number } | undefined; // one block for the collection, whatever the session
  let fetching: Promise<void> | undefined;
  let created = config.collectionId; // "" until a first run has made the collection
  let collection: Promise<string> | undefined;
  let sending: Promise<void> = Promise.resolve();
  let stopped = false;

  // Whole or not at all, and readable by the owner only.
  const writePrivate = (file: string, text: string) => {
    const tmp = `${file}.${process.pid}.tmp`;
    try {
      writeFileSync(tmp, text, { mode: 0o600 });
      renameSync(tmp, file);
    } catch (err) {
      rmSync(tmp, { force: true });
      throw err;
    }
  };

  // The configured collection, else a new one whose id is saved to the plugin's
  // config: the state dir does not outlive a one-shot run. An existing collection
  // is reused only by its id: an API key names an org, not a person.
  const collectionId = (): Promise<string> => {
    // A KF that is down or refuses the key is not asked again on every turn.
    if (!created && !collection && !breaker.allows("send")) return Promise.resolve("");
    collection ??= (async () => {
      // Another process (a one-shot run beside the Gateway) may have made it since this one started.
      created ||= savedCollectionId(api.runtime.config.current?.());
      if (created) return created;
      const name = `openclaw-${randomBytes(4).toString("hex")}`;
      // Kept from here on, saved or not: a config that cannot be written must not mean a new collection every turn.
      try {
        created = await kf.createCollection(name, config.userNames, timeZone, CREATE_TIMEOUT_MS);
        breaker.succeeded("send");
      } catch (err) {
        breaker.failed("send", err);
        throw err;
      }
      log.info(`${ID}: created memory collection ${created}`);
      try {
        await api.runtime.config.mutateConfigFile({
          afterWrite: { mode: "none", reason: "memory collection id saved" },
          mutate: (draft) => {
            const theirs = savedCollectionId(draft);
            if (theirs) {
              created = theirs; // saved first by another process: one memory, not two
              return;
            }
            const plugins = ((draft as Record<string, any>).plugins ??= {});
            const entry = ((plugins.entries ??= {})[ID] ??= {});
            entry.config = { ...entry.config, collectionId: created };
          },
        });
      } catch (err) {
        log.warn(`${ID}: could not save collectionId ${created} to the config (${describe(err)}); set it there yourself`);
      }
      return created;
    })().catch((err) => {
      collection = undefined;
      log.warn(`${ID}: no memory collection (${describe(err)}); memory is off for this turn`);
      return "";
    });
    return collection;
  };

  // KF's context block, fetched at most every CONTEXT_MAX_AGE_MS for all sessions
  // together. A turn waits at most CONTEXT_WAIT_MS for it; a slower answer is not
  // a failure of KF's, and the session's next turn uses it.
  const contextBlock = async (cid: string): Promise<string> => {
    const fresh = context !== undefined && Date.now() - context.at < CONTEXT_MAX_AGE_MS;
    if (!fresh && !fetching && breaker.allows("read")) {
      fetching = kf
        .context(cid, CONTEXT_TIMEOUT_MS)
        .then(
          (text) => {
            breaker.succeeded("read");
            context = { text, at: Date.now() };
          },
          (err) => {
            breaker.failed("read", err);
            log.warn(`${ID}: context unavailable (${describe(err)})`);
          },
        )
        .finally(() => (fetching = undefined));
    }
    if (!fresh && fetching) {
      await Promise.race([fetching, new Promise((done) => setTimeout(done, CONTEXT_WAIT_MS).unref())]);
    }
    return context?.text ?? "";
  };

  const spoolLines = (): string[] => {
    try {
      return readFileSync(spoolFile(), "utf8").split("\n").filter((l) => l.trim());
    } catch {
      return [];
    }
  };

  // One writer of the unsent file at a time, across processes: a Gateway and a
  // one-shot run share it. A second of waiting at most; a turn is never held up for longer.
  const locked = async (write: () => void): Promise<void> => {
    let lock = "";
    let held = false;
    try {
      lock = `${spoolFile()}.lock`;
      mkdirSync(stateDir(), { recursive: true, mode: 0o700 });
      for (let tries = 0; tries < 100 && !held; tries++) {
        try {
          closeSync(openSync(lock, "wx", 0o600));
          held = true;
        } catch (err) {
          if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
          // Left by a process that died: the work under the lock takes milliseconds.
          if (Date.now() - (statSync(lock, { throwIfNoEntry: false })?.mtimeMs ?? Date.now()) > LOCK_STALE_MS) {
            rmSync(lock, { force: true });
          }
          await new Promise((done) => setTimeout(done, 10));
        }
      }
      write();
    } catch (err) {
      // A full disk must not break a turn or the send chain.
      log.warn(`${ID}: could not write the unsent file (${describe(err)})`);
    } finally {
      if (held) rmSync(lock, { force: true });
    }
  };

  // Replace the unsent file with what `keep` returns, trimmed to the newest that fit in half the size cap.
  const rewrite = (keep: (lines: string[]) => string[]) => {
    const kept: string[] = [];
    let size = 0;
    for (const line of keep(spoolLines()).reverse()) {
      const bytes = Buffer.byteLength(line) + 1;
      if (bytes > SPOOL_MAX_BYTES / 2) continue; // one turn too large to keep; the others still are
      if (size + bytes > SPOOL_MAX_BYTES / 2) break;
      size += bytes;
      kept.push(line);
    }
    writePrivate(spoolFile(), kept.reverse().map((l) => `${l}\n`).join(""));
  };

  const keep = (turns: Turn[]) =>
    locked(() => {
      const lines = turns.map((turn) => `${JSON.stringify({ ...turn, keptAt: Date.now() } satisfies Kept)}\n`);
      appendFileSync(spoolFile(), lines.join(""), { mode: 0o600 });
      if (statSync(spoolFile()).size > SPOOL_MAX_BYTES) rewrite((all) => all);
    });
  // KF is down, or refuses the key or the collection (which the person can fix): the turn is kept.
  const keepable = (err: unknown) => !(err instanceof KFError) || err.retryable || [401, 403, 404].includes(err.status);

  // Resend kept turns, oldest first: at most FLUSH_MAX after one turn, fewer when
  // KF cannot take one now. Turns kept for more than a week are dropped, sent or not.
  const flushSpool = async (cid: string) => {
    const handled = new Set<string>();
    let sent = 0;
    for (const line of spoolLines()) {
      let turn: Kept;
      try {
        turn = JSON.parse(line) as Kept;
        if (typeof turn.sessionId !== "string" || !Array.isArray(turn.messages)) throw new Error("shape");
      } catch {
        handled.add(line);
        continue;
      }
      if (turn.keptAt !== undefined && Date.now() - turn.keptAt > SPOOL_MAX_AGE_MS) {
        handled.add(line);
        continue;
      }
      if (stopped || sent >= FLUSH_MAX || !breaker.allows("send")) break;
      sent++;
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
      } catch (err) {
        breaker.failed("send", err);
        if (keepable(err)) break;
        log.warn(`${ID}: dropped a kept turn (${describe(err)})`);
      }
      handled.add(line);
    }
    // By content, not position: another process may have added lines meanwhile.
    if (handled.size) await locked(() => rewrite((lines) => lines.filter((l) => !handled.has(l))));
  };

  // Sends go one at a time. The returned promise is the turn's own send; the
  // kept turns resent after it are not waited for by the turn.
  const deliver = (cid: string, turn: Turn): Promise<void> => {
    pending.add(turn);
    // Not kept twice: a Gateway that stops keeps what is pending itself.
    const kept = () => (pending.delete(turn) ? keep([turn]) : undefined);
    const own = sending.then(async () => {
      if (!pending.has(turn)) return false;
      // No collection yet (KF was down on a first run): kept, and sent once there is one.
      if (!cid || !breaker.allows("send")) {
        await kept();
        return false;
      }
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
      } catch (err) {
        breaker.failed("send", err);
        if (keepable(err)) await kept();
        else if (pending.delete(turn)) log.warn(`${ID}: turn not stored (${describe(err)})`);
        return false;
      }
      pending.delete(turn);
      breaker.succeeded("send");
      return true;
    });
    sending = own.then((ok) => (ok ? flushSpool(cid) : undefined)).catch(() => undefined);
    return own.then(() => undefined);
  };

  // Recall and the context block, for a turn whose final tool list has the memory
  // tools: `offered` below is then true, so OpenClaw says the owner is asking.
  // With memoryTools false, for a turn whose tools OpenClaw built for the owner.
  api.on(
    "before_prompt_build",
    async (event, ctx) => {
      const messages = event.messages ?? [];
      const owner = Boolean(ctx.runId && offeredRuns.has(ctx.runId)) && userTurn(ctx);
      const allowed = config.memoryTools ? ctx.toolAuthority?.allows(READ_TOOL) : owner;
      if (!allowed || !userTurn(ctx) || othersPresent(messages)) {
        if (owner && !allowed) once("the memory tools are not in the owner's tool list (tools.profile, tools.allow or tools.deny); memory is off");
        else if (owner) once("someone other than the owner has spoken in a session; memory is off there");
        return undefined;
      }
      if (ctx.runId) remember(ownerRuns, ctx.runId);
      const cid = created;
      if (!cid) {
        // A first run: the collection is made off the turn's path, and it has nothing to recall yet.
        void collectionId();
        return undefined;
      }
      const query = ownWords(event.currentUserMessage ?? event.prompt ?? "").slice(0, QUERY_MAX_CHARS);
      // OpenClaw keeps what a hook prepends with its user message and sends it again with
      // every later request, until a compaction drops it: the context block goes in once.
      const sent = messages.map(modelText);
      const recall = async () => {
        // OpenClaw's own /new prompt, too short to search on, or KF is down: no call.
        if (isSessionStart(query) || query.replace(/\s/g, "").length < QUERY_MIN_CHARS || !breaker.allows("read")) return [];
        try {
          const found = await kf.recall(cid, query, {
            k: config.recallLimit,
            sessionId: ctx.sessionId,
            timeoutMs: config.recallTimeoutMs,
          });
          breaker.succeeded("read");
          return found;
        } catch (err) {
          breaker.failed("read", err);
          log.debug?.(`${ID}: recall skipped (${describe(err)})`);
          return [];
        }
      };
      const hasContext = sent.some((text) => text.includes(USER_MEMORY_OPEN));
      // Without the tools OpenClaw builds no rules into the system prompt: they go in once, as the block does.
      const ruleText = config.memoryTools ? "" : rules([]);
      const hasRules = !ruleText || sent.some((text) => text.includes(ruleText));
      const [block, memories] = await Promise.all([hasContext ? "" : contextBlock(cid), recall()]);
      try {
        ctx.toolAuthority?.assertActive();
      } catch {
        return undefined;
      }
      // A memory the conversation already shows is not shown again: it would be paid for on every later request.
      // An empty recall has nothing to deduplicate against the transcript.
      const recallBlock = memories.length ? recalled(memories, `${block}\n${shownBefore(sent)}`) : "";
      const text = [hasRules ? "" : ruleText, userMemory(block), recallBlock]
        .filter(Boolean)
        .join("\n\n");
      return text ? { prependContext: text } : undefined;
    },
    { requiresToolAuthority: true },
  );

  api.on("agent_end", async (event, ctx) => {
    // Only a turn the hook above let read memory is stored.
    if (!ctx.runId || !ownerRuns.delete(ctx.runId) || !event.success) return;
    const sessionId = ctx.sessionId ?? ctx.sessionKey;
    if (!sessionId) return;
    const platform = ctx.channel ?? ctx.messageProvider;
    const messages = lastTurn(event.messages ?? [], sessionId, { source: "openclaw", ...(platform ? { platform } : {}) });
    if (!messages.length) return;
    await deliver(await collectionId(), { sessionId, messages });
  });

  // What is not yet known to be sent is kept, and sent after the next start. A
  // send that was under way may still arrive: KF stores a message once, by its id.
  api.on("gateway_stop", async () => {
    stopped = true;
    const turns = [...pending];
    pending.clear();
    if (turns.length) await keep(turns);
  });

  /** A memory tool is offered only when OpenClaw says the requester is the owner, in a session of theirs
   * alone. A scheduled job's own session gets the tools that read: OpenClaw marks a job not set up by
   * the owner as not the owner's, and says nothing about one that is. */
  const offered = (ctx: ToolCtx, writes: boolean): boolean => {
    const key = ctx.sessionKey ?? "";
    const job = isCronSessionKey(key) && !isIncognitoSessionKey(key) && !isSubagentSessionKey(key);
    if (job ? writes || ctx.senderIsOwner === false : ctx.senderIsOwner !== true || !privateSession(key)) return false;
    // Nothing tells a group from a direct chat once groups share the main session.
    if (!job && ctx.messageChannel && ctx.messageChannel !== "webchat" && groupsShareMain(api.runtime.config.current?.())) return false;
    const audience = ctx.memoryAudience;
    return !audience || (audience.kind === "owner-private" && (!ctx.agentId || !audience.agentId || audience.agentId === ctx.agentId));
  };

  for (const tool of TOOLS) {
    const writes = (WRITE_TOOLS as readonly string[]).includes(tool.name);
    api.registerTool(
      (ctx) => {
        if (!offered(ctx, writes)) return null;
        // OpenClaw builds a run's tools before its prompt.
        if (tool.name === READ_TOOL && ctx.runId) remember(offeredRuns, ctx.runId);
        if (!config.memoryTools) return null;
        return {
          name: tool.name,
          label: tool.name,
          description: tool.description,
          parameters: withoutCollection(tool.parameters),
          async execute(_toolCallId: string, params: Record<string, unknown>) {
            const refuse = (error: string) => textResult(JSON.stringify({ error }), {});
            // A cron job or heartbeat in the owner's session can read memory, never change it.
            if (writes && !(ctx.runId && ownerRuns.has(ctx.runId))) return refuse("memory can be changed only in a turn the user started");
            const cid = await collectionId();
            // A KF known to be down is not waited for inside the model's loop.
            if (!cid || !breaker.allows("read")) return refuse("memory is not reachable right now");
            ctx.assertMemoryAudienceCurrent?.();
            if (writes) ctx.assertInvocationCurrent?.();
            try {
              // The model never picks the collection.
              const text = await kf.callTool(tool.name, { ...params, collection_id: cid }, TOOL_TIMEOUT_MS);
              breaker.succeeded("read");
              return textResult(text, {});
            } catch (err) {
              if (err instanceof KFError && (err.retryable || err.status === 401)) breaker.failed("read", err);
              // No answer is not a no: KF may have made the change.
              const late = writes && err instanceof KFError && err.status === 0 ? "; the change may still have been saved" : "";
              return refuse(`${err instanceof KFError ? err.message : "memory failed"}${late}`);
            }
          },
        };
      },
      { name: tool.name },
    );
  }
}

/** An error for the log: a status and a code, never a response body or user text. */
function describe(err: unknown): string {
  if (!(err instanceof KFError)) return err instanceof Error ? err.name : "error";
  // Without a status the words are this plugin's own (which network error), not KF's.
  return err.status ? `${err.status} ${err.code}`.trim() : `${err.code}: ${err.message}`;
}

export default definePluginEntry({
  id: ID,
  name: "Sarvam Knowledge Fabric Memory",
  description: "Sarvam Knowledge Fabric memory: recall before each turn, each turn sent for extraction, and memory tools.",
  register,
});
