// Knowledge Fabric memory for OpenClaw.
//
// One OpenClaw install is one person's memory: one KF memory collection.
// Recall before each turn, the turn sent to KF after it, KF's context block
// and memory tools, in every session except incognito ones and those OpenClaw
// marks as not the owner's (`memoryAudience`, when it gives one).

import { createHash, randomBytes } from "node:crypto";
import { appendFileSync, closeSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { definePluginEntry, type OpenClawPluginApi } from "openclaw/plugin-sdk/plugin-entry";
import { isCronSessionKey, isIncognitoSessionKey, isSubagentSessionKey } from "openclaw/plugin-sdk/routing";
import { textResult } from "openclaw/plugin-sdk/tool-results";
import { DEFAULT_BASE_URL, KFClient, KFError, type Message } from "../client/kf.js";
import { earlierRecalls, isSessionStart, isSilentReply, ownWords, recalled, rules, userMemory, WRITE_TOOLS } from "./render.js";

export const ID = "sarvam-knowledge-fabric";
const API_KEY_ENV = "SARVAM_KNOWLEDGE_FABRIC_API_KEY";
const CREATE_TIMEOUT_MS = 3_000;
const CONTEXT_TIMEOUT_MS = 3_000;
const CONTEXT_WAIT_MS = 1_000; // how long a turn waits for the context block
const CONTEXT_MAX_AGE_MS = 10 * 60_000; // a session can last for days: the block is fetched again after this
const BREAKER_FAILURES = 2;
const BREAKER_COOLDOWN_MS = 30_000;
const RETRY_AFTER_MAX_MS = 300_000;
const QUERY_MIN_CHARS = 3;
const TOOL_TIMEOUT_MS = 10_000;
const QUERY_MAX_CHARS = 2_000;
const SPOOL_MAX_BYTES = 8 << 20;
const SPOOL_MAX_AGE_MS = 7 * 24 * 3600 * 1000;
const LOCK_STALE_MS = 5_000;
const SESSIONS_MAX = 200;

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
  };
}

type Ctx = { memoryAudience?: Audience; agentId?: string; sessionKey?: string; trigger?: string; senderIsOwner?: boolean };

// A group or channel session, by the key OpenClaw builds for one: agent:<id>:<platform>:group|channel:<peer>.
const SHARED_SESSION = /^agent:[^:]+:[^:]+:(group|channel):/;

/** Memory may be read: the owner's own session. Never a group or channel, an incognito
 * session, a requester OpenClaw says is not the owner, or an audience that is not theirs
 * (OpenClaw often gives no audience). */
function readable(ctx: Ctx): boolean {
  if (isIncognitoSessionKey(ctx.sessionKey) || SHARED_SESSION.test(ctx.sessionKey ?? "")) return false;
  if (ctx.senderIsOwner === false) return false;
  const audience = ctx.memoryAudience;
  if (!audience) return true;
  return audience.kind === "owner-private" && (!ctx.agentId || !audience.agentId || audience.agentId === ctx.agentId);
}

/** Someone other than the owner has spoken in this session, so what is put in its prompt reaches them too. */
function othersPresent(messages: readonly unknown[]): boolean {
  return messages.some((m) => (m as { __openclaw?: { senderIsOwner?: boolean } } | null)?.__openclaw?.senderIsOwner === false);
}

/** Memory may be written: a person's own turn, not a cron, heartbeat or subagent run. */
function writable(ctx: Ctx): boolean {
  if (!readable(ctx) || ctx.trigger === "cron" || ctx.trigger === "heartbeat") return false;
  return !isCronSessionKey(ctx.sessionKey) && !isSubagentSessionKey(ctx.sessionKey);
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

/** The last user message and the agent's last reply after it, as KF messages. */
export function lastTurn(messages: readonly unknown[], sessionId: string, source: string): Message[] {
  const role = (i: number) => (messages[i] as { role?: unknown } | null)?.role;
  let user = -1;
  for (let i = messages.length - 1; i >= 0 && user < 0; i--) {
    if (role(i) === "user" && ownWords(textOf(messages[i]))) user = i;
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
    return { id, role: kfRole, text, occurred_at: at, metadata: { source } };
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
  // Claim the memory slot; recall and capture run from the hooks below.
  api.registerMemoryCapability({});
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
  const stateDir = join(api.runtime.state.resolveStateDir(), ID);
  const spoolFile = join(stateDir, "unsent.jsonl");
  const contexts = new Map<string, { text: string; at: number }>();
  const fetching = new Map<string, Promise<void>>();
  let created = config.collectionId; // "" until a first run has made the collection
  let collection: Promise<string> | undefined;
  let sending: Promise<void> = Promise.resolve();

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
        created = await kf.createCollection(name, config.userNames, CREATE_TIMEOUT_MS);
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

  // The session's context block. A turn waits at most CONTEXT_WAIT_MS for the
  // first one; a slower answer is not a failure of KF's and is used from the next
  // turn, as is a block fetched again because the cached one is old.
  const contextFor = async (cid: string, sessionKey: string): Promise<string> => {
    const cached = contexts.get(sessionKey);
    const fresh = cached !== undefined && Date.now() - cached.at < CONTEXT_MAX_AGE_MS;
    if (!fresh && !fetching.has(sessionKey) && breaker.allows("read")) {
      const fetched = kf.context(cid, CONTEXT_TIMEOUT_MS).then(
        (text) => {
          breaker.succeeded("read");
          contexts.delete(sessionKey);
          if (contexts.size >= SESSIONS_MAX) contexts.delete(contexts.keys().next().value as string);
          contexts.set(sessionKey, { text, at: Date.now() });
        },
        (err) => {
          breaker.failed("read", err);
          log.warn(`${ID}: context unavailable (${describe(err)})`);
        },
      );
      fetching.set(sessionKey, fetched.finally(() => fetching.delete(sessionKey)));
    }
    const pending = fetching.get(sessionKey);
    if (!cached && pending) {
      await Promise.race([pending, new Promise((done) => setTimeout(done, CONTEXT_WAIT_MS).unref())]);
    }
    return contexts.get(sessionKey)?.text ?? "";
  };

  const spoolLines = (): string[] => {
    try {
      return readFileSync(spoolFile, "utf8").split("\n").filter((l) => l.trim());
    } catch {
      return [];
    }
  };

  // One writer of the unsent file at a time, across processes: a Gateway and a
  // one-shot run share it. A second of waiting at most; a turn is never held up for longer.
  const locked = async (write: () => void): Promise<void> => {
    const lock = `${spoolFile}.lock`;
    let held = false;
    try {
      mkdirSync(stateDir, { recursive: true, mode: 0o700 });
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
    writePrivate(spoolFile, kept.reverse().map((l) => `${l}\n`).join(""));
  };

  const keep = (turn: Turn) =>
    locked(() => {
      const kept: Kept = { ...turn, keptAt: Date.now() };
      appendFileSync(spoolFile, `${JSON.stringify(kept)}\n`, { mode: 0o600 });
      if (statSync(spoolFile).size > SPOOL_MAX_BYTES) rewrite((lines) => lines);
    });
  // KF is down, or refuses the key or the collection (which the person can fix): the turn is kept.
  const keepable = (err: unknown) => !(err instanceof KFError) || err.retryable || [401, 403, 404].includes(err.status);

  // Resend kept turns, oldest first, until KF cannot take one now. Turns kept
  // for more than a week are dropped, sent or not.
  const flushSpool = async (cid: string) => {
    const handled = new Set<string>();
    let blocked = false;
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
      if (blocked || !breaker.allows("send")) {
        blocked = true;
        continue;
      }
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
      } catch (err) {
        breaker.failed("send", err);
        if (keepable(err)) {
          blocked = true;
          continue;
        }
        log.warn(`${ID}: dropped a kept turn (${describe(err)})`);
      }
      handled.add(line);
    }
    // By content, not position: another process may have added lines meanwhile.
    if (handled.size) await locked(() => rewrite((lines) => lines.filter((l) => !handled.has(l))));
  };

  const deliver = (cid: string, turn: Turn): Promise<void> => {
    sending = sending.then(async () => {
      // No collection yet (KF was down on a first run): kept, and sent once there is one.
      if (!cid || !breaker.allows("send")) return keep(turn);
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
      } catch (err) {
        breaker.failed("send", err);
        if (keepable(err)) await keep(turn);
        else log.warn(`${ID}: turn not stored (${describe(err)})`);
        return;
      }
      breaker.succeeded("send");
      await flushSpool(cid);
    });
    return sending;
  };

  api.on("before_prompt_build", async (event, ctx) => {
    if (!readable(ctx) || othersPresent(event.messages ?? [])) return undefined;
    const tools = TOOLS.map((t) => t.name).filter((name) => ctx.toolNames?.includes(name));
    const cid = created;
    if (!cid) {
      // A first run: the collection is made off the turn's path, and it has nothing to recall yet.
      void collectionId();
      return { prependSystemContext: rules(tools) };
    }
    const sessionKey = ctx.sessionKey ?? ctx.sessionId ?? "";
    const query = ownWords(event.currentUserMessage ?? event.prompt ?? "").slice(0, QUERY_MAX_CHARS);
    // A heartbeat, a cron run and OpenClaw's own /new prompt are not the person asking something.
    const asked = ctx.trigger !== "heartbeat" && ctx.trigger !== "cron" && !isCronSessionKey(ctx.sessionKey) && !isSessionStart(query);
    const recall = async () => {
      // Nothing asked, too short to search on, or KF is down: no call.
      if (!asked || query.replace(/\s/g, "").length < QUERY_MIN_CHARS || !breaker.allows("read")) return [];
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
    const [context, memories] = await Promise.all([contextFor(cid, sessionKey), recall()]);
    try {
      ctx.assertMemoryAudienceCurrent?.();
    } catch {
      return undefined;
    }
    // A memory an earlier turn's block already shows is not shown again: it would be paid for on every later request.
    const shown = earlierRecalls((event.messages ?? []).map(modelText));
    const block = recalled(memories, `${context}\n${shown}`);
    return {
      prependSystemContext: [rules(tools), userMemory(context)].filter(Boolean).join("\n\n"),
      ...(block ? { prependContext: block } : {}),
    };
  });

  api.on("agent_end", async (event, ctx) => {
    if (!event.success || !writable(ctx)) return;
    const sessionId = ctx.sessionId ?? ctx.sessionKey;
    if (!sessionId) return;
    const messages = lastTurn(event.messages ?? [], sessionId, "openclaw");
    if (!messages.length) return;
    const cid = await collectionId();
    try {
      ctx.assertMemoryAudienceCurrent?.();
    } catch {
      return;
    }
    await deliver(cid, { sessionId, messages });
  });

  api.on("session_end", (event, ctx) => {
    for (const key of [ctx.sessionKey, event.sessionKey, ctx.sessionId, event.sessionId]) {
      if (key) contexts.delete(key);
    }
  });

  for (const tool of TOOLS) {
    const writes = (WRITE_TOOLS as readonly string[]).includes(tool.name);
    api.registerTool(
      (ctx) => {
        if (!(writes ? writable(ctx) : readable(ctx))) return null;
        return {
          name: tool.name,
          label: tool.name,
          description: tool.description,
          parameters: withoutCollection(tool.parameters),
          async execute(_toolCallId: string, params: Record<string, unknown>) {
            const cid = await collectionId();
            // A KF known to be down is not waited for inside the model's loop.
            if (!cid || !breaker.allows("read")) {
              return textResult(JSON.stringify({ error: "memory is not reachable right now" }), {});
            }
            ctx.assertMemoryAudienceCurrent?.();
            if (writes) ctx.assertInvocationCurrent?.();
            try {
              // The model never picks the collection.
              const text = await kf.callTool(tool.name, { ...params, collection_id: cid }, TOOL_TIMEOUT_MS);
              breaker.succeeded("read");
              return textResult(text, {});
            } catch (err) {
              if (err instanceof KFError && (err.retryable || err.status === 401)) breaker.failed("read", err);
              return textResult(JSON.stringify({ error: err instanceof KFError ? err.message : "memory failed" }), {});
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
