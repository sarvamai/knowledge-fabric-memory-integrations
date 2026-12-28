// Knowledge Fabric memory for OpenClaw.
//
// One OpenClaw install is one person's memory: one KF memory collection.
// Recall before each turn, the turn sent to KF after it, KF's context block
// and memory tools, in every session except incognito ones and those OpenClaw
// marks as not the owner's (`memoryAudience`, when it gives one).

import { createHash, randomBytes } from "node:crypto";
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { definePluginEntry, type OpenClawPluginApi } from "openclaw/plugin-sdk/plugin-entry";
import { isCronSessionKey, isIncognitoSessionKey, isSubagentSessionKey } from "openclaw/plugin-sdk/routing";
import { textResult } from "openclaw/plugin-sdk/tool-results";
import { DEFAULT_BASE_URL, KFClient, KFError, type Message } from "../client/kf.js";
import { recalled, rules, stripRecalled, userMemory, WRITE_TOOLS } from "./render.js";

export const ID = "sarvam-knowledge-fabric";
const API_KEY_ENV = "SARVAM_KNOWLEDGE_FABRIC_API_KEY";
const CONTEXT_TIMEOUT_MS = 3_000;
const TOOL_TIMEOUT_MS = 30_000;
const QUERY_MAX_CHARS = 2_000;
const SPOOL_MAX = 1_000;
const SESSIONS_MAX = 200;

type BundledTool = { name: string; description: string; parameters: Record<string, unknown> };
type Audience = { kind: string; agentId?: string } | undefined;
type Turn = { sessionId: string; messages: Message[] };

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
    recallLimit: Number(raw.recallLimit) || 5,
    recallTimeoutMs: Number(raw.recallTimeoutMs) || 1_500,
  };
}

type Ctx = { memoryAudience?: Audience; agentId?: string; sessionKey?: string; trigger?: string };

/** Memory may be read. OpenClaw often gives no audience; when it does, only the owner's counts. */
function readable(ctx: Ctx): boolean {
  if (isIncognitoSessionKey(ctx.sessionKey)) return false;
  const audience = ctx.memoryAudience;
  if (!audience) return true;
  return audience.kind === "owner-private" && (!ctx.agentId || !audience.agentId || audience.agentId === ctx.agentId);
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

/** The last user message and the agent's last reply after it, as KF messages. */
export function lastTurn(messages: readonly unknown[], sessionId: string, source: string): Message[] {
  const role = (i: number) => (messages[i] as { role?: unknown } | null)?.role;
  let user = -1;
  for (let i = messages.length - 1; i >= 0 && user < 0; i--) {
    if (role(i) === "user" && stripRecalled(textOf(messages[i]))) user = i;
  }
  if (user < 0) return [];
  // A message OpenClaw marks as someone else's is not the owner's to remember.
  if ((messages[user] as { __openclaw?: { senderIsOwner?: boolean } }).__openclaw?.senderIsOwner === false) return [];
  let agent = -1;
  for (let i = messages.length - 1; i > user && agent < 0; i--) {
    if (role(i) === "assistant" && textOf(messages[i]).trim()) agent = i;
  }
  const now = Date.now();
  const build = (i: number, kfRole: Message["role"], text: string, fallbackAt: number): Message => {
    const stamp = Number((messages[i] as { timestamp?: unknown }).timestamp);
    const at = Number.isFinite(stamp) && stamp > 0 ? stamp : fallbackAt;
    // The same id on a resend, so KF stores the message once.
    const id = createHash("sha256").update(`${sessionId}\0${kfRole}\0${at}\0${text}`).digest("hex").slice(0, 32);
    return { id, role: kfRole, text, occurred_at: at, metadata: { source } };
  };
  const out = [build(user, "user", stripRecalled(textOf(messages[user])), now)];
  if (agent >= 0) out.push(build(agent, "agent", textOf(messages[agent]).trim(), now + 1));
  return out;
}

function withoutCollection(schema: Record<string, unknown>): Record<string, unknown> {
  const { collection_id: _drop, ...properties } = (schema.properties ?? {}) as Record<string, unknown>;
  const required = ((schema.required ?? []) as string[]).filter((r) => r !== "collection_id");
  return { ...schema, properties, required };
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
  const kf = new KFClient(config.baseUrl, config.apiKey);
  const stateDir = join(api.runtime.state.resolveStateDir(), ID);
  const spoolFile = join(stateDir, "unsent.jsonl");
  const contexts = new Map<string, string>();
  let collection: Promise<string> | undefined;
  let sending: Promise<void> = Promise.resolve();

  const writePrivate = (file: string, text: string) => {
    mkdirSync(stateDir, { recursive: true });
    writeFileSync(`${file}.tmp`, text, { mode: 0o600 });
    renameSync(`${file}.tmp`, file);
  };

  // The configured collection, else a new one whose id is saved to the plugin's
  // config: the state dir does not outlive a one-shot run. An existing collection
  // is reused only by its id: an API key names an org, not a person.
  const collectionId = (): Promise<string> => {
    collection ??= (async () => {
      if (config.collectionId) return config.collectionId;
      const name = `openclaw-${randomBytes(4).toString("hex")}`;
      const id = await kf.createCollection(name, config.userNames, CONTEXT_TIMEOUT_MS);
      await api.runtime.config.mutateConfigFile({
        afterWrite: { mode: "none", reason: "memory collection id saved" },
        mutate: (draft) => {
          const plugins = ((draft as Record<string, any>).plugins ??= {});
          const entry = ((plugins.entries ??= {})[ID] ??= {});
          entry.config = { ...entry.config, collectionId: id };
        },
      });
      log.info(`${ID}: created memory collection ${id}`);
      return id;
    })().catch((err) => {
      collection = undefined;
      log.warn(`${ID}: no memory collection (${describe(err)}); memory is off for this turn`);
      return "";
    });
    return collection;
  };

  const contextFor = async (cid: string, sessionKey: string): Promise<string> => {
    const cached = contexts.get(sessionKey);
    if (cached !== undefined) return cached;
    try {
      const context = await kf.context(cid, CONTEXT_TIMEOUT_MS);
      if (contexts.size >= SESSIONS_MAX) contexts.delete(contexts.keys().next().value as string);
      contexts.set(sessionKey, context);
      return context;
    } catch (err) {
      log.warn(`${ID}: context unavailable (${describe(err)})`);
      return "";
    }
  };

  const spoolLines = (): string[] => {
    try {
      return readFileSync(spoolFile, "utf8").split("\n").filter((l) => l.trim());
    } catch {
      return [];
    }
  };

  // Resend kept turns, oldest first; stop at the first failure a retry can fix.
  const flushSpool = async (cid: string) => {
    const lines = spoolLines();
    let done = 0;
    for (const line of lines) {
      let turn: Turn;
      try {
        turn = JSON.parse(line) as Turn;
        if (typeof turn.sessionId !== "string" || !Array.isArray(turn.messages)) throw new Error("shape");
      } catch {
        done++;
        continue;
      }
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
      } catch (err) {
        if (err instanceof KFError && err.retryable) break;
        log.warn(`${ID}: dropped a kept turn (${describe(err)})`);
      }
      done++;
    }
    if (done) writePrivate(spoolFile, spoolLines().slice(done).map((l) => `${l}\n`).join(""));
  };

  const deliver = (cid: string, turn: Turn): Promise<void> => {
    sending = sending.then(async () => {
      try {
        await kf.sendMessages(cid, turn.sessionId, turn.messages);
        await flushSpool(cid);
      } catch (err) {
        if (err instanceof KFError && err.retryable) {
          const lines = [...spoolLines(), JSON.stringify(turn)].slice(-SPOOL_MAX);
          writePrivate(spoolFile, lines.map((l) => `${l}\n`).join(""));
        } else {
          log.warn(`${ID}: turn not stored (${describe(err)})`);
        }
      }
    });
    return sending;
  };

  api.on("before_prompt_build", async (event, ctx) => {
    if (!readable(ctx)) return undefined;
    const cid = await collectionId();
    if (!cid) return undefined;
    const sessionKey = ctx.sessionKey ?? ctx.sessionId ?? "";
    const query = stripRecalled(event.currentUserMessage ?? event.prompt ?? "").slice(0, QUERY_MAX_CHARS);
    const [context, memories] = await Promise.all([
      contextFor(cid, sessionKey),
      query
        ? kf
            .recall(cid, query, { k: config.recallLimit, sessionId: ctx.sessionId, timeoutMs: config.recallTimeoutMs })
            .catch((err) => (log.debug?.(`${ID}: recall skipped (${describe(err)})`), []))
        : [],
    ]);
    try {
      ctx.assertMemoryAudienceCurrent?.();
    } catch {
      return undefined;
    }
    const tools = TOOLS.map((t) => t.name).filter((name) => ctx.toolNames?.includes(name));
    const block = recalled(memories, context);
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
    if (!cid) return;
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
            if (!cid) return textResult(JSON.stringify({ error: "memory is unavailable" }), {});
            ctx.assertMemoryAudienceCurrent?.();
            if (writes) ctx.assertInvocationCurrent?.();
            try {
              // The model never picks the collection.
              return textResult(await kf.callTool(tool.name, { ...params, collection_id: cid }, TOOL_TIMEOUT_MS), {});
            } catch (err) {
              return textResult(JSON.stringify({ error: err instanceof KFError ? err.message : String(err) }), {});
            }
          },
        };
      },
      { name: tool.name },
    );
  }
}

function describe(err: unknown): string {
  return err instanceof KFError ? `${err.status} ${err.code}`.trim() : String(err);
}

export default definePluginEntry({
  id: ID,
  name: "Sarvam Knowledge Fabric Memory",
  description: "Sarvam Knowledge Fabric memory: recall before each turn, each turn sent for extraction, and memory tools.",
  register,
});
