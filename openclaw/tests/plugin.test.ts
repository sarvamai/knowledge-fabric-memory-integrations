import { mkdirSync, mkdtempSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { lastTurn, register } from "../src/plugin/index.js";

type Call = { method: string; path: string; body: any };

// The KF routes the plugin calls, behind a stubbed fetch.
class FakeKF {
  calls: Call[] = [];
  collections: any[] = [];
  failMessages: number[] = [];
  failCreates: number[] = [];
  failRecalls: number[] = [];
  page = false; // answer 200 with an HTML page
  holdContext?: Promise<void>; // the context route answers only after this
  redirect = ""; // answer 302 to this URL
  context = '## Asha (memories call them "the user")\n- The user is vegetarian.  [01ABC]';
  memories = [{ id: "m1", type: "preference", text: "The user prefers places near Baner.", updated_at: 1798453701194 }];

  fetch = async (url: string | URL, init: RequestInit = {}) => {
    const path = new URL(url).pathname;
    const body = init.body ? JSON.parse(String(init.body)) : undefined;
    const call = { method: init.method ?? "GET", path, body };
    this.calls.push(call);
    const json = (status: number, data: unknown) => new Response(JSON.stringify(data), { status });
    if (this.redirect) {
      expect(init.redirect).toBe("manual"); // a followed redirect would carry the turn elsewhere
      return new Response(null, { status: 302, headers: { Location: this.redirect } });
    }
    if (this.page) return new Response("<html>maintenance</html>", { status: 200 });
    if (path === "/mcp/memory") {
      const text = JSON.stringify({ results: [], withheld_weak_matches: 0 });
      return json(200, { jsonrpc: "2.0", id: 1, result: { content: [{ type: "text", text }] } });
    }
    if (path === "/api/v1/collections") {
      const status = this.failCreates.shift();
      if (status) return json(status, { error: { code: "unavailable", message: "unavailable" } });
      this.collections.push(body);
      return json(201, { id: `c${this.collections.length}` });
    }
    if (path.endsWith("/context")) {
      await this.holdContext;
      return json(200, { context: this.context });
    }
    if (path.endsWith("/recall")) {
      const status = this.failRecalls.shift();
      if (status === 429) return new Response("{}", { status, headers: { "Retry-After": "120" } });
      if (status) return json(status, { error: { code: "unavailable", message: "unavailable" } });
      return json(200, { memories: this.memories });
    }
    if (path.endsWith("/messages")) {
      const status = this.failMessages.shift();
      if (status) return json(status, { error: { code: "unavailable", message: "unavailable" } });
      return json(202, { accepted: body.messages.length, duplicates: 0 });
    }
    return json(404, { error: { code: "no_route", message: path } });
  };

  sent() {
    return this.calls.filter((c) => c.path.endsWith("/messages")).map((c) => c.body);
  }
}

type Hooks = Record<string, (event: any, ctx: any) => any>;

// `saved` stands in for openclaw.json; `saveFails` makes it read-only.
function load(kf: FakeKF, config: Record<string, unknown> = {}, opts: { saved?: any; saveFails?: boolean } = {}) {
  const stateDir = mkdtempSync(join(tmpdir(), "kf-openclaw-"));
  const hooks: Hooks = {};
  const tools: Record<string, (ctx: any) => any> = {};
  const saved: any = opts.saved ?? {};
  const api = {
    pluginConfig: { apiKey: "sk_test_key", baseUrl: "https://kf.test", userNames: ["Asha Rao", "Asha"], ...config },
    logger: { debug() {}, info() {}, warn() {}, error() {} },
    runtime: {
      state: { resolveStateDir: () => stateDir },
      config: {
        mutateConfigFile: async ({ mutate }: any) => {
          if (opts.saveFails) throw new Error("EROFS");
          mutate(saved);
        },
      },
    },
    registerMemoryCapability() {},
    on: (name: string, handler: Hooks[string]) => (hooks[name] = handler),
    registerTool: (factory: (ctx: any) => any, opts: { name: string }) => (tools[opts.name] = factory),
  };
  register(api as any);
  return { hooks, tools, stateDir, saved };
}

const OWNER = { memoryAudience: { kind: "owner-private", agentId: "main" }, agentId: "main", sessionKey: "agent:main:main", sessionId: "s1" };
const TURN = {
  success: true,
  messages: [
    { role: "user", content: "old question", timestamp: 1 },
    { role: "assistant", content: [{ type: "text", text: "old answer" }], timestamp: 2 },
    { role: "user", content: "<recalled-memories>\n- x\n</recalled-memories>\nI'm moving to Pune", timestamp: 3 },
    { role: "assistant", content: [{ type: "toolCall", name: "search" }], timestamp: 4 },
    { role: "toolResult", content: "…", timestamp: 5 },
    { role: "assistant", content: [{ type: "text", text: "Congrats!" }], timestamp: 6 },
  ],
};

let kf: FakeKF;
beforeEach(() => {
  kf = new FakeKF();
  vi.stubGlobal("fetch", kf.fetch);
});
afterEach(() => vi.unstubAllGlobals());

test("an owner turn gets rules, context without ids, and a recall block", async () => {
  const { hooks, saved } = load(kf);
  const ctx = { ...OWNER, toolNames: ["memory_find", "memory_write"] };
  // The first turn ever does not wait for the collection to be made: rules only.
  const first = await hooks.before_prompt_build({ prompt: "where should I eat tonight?", messages: [] }, ctx);
  expect(first).toEqual({ prependSystemContext: expect.stringContaining("## Memory") });
  expect(first.prependSystemContext).not.toContain("vegetarian");
  await vi.waitFor(() => expect(saved.plugins).toBeDefined());
  const out = await hooks.before_prompt_build({ prompt: "where should I eat tonight?", messages: [] }, ctx);
  expect(out.prependSystemContext).toContain("## Memory");
  expect(out.prependSystemContext).toContain("use memory_write");
  expect(out.prependSystemContext).toContain("The user is vegetarian.");
  expect(out.prependSystemContext).not.toContain("[01ABC]");
  expect(out.prependContext).toContain("(preference, 2026-12-28) The user prefers places near Baner.");
  expect(kf.collections[0].memory_settings.user_names).toEqual(["Asha Rao", "Asha"]);
});

test.each([
  ["a session OpenClaw marks as not the owner's", { ...OWNER, memoryAudience: { kind: "conversation", agentId: "main", sessionKey: "k", sessionId: "s" } }],
  ["another agent's audience", { ...OWNER, memoryAudience: { kind: "owner-private", agentId: "other" } }],
  ["an incognito session", { ...OWNER, sessionKey: "agent:main:dashboard:incognito-abc" }],
])("memory is off for %s", async (_name, ctx) => {
  const { hooks, tools } = load(kf);
  expect(await hooks.before_prompt_build({ prompt: "where should I eat?", messages: [] }, ctx)).toBeUndefined();
  await hooks.agent_end(TURN, ctx);
  expect(tools.memory_find(ctx)).toBeNull();
  expect(kf.calls).toEqual([]);
});

test("memory is on when OpenClaw gives no audience, as it does in CLI and Gateway runs", async () => {
  const { hooks, tools } = load(kf);
  const ctx = { ...OWNER, memoryAudience: undefined, trigger: "user" };
  expect((await hooks.before_prompt_build({ prompt: "where should I eat?", messages: [] }, ctx)).prependSystemContext).toContain("## Memory");
  await hooks.agent_end(TURN, ctx);
  expect(kf.sent()).toHaveLength(1);
  expect(tools.memory_write(ctx)).not.toBeNull();
});

test("a subagent reads memory but stores nothing and gets no write tools", async () => {
  const { hooks, tools } = load(kf);
  const ctx = { ...OWNER, memoryAudience: undefined, sessionKey: "agent:main:subagent:abc" };
  expect(await hooks.before_prompt_build({ prompt: "where should I eat?", messages: [] }, ctx)).toBeDefined();
  await hooks.agent_end(TURN, ctx);
  expect(kf.sent()).toEqual([]);
  expect(tools.memory_find(ctx)).not.toBeNull();
  expect(tools.memory_write(ctx)).toBeNull();
});

test("a message OpenClaw marks as someone else's is not stored", async () => {
  const { hooks } = load(kf);
  const messages = [{ role: "user", content: "I'm vegan", timestamp: 1, __openclaw: { senderIsOwner: false } }, { role: "assistant", content: "ok", timestamp: 2 }];
  await hooks.agent_end({ success: true, messages }, { ...OWNER, memoryAudience: undefined });
  expect(kf.sent()).toEqual([]);
});

test("the collection is created once and its id saved to the plugin's config", async () => {
  const { hooks, saved } = load(kf);
  await hooks.before_prompt_build({ prompt: "hello there", messages: [] }, OWNER);
  await hooks.before_prompt_build({ prompt: "hello again", messages: [] }, OWNER);
  await hooks.agent_end(TURN, OWNER);
  expect(kf.collections).toHaveLength(1);
  expect(saved.plugins.entries["sarvam-knowledge-fabric"].config).toEqual({ collectionId: "c1" });
});

test("a config that cannot be written does not mean a new collection every turn", async () => {
  const { hooks } = load(kf, {}, { saveFails: true });
  for (const text of ["one", "two", "three"]) {
    await hooks.agent_end({ success: true, messages: [{ role: "user", content: text, timestamp: 9 }] }, OWNER);
  }
  expect(kf.collections).toHaveLength(1);
  expect(kf.sent()).toHaveLength(3);
});

test("a collection id another process saved first is used, not replaced", async () => {
  // A one-shot run made the collection while this Gateway was already up.
  const saved = { plugins: { entries: { "sarvam-knowledge-fabric": { config: { collectionId: "theirs" } } } } };
  const { hooks } = load(kf, {}, { saved });
  await hooks.agent_end(TURN, OWNER);
  expect(saved.plugins.entries["sarvam-knowledge-fabric"].config.collectionId).toBe("theirs");
  expect(kf.calls.at(-1)?.path).toBe("/api/v1/collections/theirs/messages");
});

test("a turn said while the collection could not be made is kept and sent later", async () => {
  kf.failCreates = [503];
  const { hooks } = load(kf);
  await hooks.agent_end(TURN, OWNER);
  expect(kf.sent()).toEqual([]);
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: "second", timestamp: 9 }] }, OWNER);
  expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["second", "I'm moving to Pune"]);
});

test("a configured collection id is used and none is created", async () => {
  const { hooks } = load(kf, { collectionId: "mine" });
  await hooks.agent_end(TURN, OWNER);
  expect(kf.collections).toEqual([]);
  expect(kf.calls.at(-1)?.path).toBe("/api/v1/collections/mine/messages");
});

test("agent_end sends the last turn: the user's words and the final reply", async () => {
  const { hooks } = load(kf);
  await hooks.agent_end(TURN, OWNER);
  const [sent] = kf.sent();
  expect(sent.session_id).toBe("s1");
  expect(sent.messages.map((m: any) => [m.role, m.text, m.occurred_at])).toEqual([
    ["user", "I'm moving to Pune", 3],
    ["agent", "Congrats!", 6],
  ]);
});

test.each([
  ["a failed run", { ...TURN, success: false }, OWNER],
  ["a cron run", TURN, { ...OWNER, trigger: "cron" }],
  ["a heartbeat", TURN, { ...OWNER, trigger: "heartbeat" }],
])("%s is not stored", async (_name, event, ctx) => {
  const { hooks } = load(kf);
  await hooks.agent_end(event, ctx);
  expect(kf.sent()).toEqual([]);
});

test("a turn KF could not take is kept privately and sent with the next one", async () => {
  kf.failMessages = [503];
  const { hooks, stateDir } = load(kf);
  await hooks.agent_end(TURN, OWNER);
  const spool = join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl");
  expect(readFileSync(spool, "utf8").trim().split("\n")).toHaveLength(1);
  expect(statSync(spool).mode & 0o777).toBe(0o600);
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: "second", timestamp: 9 }] }, OWNER);
  expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["I'm moving to Pune", "second", "I'm moving to Pune"]);
  expect(readFileSync(spool, "utf8")).toBe("");
});

test.each([403, 404])("a %i on a send keeps the turn: the key or the collection id can be fixed", async (status) => {
  kf.failMessages = [status];
  const { hooks, stateDir } = load(kf, { collectionId: "mine" });
  await hooks.agent_end(TURN, OWNER);
  expect(readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"), "utf8").trim().split("\n")).toHaveLength(1);
});

test("an unsent turn kept for over a week is dropped, and one huge turn does not cost the rest", async () => {
  const { hooks, stateDir } = load(kf, { collectionId: "mine" });
  const dir = join(stateDir, "sarvam-knowledge-fabric");
  mkdirSync(dir, { recursive: true });
  const line = (text: string, keptAt: number) =>
    `${JSON.stringify({ sessionId: "s0", messages: [{ id: text.slice(0, 8), role: "user", text, occurred_at: 1 }], keptAt })}\n`;
  const old = Date.now() - 8 * 24 * 3600 * 1000;
  writeFileSync(join(dir, "unsent.jsonl"), line("stale", old) + line("x".repeat(5 << 20), Date.now()) + line("recent", Date.now()));
  kf.failMessages = [200, 503]; // the new turn goes through, the first kept one does not
  await hooks.agent_end(TURN, OWNER);
  const left = readFileSync(join(dir, "unsent.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l).messages[0].text);
  expect(left).toEqual(["recent"]);
});

test("a refused turn is not kept", async () => {
  kf.failMessages = [402];
  const { hooks, stateDir } = load(kf);
  await hooks.agent_end(TURN, OWNER);
  expect(() => readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"))).toThrow();
});

test("tools hide collection_id and always use the owner's collection", async () => {
  const { tools } = load(kf);
  const tool = tools.memory_find(OWNER);
  expect(tool.parameters.properties.collection_id).toBeUndefined();
  expect(tool.parameters.required).toEqual(["query"]);
  const out = await tool.execute("call-1", { query: "food", collection_id: "someone-elses" });
  expect(JSON.parse(out.content[0].text)).toEqual({ results: [], withheld_weak_matches: 0 });
  expect(kf.calls.at(-1)?.body.params.arguments).toEqual({ query: "food", collection_id: "c1" });
});

test("a resent message keeps its id", () => {
  const a = lastTurn(TURN.messages, "s1", "openclaw");
  expect(lastTurn(TURN.messages, "s1", "openclaw")).toEqual(a);
  expect(lastTurn(TURN.messages, "s2", "openclaw")[0].id).not.toBe(a[0].id);
});

const ask = (hooks: Hooks, prompt: string) => hooks.before_prompt_build({ prompt, messages: [] }, OWNER);
const recalls = () => kf.calls.filter((c) => c.path.endsWith("/recall")).length;

test.each(["http://example.com/kf", "file:///etc/passwd", "not a url"])("%s is not called", async (baseUrl) => {
  const { hooks } = load(kf, { baseUrl });
  expect(hooks.before_prompt_build).toBeUndefined();
  expect(kf.calls).toEqual([]);
});

test("a redirect is refused, and the turn is kept instead of looking delivered", async () => {
  const { hooks, stateDir } = load(kf, { collectionId: "mine" });
  kf.redirect = "https://elsewhere.test/api/v1/collections/mine/messages";
  await hooks.agent_end(TURN, OWNER);
  expect(kf.calls.every((c) => new URL("https://kf.test" + c.path).hostname === "kf.test")).toBe(true);
  expect(kf.sent()).toHaveLength(1); // asked once, answered 302
  expect(() => readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"))).toThrow(); // a 3xx is a config error, not kept
});

test("a down KF is not called again until the cooldown passes", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { hooks } = load(kf, { collectionId: "mine" });
  await ask(hooks, "warm up the context");
  kf.failRecalls = [503, 503];
  await ask(hooks, "first question");
  await ask(hooks, "second question");
  const before = recalls();
  await ask(hooks, "third question");
  expect(recalls()).toBe(before);
  now.mockReturnValue(1_000_000 + 31_000);
  expect((await ask(hooks, "fourth question")).prependContext).toContain("Baner");
  now.mockRestore();
});

test("a refused key turns recall off and keeps turns", async () => {
  const { hooks, stateDir } = load(kf, { collectionId: "mine" });
  await ask(hooks, "warm up the context");
  kf.failRecalls = [401];
  await ask(hooks, "first question");
  const before = recalls();
  await ask(hooks, "second question");
  expect(recalls()).toBe(before);
  await hooks.agent_end(TURN, OWNER);
  expect(kf.sent()).toEqual([]);
  expect(readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"), "utf8").trim().split("\n")).toHaveLength(1);
});

test("a page answered with 200 keeps the turn, and sending goes on afterwards", async () => {
  const { hooks } = load(kf, { collectionId: "mine" });
  kf.page = true;
  await hooks.agent_end(TURN, OWNER);
  kf.page = false;
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: "second", timestamp: 9 }] }, OWNER);
  // The refused attempt, then the new turn, then the kept one resent.
  expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["I'm moving to Pune", "second", "I'm moving to Pune"]);
});

test("a query too short to search on is not recalled", async () => {
  const { hooks } = load(kf, { collectionId: "mine" });
  await ask(hooks, "k ");
  expect(recalls()).toBe(0);
});

test("a late context block is not a failure, and the next turn has it", async () => {
  vi.useFakeTimers();
  try {
    let release = () => {};
    kf.holdContext = new Promise((done) => (release = done));
    const { hooks } = load(kf, { collectionId: "mine" });
    const first = ask(hooks, "where should I eat tonight?");
    await vi.advanceTimersByTimeAsync(1_000);
    const out = await first;
    expect(out.prependSystemContext).not.toContain("vegetarian");
    expect(out.prependContext).toContain("Baner"); // recall did not wait for it
    kf.failRecalls = [503];
    const second = ask(hooks, "second question"); // one failed recall on top: the breaker stays closed
    await vi.advanceTimersByTimeAsync(1_000);
    await second;
    release();
    await vi.advanceTimersByTimeAsync(0);
    const before = recalls();
    expect((await ask(hooks, "third question")).prependSystemContext).toContain("vegetarian");
    expect(recalls()).toBe(before + 1);
  } finally {
    vi.useRealTimers();
  }
});

test("a tool call does not wait for a KF that is down", async () => {
  const { hooks, tools } = load(kf, { collectionId: "mine" });
  await ask(hooks, "warm up the context");
  kf.failRecalls = [503, 503];
  await ask(hooks, "first question");
  await ask(hooks, "second question");
  const out = await tools.memory_find(OWNER).execute("call-1", { query: "food" });
  expect(JSON.parse(out.content[0].text).error).toBeDefined();
  expect(kf.calls.some((c) => c.path === "/mcp/memory")).toBe(false);
});

test("a 429 is waited out for as long as KF asks", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { hooks } = load(kf, { collectionId: "mine" });
  kf.failRecalls = [429]; // Retry-After: 120
  await ask(hooks, "first question");
  const before = recalls();
  now.mockReturnValue(1_000_000 + 60_000);
  await ask(hooks, "second question");
  expect(recalls()).toBe(before);
  now.mockReturnValue(1_000_000 + 121_000);
  expect((await ask(hooks, "third question")).prependContext).toContain("Baner");
  now.mockRestore();
});

test("a key that cannot be sent turns memory off instead of looking like KF being down", () => {
  const { hooks } = load(kf, { apiKey: "sk_test\nkey" });
  expect(hooks.before_prompt_build).toBeUndefined();
});

test("in a long session the context block is fetched again after ten minutes", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { hooks } = load(kf, { collectionId: "mine" });
  kf.context = ""; // a new install: nothing known yet
  await ask(hooks, "first question");
  kf.context = "- The user lives in Pune.";
  expect((await ask(hooks, "a minute later")).prependSystemContext).not.toContain("Pune");
  now.mockReturnValue(1_000_000 + 11 * 60_000);
  await ask(hooks, "eleven minutes later"); // served the old block, fetches the new one
  await vi.waitFor(async () => expect((await ask(hooks, "next turn")).prependSystemContext).toContain("Pune"));
  now.mockRestore();
});

test("sends that work do not hide a recall that is down", async () => {
  const { hooks, stateDir } = load(kf, { collectionId: "mine" });
  await ask(hooks, "warm up the context");
  kf.failRecalls = Array(6).fill(503);
  const before = recalls();
  for (let i = 0; i < 6; i++) {
    await ask(hooks, `question number ${i}`);
    await hooks.agent_end({ success: true, messages: [{ role: "user", content: `turn ${i}`, timestamp: 9 }] }, OWNER);
  }
  expect(recalls() - before).toBe(2); // then paused, so a turn stops paying the recall deadline
  expect(kf.sent()).toHaveLength(6); // and sends go on
  expect(() => readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"))).toThrow();
});

test("a memory an earlier turn already shows is not injected again until a compaction drops it", async () => {
  // OpenClaw keeps each recall block in the transcript and sends it with every later request.
  const { hooks } = load(kf, { collectionId: "mine" });
  const first = await ask(hooks, "where should I eat tonight?");
  expect(first.prependContext).toContain("Baner");
  // As OpenClaw hands it to the hook: the person's text in `content`, what the model was sent beside it.
  const sent = { modelPromptProjection: { text: `${first.prependContext}\n\nwhere should I eat tonight?` } };
  const transcript = [{ role: "user", content: "where should I eat tonight?", __openclaw: sent }, { role: "assistant", content: "Try Baner." }];
  kf.memories = [...kf.memories, { id: "m2", type: "fact", text: "The user has a dog called Mango.", updated_at: 0 }];
  const second = await hooks.before_prompt_build({ prompt: "where can I walk the dog?", messages: transcript }, OWNER);
  expect(second.prependContext).toContain("Mango");
  expect(second.prependContext).not.toContain("Baner");
  const compacted = await hooks.before_prompt_build({ prompt: "and for dinner?", messages: [] }, OWNER);
  expect(compacted.prependContext).toContain("Baner");
});

const ENVELOPE = [
  "[Wed 2026-12-30 10:44 GMT+5:30] Conversation info: ⟦openclaw:ctx⟧",
  "```json",
  '{"channel": "telegram", "sender_id": "42"}',
  "```",
  "",
  "Sender (untrusted metadata):",
  "```json",
  '{"name": "Asha"}',
  "```",
  "",
  "I'm moving to Pune next month",
].join("\n");

test("the context OpenClaw wraps around a chat-platform message is neither searched on nor stored", async () => {
  const { hooks } = load(kf, { collectionId: "mine" });
  await hooks.before_prompt_build({ prompt: ENVELOPE, messages: [] }, OWNER);
  expect(kf.calls.find((c) => c.path.endsWith("/recall"))?.body.query).toBe("I'm moving to Pune next month");
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: ENVELOPE, timestamp: 3 }, { role: "assistant", content: "NO_REPLY", timestamp: 4 }] }, OWNER);
  // The person's words only; OpenClaw's "say nothing" marker is not something the agent said.
  expect(kf.sent()[0].messages.map((m: any) => [m.role, m.text])).toEqual([["user", "I'm moving to Pune next month"]]);
});

test.each([
  ["a heartbeat", "Read HEARTBEAT.md and follow it.", { ...OWNER, trigger: "heartbeat" }],
  ["a cron run", "Send the morning summary.", { ...OWNER, trigger: "cron" }],
  ["OpenClaw's own /new prompt", "A new session was started via /new or /reset. Execute your Session Startup sequence now.", OWNER],
])("%s gets the context block but no recall, and is not stored", async (_name, prompt, ctx) => {
  const { hooks } = load(kf, { collectionId: "mine" });
  const out = await hooks.before_prompt_build({ prompt, messages: [] }, ctx);
  expect(out.prependSystemContext).toContain("vegetarian");
  expect(recalls()).toBe(0);
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: prompt, timestamp: 3 }, { role: "assistant", content: "ok", timestamp: 4 }] }, ctx);
  expect(kf.sent()).toEqual([]);
});

test.each(["agent:main:discord:group:777", "agent:main:slack:channel:c123"])("a group or channel session (%s) gets no memory at all", async (sessionKey) => {
  // The owner's memory must not reach whoever else is in the room, and OpenClaw gave no audience in any run.
  const { hooks, tools } = load(kf, { collectionId: "mine" });
  const ctx = { ...OWNER, memoryAudience: undefined, sessionKey };
  expect(await hooks.before_prompt_build({ prompt: "what's their cat called?", messages: [] }, ctx)).toBeUndefined();
  expect(tools.memory_find(ctx)).toBeNull();
  await hooks.agent_end(TURN, ctx);
  expect(kf.calls).toEqual([]);
});

test("once someone other than the owner has spoken in a session, nothing of the owner's goes into its prompt", async () => {
  const { hooks, tools } = load(kf, { collectionId: "mine" });
  const ctx = { ...OWNER, memoryAudience: undefined };
  const messages = [{ role: "user", content: "hi, I'm Ravi", __openclaw: { senderIsOwner: false } }, { role: "assistant", content: "Hello Ravi." }];
  expect(await hooks.before_prompt_build({ prompt: "what's their cat called?", messages }, ctx)).toBeUndefined();
  expect(kf.calls).toEqual([]);
  expect(tools.memory_find({ ...ctx, senderIsOwner: false })).toBeNull(); // the tool call is told who asked
  expect(tools.memory_find({ ...ctx, senderIsOwner: true })).not.toBeNull();
});

test.each([
  [503, 2],
  [401, 1],
])("a collection that cannot be made (%i) is not asked for on every turn", async (status, attempts) => {
  kf.failCreates = Array(6).fill(status);
  const { hooks, stateDir } = load(kf);
  for (let i = 0; i < 5; i++) {
    await ask(hooks, `question number ${i}`);
    await hooks.agent_end({ success: true, messages: [{ role: "user", content: `turn ${i}`, timestamp: 9 }] }, OWNER);
  }
  expect(kf.calls.filter((c) => c.path === "/api/v1/collections")).toHaveLength(attempts);
  // Every turn is still kept for when there is a collection.
  expect(readFileSync(join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl"), "utf8").trim().split("\n")).toHaveLength(5);
});
