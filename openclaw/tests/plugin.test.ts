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
  silentTools = false; // a memory tool gets no answer
  holdContext?: Promise<void>; // the context route answers only after this
  holdMessages?: Promise<void>;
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
      if (this.silentTools) throw new DOMException("timed out", "TimeoutError");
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
      await this.holdMessages;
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
function load(
  kf: FakeKF,
  config: Record<string, unknown> = {},
  opts: { saved?: any; saveFails?: boolean; noRuntime?: boolean; denied?: string[] } = {},
) {
  const stateDir = mkdtempSync(join(tmpdir(), "kf-openclaw-"));
  const hooks: Hooks = {};
  const tools: Record<string, (ctx: any) => any> = {};
  const saved: any = opts.saved ?? {};
  const warnings: string[] = [];
  let capability: any;
  const api = {
    pluginConfig: { apiKey: "sk_test_key", baseUrl: "https://kf.test", userNames: ["Asha Rao", "Asha"], ...config },
    logger: { debug() {}, info() {}, warn: (m: string) => warnings.push(m), error() {} },
    runtime: {
      state: {
        resolveStateDir: () => {
          if (opts.noRuntime) throw new Error("no runtime in this mode");
          return stateDir;
        },
      },
      config: {
        current: () => saved,
        mutateConfigFile: async ({ mutate }: any) => {
          if (opts.saveFails) throw new Error("EROFS");
          mutate(saved);
        },
      },
    },
    registerMemoryCapability: (c: any) => (capability = c),
    on: (name: string, handler: Hooks[string], options?: any) => {
      // Recall runs only where OpenClaw hands it the turn's final tool list.
      if (name === "before_prompt_build") expect(options).toEqual({ requiresToolAuthority: true });
      hooks[name] = handler;
    },
    registerTool: (factory: (ctx: any) => any, opts: { name: string }) => (tools[opts.name] = factory),
  };
  register(api as any);
  // What OpenClaw does with the tool factories: it builds a run's tools before its prompt, and a tool the
  // factory does not return, or the tool policy denies, is not in the turn's list.
  const hookCtx = (ctx: any) => {
    const built = new Set(Object.keys(tools).filter((name) => tools[name](ctx) != null));
    return { ...ctx, toolAuthority: { allows: (name: string) => built.has(name) && !opts.denied?.includes(name), assertActive() {} } };
  };
  const ask = (prompt: string, ctx: any = OWNER, messages: any[] = []) => hooks.before_prompt_build({ prompt, messages }, hookCtx(ctx));
  // One turn as OpenClaw runs it: the prompt hook, then agent_end with the transcript.
  const turn = async (event: any = TURN, ctx: any = OWNER) => {
    await ask("ok", ctx, event.messages.slice(0, -2));
    await hooks.agent_end(event, hookCtx(ctx));
  };
  const rules = (names: string[]) => (capability.promptBuilder({ availableTools: new Set(names) }) as string[]).join("\n");
  return { hooks, tools, stateDir, saved, ask, turn, rules, warnings };
}

// The owner's own turn in their main session, as OpenClaw describes it to a tool factory and a hook.
const OWNER = { agentId: "main", sessionKey: "agent:main:main", sessionId: "s1", runId: "r1", trigger: "user", senderIsOwner: true };
const said = (text: string, runId = "r1") => [{ success: true, messages: [{ role: "user", content: text, timestamp: 9 }] }, { ...OWNER, runId }] as const;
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
const spoolOf = (stateDir: string) => join(stateDir, "sarvam-knowledge-fabric", "unsent.jsonl");
const kept = (stateDir: string) => readFileSync(spoolOf(stateDir), "utf8").trim().split("\n").filter(Boolean).map((l) => JSON.parse(l).messages[0].text);

let kf: FakeKF;
beforeEach(() => {
  kf = new FakeKF();
  vi.stubGlobal("fetch", kf.fetch);
});
afterEach(() => vi.unstubAllGlobals());

const recalls = () => kf.calls.filter((c) => c.path.endsWith("/recall")).length;
const contexts = () => kf.calls.filter((c) => c.path.endsWith("/context")).length;

test("the owner's turn gets the context block without ids and a recall block", async () => {
  const { ask, saved } = load(kf, { timeZone: "Asia/Kolkata" });
  // The first turn ever does not wait for the collection to be made.
  expect(await ask("where should I eat tonight?")).toBeUndefined();
  await vi.waitFor(() => expect(saved.plugins).toBeDefined());
  const out = await ask("where should I eat tonight?");
  expect(out.prependContext).toContain("## What you know about this user");
  expect(out.prependContext).toContain("The user is vegetarian.");
  expect(out.prependContext).not.toContain("[01ABC]");
  expect(out.prependContext).toContain("(preference, 2026-12-28) The user prefers places near Baner.");
  expect(kf.collections[0].memory_settings).toEqual({ summary_enabled: true, user_names: ["Asha Rao", "Asha"], time_zone: "Asia/Kolkata" });
});

test("the rules name the memory tools the turn really has, and there are none without them", () => {
  // OpenClaw gives the hook no tool list; it builds this section with the turn's own.
  const { rules } = load(kf);
  expect(rules(["read", "memory_find", "memory_read"])).toContain("you don't save anything yourself");
  const all = rules(["memory_find", "memory_read", "memory_write", "memory_modify", "memory_delete"]);
  expect(all).toContain("only when the user explicitly asks you to");
  expect(all).toContain("use memory_write");
  expect(all).not.toContain("you don't save anything yourself");
  expect(rules(["read", "exec"])).toBe("");
});

test.each([
  ["a sender OpenClaw says is not the owner", { ...OWNER, senderIsOwner: false }],
  ["a sender OpenClaw says nothing about", { ...OWNER, senderIsOwner: undefined }],
  ["someone's first direct message", { ...OWNER, senderIsOwner: false, sessionKey: "agent:main:telegram:direct:777" }],
  ["a group", { ...OWNER, sessionKey: "agent:main:discord:group:777" }],
  ["a channel", { ...OWNER, sessionKey: "agent:main:slack:channel:c123" }],
  ["a subagent, whose answer goes back to whoever started it", { ...OWNER, sessionKey: "agent:main:subagent:abc" }],
  ["an incognito session", { ...OWNER, sessionKey: "agent:main:dashboard:incognito-abc" }],
  ["a session OpenClaw marks as not the owner's", { ...OWNER, memoryAudience: { kind: "conversation", agentId: "main", sessionKey: "k", sessionId: "s" } }],
  ["another agent's audience", { ...OWNER, memoryAudience: { kind: "owner-private", agentId: "other" } }],
])("%s gets no memory: no tools, nothing in the prompt, nothing stored", async (_name, ctx) => {
  const { tools, ask, turn } = load(kf, { collectionId: "mine" });
  for (const name of Object.keys(tools)) expect(tools[name](ctx)).toBeNull();
  expect(await ask("what's their cat called?", ctx)).toBeUndefined();
  await turn(TURN, ctx);
  expect(kf.calls).toEqual([]);
});

test("with groups routed into the main session, a chat-platform turn there gets no memory", async () => {
  // session.groupScope "main": the session key no longer says a group is one.
  const saved = { session: { groupScope: "main" } };
  const { tools, ask } = load(kf, { collectionId: "mine" }, { saved });
  expect(tools.memory_find({ ...OWNER, messageChannel: "telegram" })).toBeNull();
  expect(await ask("what's their cat called?", { ...OWNER, messageChannel: "telegram" })).toBeUndefined();
  expect(tools.memory_find(OWNER)).not.toBeNull(); // the owner's local session
  expect(kf.calls).toEqual([]);
});

test.each([
  ["a heartbeat", { ...OWNER, trigger: "heartbeat" }],
  ["a cron run", { ...OWNER, trigger: "cron" }],
  ["a run OpenClaw started for an event", { ...OWNER, trigger: "event" }],
  ["another session's message", { ...OWNER, inputProvenance: { kind: "inter_session" } }],
])("%s is not the owner asking: no recall, and nothing stored or changed", async (_name, ctx) => {
  const { tools, ask, turn } = load(kf, { collectionId: "mine" });
  expect(await ask("Send the morning summary.", ctx)).toBeUndefined();
  await turn(TURN, ctx);
  const out = await tools.memory_write(ctx).execute("call-1", { text: "x" });
  expect(JSON.parse(out.content[0].text).error).toContain("only in a turn the user started");
  expect(kf.calls).toEqual([]);
});

test("a message OpenClaw marks as someone else's is not stored", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  const messages = [{ role: "user", content: "I'm vegan", timestamp: 1, __openclaw: { senderIsOwner: false } }, { role: "assistant", content: "ok", timestamp: 2 }];
  await turn({ success: true, messages });
  expect(kf.sent()).toEqual([]);
});

test("a message OpenClaw wrote itself is not stored as the user's words", async () => {
  // Seen on a real Gateway: a turn that ran out of output is continued with a user message of OpenClaw's own.
  const { turn } = load(kf, { collectionId: "mine" });
  const messages = [
    { role: "user", content: "where do I teach?", timestamp: 1, __openclaw: { senderIsOwner: true } },
    { role: "assistant", content: [{ type: "toolCall", name: "memory_find" }], timestamp: 2 },
    { role: "user", content: "Your turn ended before completing the task. Continue from the current transcript.", timestamp: 3, provenance: { kind: "internal_system" } },
    { role: "assistant", content: "You teach in Shillong.", timestamp: 4 },
  ];
  await turn({ success: true, messages });
  expect(kf.sent()[0].messages.map((m: any) => [m.role, m.text])).toEqual([["user", "where do I teach?"], ["agent", "You teach in Shillong."]]);
});

test("loading where OpenClaw has no runtime (its CLI help) does not fail", () => {
  expect(() => load(kf, {}, { noRuntime: true })).not.toThrow();
});

test("the collection is created once and its id saved to the plugin's config", async () => {
  const { ask, turn, saved } = load(kf);
  await ask("hello there");
  await ask("hello again");
  await turn();
  expect(kf.collections).toHaveLength(1);
  expect(saved.plugins.entries["sarvam-knowledge-fabric"].config).toEqual({ collectionId: "c1" });
});

test("a config that cannot be written does not mean a new collection every turn", async () => {
  const { turn } = load(kf, {}, { saveFails: true });
  for (const text of ["one", "two", "three"]) await turn(...said(text));
  expect(kf.collections).toHaveLength(1);
  expect(kf.sent()).toHaveLength(3);
});

test("a collection id another process saved first is used, not replaced", async () => {
  // A one-shot run made the collection while this Gateway was already up.
  const saved = { plugins: { entries: { "sarvam-knowledge-fabric": { config: { collectionId: "theirs" } } } } };
  const { turn } = load(kf, {}, { saved });
  await turn();
  expect(saved.plugins.entries["sarvam-knowledge-fabric"].config.collectionId).toBe("theirs");
  expect(kf.calls.at(-1)?.path).toBe("/api/v1/collections/theirs/messages");
});

test("a turn said while the collection could not be made is kept and sent later", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  kf.failCreates = [503, 503];
  const { turn, stateDir } = load(kf);
  await turn();
  await turn(...said("second", "r2"));
  expect(kf.sent()).toEqual([]);
  now.mockReturnValue(1_000_000 + 31_000);
  await turn(...said("third", "r3"));
  await vi.waitFor(() => expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["third", "I'm moving to Pune", "second"]));
  await vi.waitFor(() => expect(kept(stateDir)).toEqual([]));
  now.mockRestore();
});

test("a configured collection id is used and none is created", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  await turn();
  expect(kf.collections).toEqual([]);
  expect(kf.calls.at(-1)?.path).toBe("/api/v1/collections/mine/messages");
});

test("agent_end sends the last turn: the user's words and the final reply", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  await turn(TURN, { ...OWNER, channel: "telegram" });
  const [sent] = kf.sent();
  expect(sent.session_id).toBe("s1");
  expect(sent.messages.map((m: any) => [m.role, m.text, m.occurred_at, m.metadata])).toEqual([
    ["user", "I'm moving to Pune", 3, { source: "openclaw", platform: "telegram" }],
    ["agent", "Congrats!", 6, { source: "openclaw", platform: "telegram" }],
  ]);
});

test("a failed run is not stored", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  await turn({ ...TURN, success: false });
  expect(kf.sent()).toEqual([]);
});

test("a turn KF could not take is kept privately and sent with the next one", async () => {
  kf.failMessages = [503];
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  await turn();
  expect(kept(stateDir)).toEqual(["I'm moving to Pune"]);
  expect(statSync(spoolOf(stateDir)).mode & 0o777).toBe(0o600);
  await turn(...said("second", "r2"));
  await vi.waitFor(() => expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["I'm moving to Pune", "second", "I'm moving to Pune"]));
  await vi.waitFor(() => expect(kept(stateDir)).toEqual([]));
});

test("a backlog of kept turns is resent twenty a turn, and the file follows", async () => {
  // A turn must not wait behind hundreds of resends, and a stop must not lose which ones went.
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  mkdirSync(join(stateDir, "sarvam-knowledge-fabric"), { recursive: true });
  const line = (i: number) => `${JSON.stringify({ sessionId: "s0", messages: [{ id: `m${i}`, role: "user", text: `kept ${i}`, occurred_at: 1 }], keptAt: Date.now() })}\n`;
  writeFileSync(spoolOf(stateDir), Array.from({ length: 25 }, (_, i) => line(i)).join(""));
  await turn();
  await vi.waitFor(() => expect(kept(stateDir)).toEqual(["kept 20", "kept 21", "kept 22", "kept 23", "kept 24"]));
  expect(kf.sent()).toHaveLength(21);
});

test("recovery preserves unsent turns below the spool cap", async () => {
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  mkdirSync(join(stateDir, "sarvam-knowledge-fabric"), { recursive: true });
  const texts = Array.from({ length: 50 }, (_, i) => `${i}:` + "x".repeat(160_000));
  const line = (text: string, i: number) =>
    `${JSON.stringify({ sessionId: "s0", messages: [{ id: `m${i}`, role: "user", text, occurred_at: 1 }], keptAt: Date.now() })}\n`;
  writeFileSync(spoolOf(stateDir), texts.map(line).join(""));
  expect(statSync(spoolOf(stateDir)).size).toBeGreaterThan(4 << 20);
  expect(statSync(spoolOf(stateDir)).size).toBeLessThan(8 << 20);

  await turn();
  await vi.waitFor(() => expect(kept(stateDir).length).toBe(30));
  expect(kept(stateDir).map((text) => text.split(":")[0])).toEqual(texts.slice(20).map((text) => text.split(":")[0]));
  expect(kf.sent()).toHaveLength(21);

  await turn(...said("second", "r2"));
  await vi.waitFor(() => expect(kept(stateDir).length).toBe(10));
  await turn(...said("third", "r3"));
  await vi.waitFor(() => expect(kept(stateDir)).toEqual([]));
  expect(kf.sent().filter((batch) => batch.session_id === "s0").map((batch) => batch.messages[0].text.split(":")[0]))
    .toEqual(texts.map((text) => text.split(":")[0]));
});

test("a Gateway that stops keeps the turns it had not sent yet", async () => {
  let release = () => {};
  kf.holdMessages = new Promise((done) => (release = done));
  const { hooks, turn, stateDir } = load(kf, { collectionId: "mine" });
  void turn(); // under way when the Gateway stops
  void turn(...said("second", "r2")); // waiting behind it
  await vi.waitFor(() => expect(kf.sent()).toHaveLength(1));
  await hooks.gateway_stop({}, {});
  expect(kept(stateDir)).toEqual(["I'm moving to Pune", "second"]);
  release();
  await new Promise((done) => setTimeout(done, 20));
  expect(kf.sent()).toHaveLength(1); // the second is not also sent by a process on its way out
  expect(kept(stateDir)).toHaveLength(2);
});

test.each([403, 404])("a %i on a send keeps the turn: the key or the collection id can be fixed", async (status) => {
  kf.failMessages = [status];
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  await turn();
  expect(kept(stateDir)).toHaveLength(1);
});

test("an unsent turn kept for over a week is dropped, and one huge turn does not cost the rest", async () => {
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  mkdirSync(join(stateDir, "sarvam-knowledge-fabric"), { recursive: true });
  const line = (text: string, keptAt: number) =>
    `${JSON.stringify({ sessionId: "s0", messages: [{ id: text.slice(0, 8), role: "user", text, occurred_at: 1 }], keptAt })}\n`;
  const old = Date.now() - 8 * 24 * 3600 * 1000;
  writeFileSync(spoolOf(stateDir), line("stale", old) + line("x".repeat(5 << 20), Date.now()) + line("recent", Date.now()));
  kf.failMessages = [200, 503]; // the new turn goes through, the first kept one does not
  await turn();
  await vi.waitFor(() => expect(kept(stateDir)).toEqual(["recent"]));
});

test("a refused turn is not kept", async () => {
  kf.failMessages = [402];
  const { turn, stateDir } = load(kf, { collectionId: "mine" });
  await turn();
  expect(() => readFileSync(spoolOf(stateDir))).toThrow();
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

test("a tool that changes memory works in the owner's turn", async () => {
  const { tools, ask } = load(kf, { collectionId: "mine" });
  await ask("remember that I moved to Pune");
  await tools.memory_write(OWNER).execute("call-1", { text: "The user lives in Pune." });
  expect(kf.calls.at(-1)?.body.params).toEqual({ name: "memory_write", arguments: { text: "The user lives in Pune.", collection_id: "mine" } });
});

test("a resent message keeps its id", () => {
  const a = lastTurn(TURN.messages, "s1", { source: "openclaw" });
  expect(lastTurn(TURN.messages, "s1", { source: "openclaw" })).toEqual(a);
  expect(lastTurn(TURN.messages, "s2", { source: "openclaw" })[0].id).not.toBe(a[0].id);
});

test.each(["http://example.com/kf", "file:///etc/passwd", "not a url"])("%s is not called", async (baseUrl) => {
  const { hooks } = load(kf, { baseUrl });
  expect(hooks.before_prompt_build).toBeUndefined();
  expect(kf.calls).toEqual([]);
});

test("a redirect is refused, and the turn is kept instead of looking delivered", async () => {
  const { hooks, ask, stateDir } = load(kf, { collectionId: "mine" });
  await ask("ok");
  kf.redirect = "https://elsewhere.test/api/v1/collections/mine/messages";
  await hooks.agent_end(TURN, OWNER);
  expect(kf.calls.every((c) => new URL("https://kf.test" + c.path).hostname === "kf.test")).toBe(true);
  expect(kf.sent()).toHaveLength(1); // asked once, answered 302
  expect(() => readFileSync(spoolOf(stateDir))).toThrow(); // a 3xx is a config error, not kept
});

test("a down KF is not called again until the cooldown passes", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { ask } = load(kf, { collectionId: "mine" });
  await ask("warm up the context");
  kf.failRecalls = [503, 503];
  await ask("first question");
  await ask("second question");
  const before = recalls();
  await ask("third question");
  expect(recalls()).toBe(before);
  now.mockReturnValue(1_000_000 + 31_000);
  expect((await ask("fourth question")).prependContext).toContain("Baner");
  now.mockRestore();
});

test("a refused key turns recall off and keeps turns", async () => {
  const { ask, turn, stateDir } = load(kf, { collectionId: "mine" });
  await ask("warm up the context");
  kf.failRecalls = [401];
  await ask("first question");
  const before = recalls();
  await ask("second question");
  expect(recalls()).toBe(before);
  await turn();
  expect(kf.sent()).toEqual([]);
  expect(kept(stateDir)).toHaveLength(1);
});

test("a page answered with 200 keeps the turn, and sending goes on afterwards", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  kf.page = true;
  await turn();
  kf.page = false;
  await turn(...said("second", "r2"));
  // The refused attempt, then the new turn, then the kept one resent.
  await vi.waitFor(() => expect(kf.sent().map((b) => b.messages[0].text)).toEqual(["I'm moving to Pune", "second", "I'm moving to Pune"]));
});

test("a query too short to search on is not recalled", async () => {
  const { ask } = load(kf, { collectionId: "mine" });
  await ask("k ");
  expect(recalls()).toBe(0);
});

test("a late context block is not a failure, and the next turn has it", async () => {
  vi.useFakeTimers();
  try {
    let release = () => {};
    kf.holdContext = new Promise((done) => (release = done));
    const { ask } = load(kf, { collectionId: "mine" });
    const first = ask("where should I eat tonight?");
    await vi.advanceTimersByTimeAsync(1_000);
    const out = await first;
    expect(out.prependContext).not.toContain("vegetarian");
    expect(out.prependContext).toContain("Baner"); // recall did not wait for it
    kf.failRecalls = [503];
    const second = ask("second question"); // one failed recall on top: the breaker stays closed
    await vi.advanceTimersByTimeAsync(1_000);
    await second;
    release();
    await vi.advanceTimersByTimeAsync(0);
    const before = recalls();
    expect((await ask("third question")).prependContext).toContain("vegetarian");
    expect(recalls()).toBe(before + 1);
  } finally {
    vi.useRealTimers();
  }
});

test("a tool call does not wait for a KF that is down", async () => {
  const { tools, ask } = load(kf, { collectionId: "mine" });
  await ask("warm up the context");
  kf.failRecalls = [503, 503];
  await ask("first question");
  await ask("second question");
  const out = await tools.memory_find(OWNER).execute("call-1", { query: "food" });
  expect(JSON.parse(out.content[0].text).error).toBeDefined();
  expect(kf.calls.some((c) => c.path === "/mcp/memory")).toBe(false);
});

test("a 429 is waited out for as long as KF asks", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { ask } = load(kf, { collectionId: "mine" });
  kf.failRecalls = [429]; // Retry-After: 120
  await ask("first question");
  const before = recalls();
  now.mockReturnValue(1_000_000 + 60_000);
  await ask("second question");
  expect(recalls()).toBe(before);
  now.mockReturnValue(1_000_000 + 121_000);
  expect((await ask("third question")).prependContext).toContain("Baner");
  now.mockRestore();
});

test("a key that cannot be sent turns memory off instead of looking like KF being down", () => {
  const { hooks } = load(kf, { apiKey: "sk_test\nkey" });
  expect(hooks.before_prompt_build).toBeUndefined();
});

test("the context block is fetched once for all sessions, and again after ten minutes", async () => {
  const now = vi.spyOn(Date, "now").mockReturnValue(1_000_000);
  const { ask } = load(kf, { collectionId: "mine" });
  for (const n of [1, 2, 3]) await ask("first question", { ...OWNER, sessionKey: `agent:main:direct:${n}`, runId: `r${n}` });
  expect(contexts()).toBe(1);
  kf.context = "- The user lives in Pune.";
  expect((await ask("a minute later")).prependContext).not.toContain("Pune");
  now.mockReturnValue(1_000_000 + 11 * 60_000);
  expect((await ask("a session started eleven minutes later")).prependContext).toContain("Pune");
  expect(contexts()).toBe(2);
  now.mockRestore();
});

test("sends that work do not hide a recall that is down", async () => {
  const { ask, hooks, stateDir } = load(kf, { collectionId: "mine" });
  await ask("warm up the context");
  kf.failRecalls = Array(6).fill(503);
  const before = recalls();
  for (let i = 0; i < 6; i++) {
    await ask(`question number ${i}`);
    await hooks.agent_end({ success: true, messages: [{ role: "user", content: `turn ${i}`, timestamp: 9 }] }, OWNER);
  }
  expect(recalls() - before).toBe(2); // then paused, so a turn stops paying the recall deadline
  expect(kf.sent()).toHaveLength(6); // and sends go on
  expect(() => readFileSync(spoolOf(stateDir))).toThrow();
});

test("what an earlier turn already put in the conversation is not put in again until a compaction drops it", async () => {
  // OpenClaw keeps what the hook prepends with its user message and sends it with every later request.
  const { ask } = load(kf, { collectionId: "mine" });
  const first = await ask("where should I eat tonight?");
  expect(first.prependContext).toContain("vegetarian");
  expect(first.prependContext).toContain("Baner");
  // As OpenClaw hands it to the hook: the person's text in `content`, what the model was sent beside it.
  const sent = { modelPromptProjection: { text: `${first.prependContext}\n\nwhere should I eat tonight?` } };
  const transcript = [{ role: "user", content: "where should I eat tonight?", __openclaw: sent }, { role: "assistant", content: "Try Baner." }];
  kf.memories = [...kf.memories, { id: "m2", type: "fact", text: "The user has a dog called Mango.", updated_at: 0 }];
  const calls = contexts();
  const second = await ask("where can I walk the dog?", OWNER, transcript);
  expect(second.prependContext).toContain("Mango");
  expect(second.prependContext).not.toContain("Baner");
  expect(second.prependContext).not.toContain("What you know about this user");
  expect(contexts()).toBe(calls); // and not fetched for a session that has it
  const compacted = await ask("and for dinner?");
  expect(compacted.prependContext).toContain("vegetarian");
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

test.each([
  ["the context blocks", ENVELOPE],
  ["the bracketed header", "[WhatsApp +1555 Mon 2026-01-05 10:44 GMT+5:30] I'm moving to Pune next month"],
])("what OpenClaw wraps around a chat-platform message (%s) is neither searched on nor stored", async (_name, text) => {
  const { hooks, ask } = load(kf, { collectionId: "mine" });
  await ask(text);
  expect(kf.calls.find((c) => c.path.endsWith("/recall"))?.body.query).toBe("I'm moving to Pune next month");
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: text, timestamp: 3 }, { role: "assistant", content: "NO_REPLY", timestamp: 4 }] }, OWNER);
  // The person's words only; OpenClaw's "say nothing" marker is not something the agent said.
  expect(kf.sent()[0].messages.map((m: any) => [m.role, m.text])).toEqual([["user", "I'm moving to Pune next month"]]);
});

test("a message that only starts with square brackets keeps them", async () => {
  const { turn } = load(kf, { collectionId: "mine" });
  await turn(...said("[draft] call the landlord"));
  expect(kf.sent()[0].messages[0].text).toBe("[draft] call the landlord");
});

test("OpenClaw's own /new prompt gets the context block but no recall, and is not stored", async () => {
  const prompt = "A new session was started via /new or /reset. Execute your Session Startup sequence now.";
  const { hooks, ask } = load(kf, { collectionId: "mine" });
  expect((await ask(prompt)).prependContext).toContain("vegetarian");
  expect(recalls()).toBe(0);
  await hooks.agent_end({ success: true, messages: [{ role: "user", content: prompt, timestamp: 3 }, { role: "assistant", content: "ok", timestamp: 4 }] }, OWNER);
  expect(kf.sent()).toEqual([]);
});

test.each([
  ["no provenance, as OpenClaw stamps a person's message", undefined],
  ["external_user", { kind: "external_user" }],
  ["a kind OpenClaw may add later", { kind: "relayed_user" }],
])("once someone other than the owner has spoken in a session (%s), nothing more of the owner's goes into its prompt", async (_name, provenance) => {
  const { ask, warnings } = load(kf, { collectionId: "mine" });
  const messages = [{ role: "user", content: "hi, I'm Ravi", provenance, __openclaw: { senderIsOwner: false } }, { role: "assistant", content: "Hello Ravi." }];
  expect(await ask("what's their cat called?", OWNER, messages)).toBeUndefined();
  expect(await ask("and their dog?", OWNER, messages)).toBeUndefined();
  expect(kf.calls).toEqual([]);
  expect(warnings.filter((w) => w.includes("someone other than the owner"))).toHaveLength(1);
});

test.each(["internal_system", "inter_session"])("a message of OpenClaw's own (%s) does not lock the owner out of memory", async (kind) => {
  // A system event, a main-session cron reminder and a subagent's report all arrive as this.
  const { tools, ask } = load(kf, { collectionId: "mine" });
  const messages = [{ role: "user", content: "Reminder: stand-up at ten.", provenance: { kind }, __openclaw: { senderIsOwner: false } }, { role: "assistant", content: "Noted." }];
  expect((await ask("where should I eat tonight?", OWNER, messages)).prependContext).toContain("Baner");
  await tools.memory_write(OWNER).execute("call-1", { text: "x" });
  expect(kf.calls.at(-1)?.path).toBe("/mcp/memory");
});

test.each([
  [503, 2],
  [401, 1],
])("a collection that cannot be made (%i) is not asked for on every turn", async (status, attempts) => {
  kf.failCreates = Array(6).fill(status);
  const { turn, stateDir } = load(kf);
  for (let i = 0; i < 5; i++) await turn(...said(`turn ${i}`, `r${i}`));
  expect(kf.calls.filter((c) => c.path === "/api/v1/collections")).toHaveLength(attempts);
  // Every turn is still kept for when there is a collection.
  expect(kept(stateDir)).toHaveLength(5);
});

test("a cron job the owner set up can read memory, never change it, and nothing is recalled or stored", async () => {
  // As OpenClaw describes an isolated cron run: it leaves senderIsOwner out for the owner's job.
  const job = { agentId: "main", sessionKey: "agent:main:cron:j1:run:x1", sessionId: "x1", runId: "rj", trigger: "cron", inputProvenance: { kind: "internal_system" } };
  const { tools, ask, turn } = load(kf, { collectionId: "mine" });
  expect(Object.keys(tools).filter((name) => tools[name](job) != null).sort()).toEqual(["memory_find", "memory_read"]);
  await tools.memory_find(job).execute("call-1", { query: "standing meetings" });
  expect(kf.calls.map((c) => c.path)).toEqual(["/mcp/memory"]);
  expect(await ask("Send the morning summary.", job)).toBeUndefined();
  await turn(TURN, job);
  expect(kf.calls).toHaveLength(1);
  // OpenClaw marks a job someone else set up.
  for (const name of Object.keys(tools)) expect(tools[name]({ ...job, senderIsOwner: false })).toBeNull();
});

test("with memoryTools off, the owner gets no tools but is still recalled for and stored, with the rules in once", async () => {
  const { tools, ask, turn } = load(kf, { collectionId: "mine", memoryTools: false });
  for (const name of Object.keys(tools)) expect(tools[name](OWNER)).toBeNull();
  const out = await ask("where should I eat tonight?");
  expect(out.prependContext).toContain("## Memory");
  expect(out.prependContext).toContain("The user is vegetarian.");
  expect(out.prependContext).toContain("near Baner");
  const later = await ask("and tomorrow?", OWNER, [{ role: "user", content: "where should I eat tonight?", __openclaw: { modelPromptProjection: { text: out.prependContext } } }]);
  expect(later?.prependContext ?? "").not.toContain("## Memory");
  await turn();
  expect(kf.sent()).toHaveLength(1);
  // A stranger still gets nothing.
  expect(await ask("what's their cat called?", { ...OWNER, runId: "r9", senderIsOwner: false })).toBeUndefined();
});

test("an owner turn left without the memory tools by the tool policy says so in the log, once", async () => {
  const { ask, warnings } = load(kf, { collectionId: "mine" }, { denied: ["memory_find"] });
  expect(await ask("where should I eat tonight?")).toBeUndefined();
  expect(await ask("and tomorrow?", { ...OWNER, runId: "r2" })).toBeUndefined();
  expect(kf.calls).toEqual([]);
  expect(warnings.filter((w) => w.includes("not in the owner's tool list"))).toHaveLength(1);
});

test("a change that gets no answer says it may still have been saved; a lookup does not", async () => {
  kf.silentTools = true;
  const { tools, ask } = load(kf, { collectionId: "mine" });
  await ask("remember that I moved to Pune");
  const error = async (name: string) => JSON.parse((await tools[name](OWNER).execute("call-1", { text: "x", query: "x" })).content[0].text).error;
  expect(await error("memory_write")).toContain("the change may still have been saved");
  expect(await error("memory_find")).not.toContain("saved");
});
