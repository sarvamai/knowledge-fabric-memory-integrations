import { mkdtempSync, readFileSync, statSync } from "node:fs";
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
  failRecalls: number[] = [];
  page = false; // answer 200 with an HTML page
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
      this.collections.push(body);
      return json(201, { id: `c${this.collections.length}` });
    }
    if (path.endsWith("/context")) return json(200, { context: this.context });
    if (path.endsWith("/recall")) {
      const status = this.failRecalls.shift();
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

function load(kf: FakeKF, config: Record<string, unknown> = {}) {
  const stateDir = mkdtempSync(join(tmpdir(), "kf-openclaw-"));
  const hooks: Hooks = {};
  const tools: Record<string, (ctx: any) => any> = {};
  const saved: any = {}; // stands in for openclaw.json
  const api = {
    pluginConfig: { apiKey: "sk_test_key", baseUrl: "https://kf.test", userNames: ["Asha Rao", "Asha"], ...config },
    logger: { debug() {}, info() {}, warn() {}, error() {} },
    runtime: {
      state: { resolveStateDir: () => stateDir },
      config: { mutateConfigFile: async ({ mutate }: any) => void mutate(saved) },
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
  const { hooks } = load(kf);
  const out = await hooks.before_prompt_build(
    { prompt: "where should I eat tonight?", messages: [] },
    { ...OWNER, toolNames: ["memory_find", "memory_write"] },
  );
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
  expect(kf.collections).toHaveLength(1);
  expect(saved.plugins.entries["sarvam-knowledge-fabric"].config).toEqual({ collectionId: "c1" });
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
