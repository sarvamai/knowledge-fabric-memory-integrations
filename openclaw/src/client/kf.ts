// Knowledge Fabric's memory API as this plugin calls it: Collection's REST
// routes and the memory MCP tools.

export const DEFAULT_BASE_URL = "https://api.sarvam.ai/knowledge-fabric";
const MCP_PROTOCOL_VERSION = "2025-06-18";
const USER_AGENT = "sarvam-knowledge-fabric-openclaw/0.1";
const MAX_RESPONSE_BYTES = 1 << 20;
const LOOPBACK = new Set(["localhost", "127.0.0.1", "[::1]"]);

/** A call KF refused or never answered; `status` is 0 when no answer came. */
export class KFError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    /** Seconds, from a 429's Retry-After. */
    readonly retryAfter = 0,
  ) {
    super(status ? `${status} ${code}: ${message}` : message);
  }

  get retryable(): boolean {
    return this.status === 0 || this.status === 429 || this.status >= 500;
  }
}

export type Recalled = { id: string; type: string; text: string; updatedAt: number };

export type Message = {
  id: string;
  role: "user" | "agent";
  text: string;
  occurred_at: number;
  metadata?: Record<string, string>;
};

export class KFClient {
  private readonly baseUrl: string;

  constructor(
    baseUrl: string,
    private readonly apiKey: string,
    private readonly timeoutMs = 10_000,
  ) {
    this.baseUrl = (baseUrl || DEFAULT_BASE_URL).replace(/\/+$/, "");
    // The key goes out with every call: https only, plain http for a local KF.
    const url = URL.canParse(this.baseUrl) ? new URL(this.baseUrl) : undefined;
    if (!url || !(url.protocol === "https:" || (url.protocol === "http:" && LOOPBACK.has(url.hostname)))) {
      throw new KFError(400, "bad_base_url", "baseUrl must be an https URL");
    }
    // fetch refuses such a key on every call, which would look like KF being down.
    if (!/^[\x21-\x7e]+$/.test(apiKey)) throw new KFError(400, "bad_api_key", "the API key has characters a key cannot have");
  }

  async createCollection(name: string, userNames: string[], timeZone: string, timeoutMs?: number): Promise<string> {
    const memory_settings: Record<string, unknown> = { summary_enabled: true };
    if (userNames.length) memory_settings.user_names = userNames;
    if (timeZone) memory_settings.time_zone = timeZone;
    const body = { type: "memory", name, memory_settings };
    const out = await this.rest("POST", "/api/v1/collections", body, timeoutMs);
    if (typeof out.id !== "string" || !out.id) throw new KFError(0, "bad_response", "KF created a collection without an id");
    return out.id;
  }

  async sendMessages(collectionId: string, sessionId: string, messages: Message[]): Promise<void> {
    await this.rest("POST", `${path(collectionId)}/messages`, { session_id: sessionId, messages });
  }

  async context(collectionId: string, timeoutMs?: number): Promise<string> {
    const out = await this.rest("GET", `${path(collectionId)}/context`, undefined, timeoutMs);
    return typeof out.context === "string" ? out.context : "";
  }

  async recall(
    collectionId: string,
    query: string,
    opts: { k: number; sessionId?: string; timeoutMs?: number },
  ): Promise<Recalled[]> {
    const body: Record<string, unknown> = { query, k: opts.k };
    if (opts.sessionId) body.session_id = opts.sessionId;
    const out = await this.rest("POST", `${path(collectionId)}/recall`, body, opts.timeoutMs);
    const memories = Array.isArray(out.memories) ? (out.memories as Record<string, unknown>[]) : [];
    return memories.map((m) => ({
      id: String(m.id ?? ""),
      type: String(m.type ?? ""),
      text: String(m.text ?? ""),
      updatedAt: Number(m.updated_at ?? 0),
    }));
  }

  /** A memory tool's text answer; `KFError` when the tool reports an error. */
  async callTool(name: string, args: Record<string, unknown>, timeoutMs?: number): Promise<string> {
    const body = { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } };
    const headers = {
      Accept: "application/json, text/event-stream",
      "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
    };
    const reply = parse(await this.send("POST", "/mcp/memory", body, timeoutMs, headers));
    if (reply.error) throw new KFError(400, String(reply.error.code ?? "mcp_error"), String(reply.error.message ?? ""));
    const content = (reply.result?.content ?? []) as { type?: string; text?: string }[];
    const text = content.map((c) => (c.type === "text" ? (c.text ?? "") : "")).join("");
    if (reply.result?.isError) throw new KFError(400, "tool_error", text || "the memory tool failed");
    return text;
  }

  private async rest(method: string, route: string, body?: unknown, timeoutMs?: number): Promise<Record<string, unknown>> {
    const raw = await this.send(method, route, body, timeoutMs);
    return raw.trim() ? parse(raw) : {};
  }

  private async send(
    method: string,
    route: string,
    body: unknown,
    timeoutMs?: number,
    headers: Record<string, string> = {},
  ): Promise<string> {
    let res: Response;
    let raw: string;
    try {
      res = await fetch(this.baseUrl + route, {
        method,
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
          "Content-Type": "application/json",
          "User-Agent": USER_AGENT,
          ...headers,
        },
        body: body === undefined ? undefined : JSON.stringify(body),
        // One deadline for the whole call, body included.
        signal: AbortSignal.timeout(timeoutMs ?? this.timeoutMs),
        // Never followed: a redirected POST becomes a GET and would look delivered.
        redirect: "manual",
      });
      raw = await capped(res);
    } catch (err) {
      if (err instanceof KFError) throw err;
      throw new KFError(0, "unreachable", `KF did not answer: ${err instanceof Error ? err.name : "error"}`);
    }
    if (res.status >= 300 && res.status < 400) {
      throw new KFError(res.status, "redirect", "KF answered a redirect; check baseUrl");
    }
    if (!res.ok) {
      const [code, message] = errorOf(raw);
      throw new KFError(res.status, code, message, Math.max(Number(res.headers.get("Retry-After")) || 0, 0));
    }
    return raw;
  }
}

/** The body as text, refused past MAX_RESPONSE_BYTES. */
async function capped(res: Response): Promise<string> {
  const chunks: Uint8Array[] = [];
  let size = 0;
  for await (const chunk of (res.body ?? []) as AsyncIterable<Uint8Array>) {
    size += chunk.byteLength;
    if (size > MAX_RESPONSE_BYTES) throw new KFError(0, "bad_response", "KF's answer was too large");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function parse(raw: string): Record<string, any> {
  try {
    const data = JSON.parse(raw);
    if (data && typeof data === "object" && !Array.isArray(data)) return data;
  } catch {
    // falls through
  }
  throw new KFError(0, "bad_response", "KF's answer was not JSON");
}

function path(collectionId: string): string {
  return `/api/v1/collections/${encodeURIComponent(collectionId)}`;
}

// KF's error body is {"error": {"code", "message"}}.
function errorOf(raw: string): [string, string] {
  try {
    const err = JSON.parse(raw)?.error ?? {};
    // The code goes to the log: a short word, whatever the server sent.
    return [String(err.code ?? "").replace(/[^a-z0-9_]/g, "").slice(0, 40), String(err.message ?? "")];
  } catch {
    return ["", ""]; // any other body is not passed on
  }
}
