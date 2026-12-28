// Knowledge Fabric's memory API as this plugin calls it: Collection's REST
// routes and the memory MCP tools.

export const DEFAULT_BASE_URL = "https://api.sarvam.ai/knowledge-fabric";
const MCP_PROTOCOL_VERSION = "2025-06-18";

/** A call KF refused or never answered; `status` is 0 when no answer came. */
export class KFError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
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
  }

  async createCollection(name: string, userNames: string[], timeoutMs?: number): Promise<string> {
    const memory_settings: Record<string, unknown> = { summary_enabled: true };
    if (userNames.length) memory_settings.user_names = userNames;
    const body = { type: "memory", name, memory_settings };
    const out = await this.rest("POST", "/api/v1/collections", body, timeoutMs);
    return String(out.id);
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
    const reply = JSON.parse(await this.send("POST", "/mcp/memory", body, timeoutMs, headers));
    if (reply.error) throw new KFError(400, String(reply.error.code ?? "mcp_error"), String(reply.error.message ?? ""));
    const content = (reply.result?.content ?? []) as { type?: string; text?: string }[];
    const text = content.map((c) => (c.type === "text" ? (c.text ?? "") : "")).join("");
    if (reply.result?.isError) throw new KFError(400, "tool_error", text || "the memory tool failed");
    return text;
  }

  private async rest(method: string, route: string, body?: unknown, timeoutMs?: number): Promise<Record<string, unknown>> {
    const raw = await this.send(method, route, body, timeoutMs);
    return raw.trim() ? (JSON.parse(raw) as Record<string, unknown>) : {};
  }

  private async send(
    method: string,
    route: string,
    body: unknown,
    timeoutMs?: number,
    headers: Record<string, string> = {},
  ): Promise<string> {
    let res: Response;
    try {
      res = await fetch(this.baseUrl + route, {
        method,
        headers: { Authorization: `Bearer ${this.apiKey}`, "Content-Type": "application/json", ...headers },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(timeoutMs ?? this.timeoutMs),
      });
    } catch (err) {
      throw new KFError(0, "unreachable", `KF did not answer: ${String(err)}`);
    }
    const raw = await res.text();
    if (!res.ok) {
      const [code, message] = errorOf(raw);
      throw new KFError(res.status, code, message);
    }
    return raw;
  }
}

function path(collectionId: string): string {
  return `/api/v1/collections/${encodeURIComponent(collectionId)}`;
}

// KF's error body is {"error": {"code", "message"}}.
function errorOf(raw: string): [string, string] {
  try {
    const err = JSON.parse(raw)?.error ?? {};
    return [String(err.code ?? ""), String(err.message ?? "")];
  } catch {
    return ["", raw.slice(0, 200)];
  }
}
