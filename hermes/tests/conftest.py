"""Load the plugin directory as the package ``hermes_kf``, with small stand-ins
for the Hermes modules it imports when Hermes itself isn't installed, and a
fake Knowledge Fabric server."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

_ROOT = Path(__file__).resolve().parents[1]
KEY = "sk_test_key"


def _stub_hermes() -> None:
    try:
        import agent.memory_provider  # noqa: F401
        import agent.secret_scope  # noqa: F401

        return
    except ImportError:
        pass
    agent = types.ModuleType("agent")
    mp = types.ModuleType("agent.memory_provider")
    ss = types.ModuleType("agent.secret_scope")

    class MemoryProvider:  # the parts of Hermes' base class the plugin relies on
        def system_prompt_block(self) -> str:
            return ""

    def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
        return threading.Thread(target=target, name=name, daemon=daemon, args=args, kwargs=kwargs or {})

    mp.MemoryProvider = MemoryProvider
    mp.spawn_context_thread = spawn_context_thread
    ss.get_secret = lambda name, default="": os.environ.get(name, default)
    agent.memory_provider, agent.secret_scope = mp, ss
    sys.modules.update({"agent": agent, "agent.memory_provider": mp, "agent.secret_scope": ss})


_stub_hermes()
if "hermes_kf" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "hermes_kf", _ROOT / "__init__.py", submodule_search_locations=[str(_ROOT)]
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["hermes_kf"] = _module
    _spec.loader.exec_module(_module)


class FakeKF:
    """The KF routes the plugin calls, in memory. ``fail_messages`` makes the
    next sends answer that status; ``recall_delay`` slows recall."""

    TOOLS = [
        {
            "name": n,
            "description": f"{n} description",
            "inputSchema": {
                "type": "object",
                "properties": {"collection_id": {"type": "string"}, "query": {"type": "string"}},
                "required": ["collection_id", "query"],
            },
        }
        for n in ("memory_find", "memory_read", "memory_write", "memory_modify", "memory_delete")
    ]

    def __init__(self) -> None:
        self.collections: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.seen_ids: set[tuple[str, str]] = set()
        self.recalls: list[dict] = []
        self.tool_calls: list[dict] = []
        self.context = '## Asha (memories call them "the user")\n- The user is vegetarian.  [01ABC]'
        self.memories = [
            {
                "id": "m1",
                "type": "preference",
                "text": "The user prefers places near Baner.",
                "updated_at": 1798453701194,
            }
        ]
        self.fail_messages: list[int] = []
        self.recall_delay = 0.0
        self.fail_tools_list = False
        self.lock = threading.Lock()


@pytest.fixture
def kf():
    fake = FakeKF()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _reply(self, status: int, body: dict | None = None) -> None:
            raw = json.dumps(body or {}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _error(self, status: int, code: str) -> None:
            self._reply(status, {"error": {"code": code, "message": code, "retryable": status >= 500}})

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def _route(self, method: str) -> None:
            if self.headers.get("Authorization") != f"Bearer {KEY}":
                return self._error(401, "unauthenticated")
            url = urlparse(self.path)
            parts = url.path.strip("/").split("/")
            body = self._body() if method == "POST" else {}
            with fake.lock:
                if url.path == "/mcp/memory":
                    if body["method"] == "tools/list":
                        if fake.fail_tools_list:
                            return self._error(503, "unavailable")
                        return self._reply(200, {"jsonrpc": "2.0", "id": body["id"], "result": {"tools": fake.TOOLS}})
                    fake.tool_calls.append(body["params"])
                    text = json.dumps({"results": [], "withheld_weak_matches": 0})
                    return self._reply(
                        200,
                        {"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": text}]}},
                    )
                if parts[:3] == ["api", "v1", "collections"] and len(parts) == 3:
                    if method == "POST":
                        if any(c["name"] == body["name"] for c in fake.collections.values()):
                            return self._error(409, "name_taken")
                        cid = f"c{len(fake.collections) + 1}"
                        fake.collections[cid] = {"id": cid, "type": "memory", **body}
                        return self._reply(201, {"id": cid})
                    q = parse_qs(url.query)
                    offset, limit = int(q["offset"][0]), int(q["limit"][0])
                    rows = list(fake.collections.values())
                    return self._reply(
                        200, {"collections": rows[offset : offset + limit], "has_more": offset + limit < len(rows)}
                    )
                cid, route = parts[3], parts[4]
                if cid not in fake.collections:
                    return self._error(404, "not_found")
                if route == "messages":
                    if fake.fail_messages:
                        return self._error(fake.fail_messages.pop(0), "unavailable")
                    new = [m for m in body["messages"] if (body["session_id"], m["id"]) not in fake.seen_ids]
                    fake.seen_ids.update((body["session_id"], m["id"]) for m in body["messages"])
                    fake.sent.append(body)
                    return self._reply(202, {"accepted": len(new), "duplicates": len(body["messages"]) - len(new)})
                if route == "context":
                    return self._reply(200, {"context": fake.context, "version": 1})
                if route == "recall":
                    fake.recalls.append(body)
                    delay = fake.recall_delay
            if route == "recall":
                if delay:
                    threading.Event().wait(delay)
                return self._reply(200, {"memories": fake.memories})
            return self._error(404, "no_route")

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield fake
    server.shutdown()


@pytest.fixture
def home(tmp_path, monkeypatch, kf):
    """A Hermes profile home configured for the fake KF."""
    monkeypatch.setenv("KNOWLEDGE_FABRIC_API_KEY", KEY)
    mod = sys.modules["hermes_kf"]
    mod.save_settings(tmp_path, {"base_url": kf.url, "user_names": "Asha Rao, Asha", "owner_ids": "telegram:42"})
    return tmp_path
