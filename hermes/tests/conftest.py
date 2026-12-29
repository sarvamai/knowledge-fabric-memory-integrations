"""Load the plugin directory as the package ``hermes_kf``, with small stand-ins
for the Hermes modules it imports when Hermes itself isn't installed, and a
fake Knowledge Fabric server."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest

_ROOT = Path(__file__).resolve().parents[1] / "src"
KEY = "sk_test_key"


def _stub_hermes() -> None:
    try:
        import hermes_sdk.memory  # noqa: F401

        return
    except ImportError:
        pass
    sdk = types.ModuleType("hermes_sdk")
    memory = types.ModuleType("hermes_sdk.memory")

    class Plugin:  # the parts of the SDK the entry file uses
        def setup(self, fn):
            return fn

        def memory(self, factory):
            self.memory_factory = factory

    class MemoryProvider:
        def system_prompt_block(self) -> str:
            return ""

    def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
        return threading.Thread(target=target, name=name, daemon=daemon, args=args, kwargs=kwargs or {})

    @dataclasses.dataclass
    class RecallStatus:
        provider_label: str
        count: int

    sdk.Plugin, sdk.SetupContext, sdk.memory = Plugin, object, memory
    memory.MemoryProvider, memory.spawn_context_thread = MemoryProvider, spawn_context_thread
    memory.RecallStatus = RecallStatus
    sys.modules.update({"hermes_sdk": sdk, "hermes_sdk.memory": memory})


_stub_hermes()
if "hermes_kf" not in sys.modules:
    _spec = importlib.util.spec_from_file_location(
        "hermes_kf", _ROOT / "__init__.py", submodule_search_locations=[str(_ROOT)]
    )
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["hermes_kf"] = _module
    _spec.loader.exec_module(_module)


class FakeKF:
    """The KF routes the plugin calls, in memory, over HTTP/1.1 so connections are kept alive.

    Faults: ``fail_messages`` and ``fail_recalls`` answer the next calls with those
    statuses (a 429 with ``Retry-After: 120``); ``recall_delay``, ``context_delay``
    and ``create_delay`` slow those routes; ``recall_drip`` answers recall a byte at
    a time; ``close_after_reply`` drops the connection without saying so; ``html``
    answers 200 with a page; ``redirect_to`` answers 302."""

    def __init__(self) -> None:
        self.collections: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.seen_ids: set[tuple[str, str]] = set()
        self.recalls: list[dict] = []
        self.tool_calls: list[dict] = []
        self.requests: list[tuple[str, str, str | None]] = []  # method, path, Authorization
        self.connections = 0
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
        self.fail_recalls: list[int] = []
        self.recall_delay = 0.0
        self.context_delay = 0.0
        self.create_delay = 0.0
        self.recall_drip = False
        self.close_after_reply = False
        self.html = False
        self.redirect_to = ""
        self.lock = threading.Lock()


def serve(fake: FakeKF):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            fake.connections += 1

        def log_message(self, *args):  # quiet
            pass

        def _send(self, status: int, raw: bytes, content_type: str = "application/json", extra=()) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)
            if fake.close_after_reply:
                self.close_connection = True  # an idle socket the server dropped

        def _reply(self, status: int, body: dict | None = None) -> None:
            self._send(status, json.dumps(body or {}).encode())

        def _error(self, status: int, code: str) -> None:
            body = {"error": {"code": code, "message": code, "retryable": status >= 500}}
            self._send(status, json.dumps(body).encode(), extra=[("Retry-After", "120")] if status == 429 else ())

        def _route(self, method: str) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            url = urlparse(self.path)
            fake.requests.append((method, url.path, self.headers.get("Authorization")))
            if fake.redirect_to:
                return self._send(302, b"", extra=[("Location", fake.redirect_to)])
            if fake.html:
                return self._send(200, b"<html>maintenance</html>", "text/html")
            if self.headers.get("Authorization") != f"Bearer {KEY}":
                return self._error(401, "unauthenticated")
            parts = url.path.strip("/").split("/")
            with fake.lock:
                if url.path == "/mcp/memory":
                    fake.tool_calls.append(body["params"])
                    text = json.dumps({"results": [], "withheld_weak_matches": 0})
                    return self._reply(
                        200,
                        {"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": text}]}},
                    )
                if parts[:3] == ["api", "v1", "collections"] and len(parts) == 3:
                    threading.Event().wait(fake.create_delay)
                    cid = f"c{len(fake.collections) + 1}"
                    fake.collections[cid] = {"id": cid, "type": "memory", **body}
                    return self._reply(201, {"id": cid})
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
                    delay = fake.context_delay
            if route == "context":
                threading.Event().wait(delay)
                return self._reply(200, {"context": fake.context, "version": 1})
            with fake.lock:
                if route != "recall":
                    return self._error(404, "no_route")
                fake.recalls.append(body)
                status = fake.fail_recalls.pop(0) if fake.fail_recalls else 0
            if status:
                return self._error(status, "unavailable")
            if fake.recall_delay:
                threading.Event().wait(fake.recall_delay)
            raw = json.dumps({"memories": fake.memories}).encode()
            if not fake.recall_drip:
                return self._send(200, raw)
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            for i in range(len(raw)):  # each byte arrives inside any socket timeout
                self.wfile.write(raw[i : i + 1])
                self.wfile.flush()
                threading.Event().wait(0.2)

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}"
    return server


@pytest.fixture
def kf():
    fake = FakeKF()
    server = serve(fake)
    yield fake
    server.shutdown()


@pytest.fixture
def home(tmp_path, monkeypatch, kf):
    """A Hermes profile home configured for the fake KF."""
    monkeypatch.setenv("SARVAM_KNOWLEDGE_FABRIC_API_KEY", KEY)
    mod = sys.modules["hermes_kf.plugin"]
    mod.save_settings(tmp_path, {"base_url": kf.url, "user_names": "Asha Rao, Asha", "owner_ids": "telegram:42"})
    return tmp_path


@pytest.fixture(autouse=True)
def _no_bound_profiles():
    yield
    sys.modules["hermes_kf.plugin"]._services.clear()
