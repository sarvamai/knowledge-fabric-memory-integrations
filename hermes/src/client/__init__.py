"""Knowledge Fabric's memory API, as this plugin calls it: the Collection REST
routes (create, messages, context, recall) and the memory MCP tools.

Standard library only, so the plugin adds nothing to Hermes' pinned venv.
Connections are kept alive and reused; redirects are never followed; an
HTTPS_PROXY in the environment is used, as urllib would.
"""

from __future__ import annotations

import base64
import functools
import http.client
import json
import re
import select
import ssl
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BASE_URL = "https://api.sarvam.ai/knowledge-fabric"
MCP_PROTOCOL_VERSION = "2025-06-18"
USER_AGENT = "sarvam-knowledge-fabric-hermes/0.1"
MAX_RESPONSE_BYTES = 1 << 20
_POOL_SIZE = 2
_IDLE_SECONDS = 30.0  # under the idle timeout of a load balancer in front of KF
_LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})


@functools.cache
def _tls() -> ssl.SSLContext:
    """Loads the CA bundle once, on the first call to KF and not when Hermes starts."""
    return ssl.create_default_context()


@functools.cache
def client_for(base_url: str, api_key: str) -> KFClient:
    """One client, and so one set of open connections, per KF and key in the process."""
    return KFClient(base_url, api_key)


class KFError(Exception):
    """A call KF refused or never answered. ``status`` is 0 when no usable answer came."""

    def __init__(self, status: int, code: str, message: str, retry_after: float = 0.0) -> None:
        super().__init__(f"{status} {code}: {message}" if status else message)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after  # seconds, from a 429's Retry-After

    @property
    def retryable(self) -> bool:
        return self.status == 0 or self.status == 429 or self.status >= 500


@dataclass(frozen=True)
class Recalled:
    id: str
    type: str = ""
    text: str = ""
    updated_at: int = 0


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


class KFClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 10.0) -> None:
        try:
            url = urllib.parse.urlsplit((base_url or DEFAULT_BASE_URL).rstrip("/"))
            host, port = url.hostname or "", url.port
        except ValueError:  # a port that is not a number
            host, port = "", None
        # The key goes out with every call: https only, plain http for a local KF.
        if not host or not (url.scheme == "https" or (url.scheme == "http" and host in _LOOPBACK)):
            raise KFError(400, "bad_base_url", "base_url must be an https URL")
        self.base_url = urllib.parse.urlunsplit(url)
        self._https = url.scheme == "https"
        self._host, self._port, self._prefix = host, port, url.path
        self._api_key = api_key
        self._timeout = timeout
        self._proxy = _proxy_for(host) if self._https else None
        self._idle: list[tuple[http.client.HTTPConnection, float]] = []
        self._lock = threading.Lock()

    def create_collection(
        self, name: str, *, user_names: list[str] | None = None, time_zone: str = "", timeout: float | None = None
    ) -> str:
        """Create a memory collection and return its id."""
        settings: dict[str, Any] = {"summary_enabled": True}
        if user_names:
            settings["user_names"] = user_names
        if time_zone:
            settings["time_zone"] = time_zone
        body = {"type": "memory", "name": name, "memory_settings": settings}
        # Not repeated on a stale connection: a second create is a second collection.
        cid = self._rest("POST", "/api/v1/collections", body, timeout=timeout, repeatable=False).get("id")
        if not isinstance(cid, str) or not cid:
            raise KFError(0, "bad_response", "KF created a collection without an id")
        return cid

    def send_messages(
        self, collection_id: str, session_id: str, messages: list[dict[str, Any]], *, timeout: float | None = None
    ) -> None:
        # Repeatable: KF stores a message id once.
        self._rest(
            "POST",
            f"/api/v1/collections/{_seg(collection_id)}/messages",
            {"session_id": session_id, "messages": messages},
            timeout=timeout,
        )

    def context(self, collection_id: str, *, timeout: float | None = None) -> str:
        data = self._rest("GET", f"/api/v1/collections/{_seg(collection_id)}/context", timeout=timeout)
        return str(data.get("context") or "")

    def recall(
        self, collection_id: str, query: str, *, k: int, session_id: str = "", timeout: float | None = None
    ) -> list[Recalled]:
        body: dict[str, Any] = {"query": query, "k": k}
        if session_id:
            body["session_id"] = session_id
        data = self._rest("POST", f"/api/v1/collections/{_seg(collection_id)}/recall", body, timeout=timeout)
        memories = data.get("memories")
        return [
            Recalled(
                id=str(m.get("id") or ""),
                type=str(m.get("type") or ""),
                text=str(m.get("text") or ""),
                updated_at=_int(m.get("updated_at")),
            )
            for m in (memories if isinstance(memories, list) else [])
            if isinstance(m, dict)
        ]

    def call_tool(
        self, name: str, arguments: dict[str, Any], *, timeout: float | None = None, repeatable: bool = False
    ) -> str:
        """The tool's text answer. ``KFError`` when the tool reports an error."""
        # KF's MCP endpoint answers 400 unless both types are accepted.
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": MCP_PROTOCOL_VERSION}
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        reply = _json(self._send("POST", "/mcp/memory", body, headers, timeout, repeatable))
        if isinstance(reply.get("error"), dict):
            err = reply["error"]
            raise KFError(400, str(err.get("code", "mcp_error")), str(err.get("message", "")))
        result = reply.get("result") if isinstance(reply.get("result"), dict) else {}
        content = result.get("content") if isinstance(result.get("content"), list) else []
        text = "".join(str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text")
        if result.get("isError"):
            raise KFError(400, "tool_error", text or "the memory tool failed")
        return text

    def _rest(
        self, method: str, path: str, body: Any = None, *, timeout: float | None = None, repeatable: bool = True
    ) -> dict[str, Any]:
        raw = self._send(method, path, body, {}, timeout, repeatable)
        return _json(raw) if raw.strip() else {}

    def _send(
        self, method: str, path: str, body: Any, headers: dict[str, str], timeout: float | None, repeatable: bool
    ) -> str:
        """One request on a kept-alive connection. A reused connection the server
        has since closed is retried once on a new one, when the call is repeatable."""
        payload = json.dumps(body).encode() if body is not None else None
        h = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            **headers,
        }
        seconds = timeout or self._timeout
        while True:
            conn, reused = self._take(seconds)
            try:
                conn.request(method, self._prefix + path, body=payload, headers=h)
                resp = conn.getresponse()
                raw = resp.read(MAX_RESPONSE_BYTES + 1)
            except (OSError, http.client.HTTPException) as e:
                conn.close()
                if reused and isinstance(e, TimeoutError):
                    self._drop_idle()  # the network changed under us: the other kept connections are as dead
                elif reused and repeatable:
                    continue
                raise KFError(0, "unreachable", f"KF did not answer: {type(e).__name__}") from None
            except ValueError:  # a key or path http.client refuses to put on the wire
                conn.close()
                raise KFError(400, "bad_request", "the request could not be sent; check the API key") from None
            # Kept only when the answer was read to its end and the server will keep the connection.
            if len(raw) <= MAX_RESPONSE_BYTES and resp.isclosed() and not resp.will_close:
                self._give(conn)
            else:
                conn.close()
            break
        if len(raw) > MAX_RESPONSE_BYTES:
            raise KFError(0, "bad_response", "KF's answer was too large")
        if 300 <= resp.status < 400:
            # Never followed: a redirect would carry the key to another host.
            raise KFError(resp.status, "redirect", "KF answered a redirect; check base_url")
        if resp.status >= 400:
            raise KFError(resp.status, *_error_of(raw), retry_after=_seconds(resp.headers.get("Retry-After")))
        return raw.decode(errors="replace")

    def _take(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        """A kept connection that still looks alive, else a new one."""
        while True:
            with self._lock:
                conn, since = self._idle.pop() if self._idle else (None, 0.0)
            if conn is None:
                return self._connect(timeout), False
            # Idle too long, or readable with no request sent (closed by the server): not reused.
            if (
                conn.sock is None
                or time.monotonic() - since > _IDLE_SECONDS
                or select.select([conn.sock], [], [], 0)[0]
            ):
                conn.close()
                continue
            conn.sock.settimeout(timeout)
            return conn, True

    def _connect(self, timeout: float) -> http.client.HTTPConnection:
        if not self._https:
            return http.client.HTTPConnection(self._host, self._port, timeout=timeout)
        if self._proxy is None:
            return http.client.HTTPSConnection(self._host, self._port, timeout=timeout, context=_tls())
        # CONNECT through the proxy, then TLS to KF inside the tunnel.
        proxy_host, proxy_port, proxy_headers = self._proxy
        conn = http.client.HTTPSConnection(proxy_host, proxy_port, timeout=timeout, context=_tls())
        conn.set_tunnel(self._host, self._port or 443, headers=proxy_headers)
        return conn

    def _give(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            if len(self._idle) < _POOL_SIZE:
                self._idle.append((conn, time.monotonic()))
                return
        conn.close()

    def _drop_idle(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, []
        for conn, _ in idle:
            conn.close()


def _proxy_for(host: str) -> tuple[str, int, dict[str, str]] | None:
    """The environment's HTTPS proxy for ``host`` (HTTPS_PROXY, NO_PROXY), if it is an http:// one."""
    raw = urllib.request.getproxies().get("https")
    if not raw or urllib.request.proxy_bypass(host):
        return None
    url = urllib.parse.urlsplit(raw if "://" in raw else f"http://{raw}")
    if url.scheme != "http" or not url.hostname:
        return None
    headers = {}
    if url.username:
        login = f"{urllib.parse.unquote(url.username)}:{urllib.parse.unquote(url.password or '')}"
        headers["Proxy-Authorization"] = "Basic " + base64.b64encode(login.encode()).decode()
    return url.hostname, url.port or 80, headers


def _seconds(value: str | None) -> float:
    try:
        return max(float(value or 0), 0.0)
    except ValueError:  # an HTTP date: the default wait is used
        return 0.0


def _seg(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _json(raw: str) -> dict[str, Any]:
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise KFError(0, "bad_response", "KF's answer was not JSON")
    return data


def _error_of(raw: bytes) -> tuple[str, str]:
    """KF's error body is ``{"error": {"code", "message"}}``; any other body is not passed on."""
    try:
        err = json.loads(raw).get("error") or {}
        # The code goes to the log: a short word, whatever the server sent.
        return re.sub(r"[^a-z0-9_]", "", str(err.get("code", "")))[:40], str(err.get("message", ""))
    except (ValueError, AttributeError):
        return "", ""
