"""Knowledge Fabric's memory API, as this plugin calls it: the Collection REST
routes (create, messages, context, recall) and the memory MCP tools.

Standard library only, so the plugin adds nothing to Hermes' pinned venv.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BASE_URL = "https://api.sarvam.ai/knowledge-fabric"
MCP_PROTOCOL_VERSION = "2025-06-18"
_LIST_PAGE = 100


class KFError(Exception):
    """A call KF refused or never answered. ``status`` is 0 when no answer came."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(f"{status} {code}: {message}" if status else message)
        self.status = status
        self.code = code
        self.message = message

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
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    # ----- collections ----------------------------------------------------

    def create_collection(self, name: str, *, user_names: list[str] | None = None, time_zone: str = "") -> str:
        """Create a memory collection and return its id. ``KFError`` with
        ``name_taken`` when the org already has a live one of that name."""
        settings: dict[str, Any] = {"summary_enabled": True}
        if user_names:
            settings["user_names"] = user_names
        if time_zone:
            settings["time_zone"] = time_zone
        body = {"type": "memory", "name": name, "memory_settings": settings}
        return str(self._rest("POST", "/api/v1/collections", body)["id"])

    def find_collection(self, name: str) -> str:
        """The id of the memory collection called ``name``, or "". KF has no
        filter by name yet, so this pages through the org's collections."""
        offset = 0
        while True:
            page = self._rest("GET", f"/api/v1/collections?limit={_LIST_PAGE}&offset={offset}")
            for c in page.get("collections") or []:
                if c.get("name") == name and c.get("type") == "memory":
                    return str(c["id"])
            if not page.get("has_more"):
                return ""
            offset += _LIST_PAGE

    # ----- memory ---------------------------------------------------------

    def send_messages(self, collection_id: str, session_id: str, messages: list[dict[str, Any]]) -> None:
        self._rest(
            "POST",
            f"/api/v1/collections/{_seg(collection_id)}/messages",
            {"session_id": session_id, "messages": messages},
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
        return [
            Recalled(
                id=str(m.get("id", "")),
                type=str(m.get("type") or ""),
                text=str(m.get("text") or ""),
                updated_at=int(m.get("updated_at") or 0),
            )
            for m in data.get("memories") or []
        ]

    # ----- MCP tools --------------------------------------------------------

    def list_tools(self, *, timeout: float | None = None) -> list[Tool]:
        result = self._mcp("tools/list", {}, timeout=timeout)
        return [
            Tool(name=t["name"], description=t.get("description", ""), parameters=t.get("inputSchema") or {})
            for t in result.get("tools") or []
        ]

    def call_tool(self, name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> str:
        """The tool's text answer. ``KFError`` when the tool reports an error."""
        result = self._mcp("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        text = "".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text")
        if result.get("isError"):
            raise KFError(400, "tool_error", text or "the memory tool failed")
        return text

    # ----- transport --------------------------------------------------------

    def _rest(self, method: str, path: str, body: Any = None, *, timeout: float | None = None) -> dict[str, Any]:
        raw = self._send(method, self.base_url + path, body, {}, timeout)
        return json.loads(raw) if raw.strip() else {}

    def _mcp(self, method: str, params: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": MCP_PROTOCOL_VERSION}
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        reply = json.loads(self._send("POST", self.base_url + "/mcp/memory", body, headers, timeout))
        if "error" in reply:
            err = reply["error"]
            raise KFError(400, str(err.get("code", "mcp_error")), str(err.get("message", "")))
        return reply.get("result") or {}

    def _send(self, method: str, url: str, body: Any, headers: dict[str, str], timeout: float | None) -> str:
        h = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json", **headers}
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self._timeout) as resp:
                return resp.read().decode()
        except urllib.error.HTTPError as e:
            code, message = _error_of(e.read().decode(errors="replace"))
            raise KFError(e.code, code, message) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise KFError(0, "unreachable", f"KF did not answer: {e}") from None


def _seg(value: str) -> str:
    return urllib.parse.quote(value, safe="")


def _error_of(raw: str) -> tuple[str, str]:
    """KF's error body is ``{"error": {"code", "message"}}``."""
    try:
        err = json.loads(raw).get("error") or {}
        return str(err.get("code", "")), str(err.get("message", ""))
    except (ValueError, AttributeError):
        return "", raw[:200]
