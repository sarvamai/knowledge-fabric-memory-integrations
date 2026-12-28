"""Knowledge Fabric memory provider for Hermes Agent.

One Hermes profile is one person's memory: one KF memory collection. Before
each turn the provider recalls memories for the user's message; after each
turn it sends the turn to KF, which extracts memories in the background. The
system prompt carries KF's context block (who the user is, rules, recent
memories) and the memory rules. KF's memory tools (find, read, write, modify,
delete) are offered as provider tools.

On messaging platforms memory is on only in direct chats with the owner
(``owner_ids``); anyone else, and every group chat, gets the agent without memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.memory_provider import MemoryProvider
from agent.secret_scope import get_secret

try:
    from agent.memory_provider import spawn_context_thread
except ImportError:  # Hermes before spawn_context_thread

    def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):  # type: ignore[no-redef]
        return threading.Thread(target=target, name=name, daemon=daemon, args=args, kwargs=kwargs or {})


from . import render
from .kf import DEFAULT_BASE_URL, KFClient, KFError, Tool

logger = logging.getLogger(__name__)

NAME = "knowledge-fabric"
API_KEY_ENV = "KNOWLEDGE_FABRIC_API_KEY"
# Surfaces only the person at the machine can use: no owner check.
LOCAL_PLATFORMS = frozenset({"cli", "gui", "tui", "acp", "desktop"})
TOOLS = ("memory_find", "memory_read", *render.WRITE_TOOLS)
_CONTEXT_TIMEOUT = 3.0
_SHUTDOWN_WAIT = 5.0
_TOOL_TIMEOUT = 30.0
_QUERY_MAX_CHARS = 2000
_SPOOL_MAX = 1000


@dataclass(frozen=True)
class Settings:
    base_url: str = DEFAULT_BASE_URL
    collection_id: str = ""
    owner_ids: tuple[str, ...] = ()
    user_names: tuple[str, ...] = ()
    time_zone: str = ""
    recall_limit: int = 5
    recall_timeout_seconds: float = 1.5
    memory_tools: bool = True


def config_path(hermes_home: str | Path) -> Path:
    return Path(hermes_home) / NAME / "config.json"


def load_settings(hermes_home: str | Path) -> Settings:
    try:
        raw = json.loads(config_path(hermes_home).read_text())
    except (OSError, ValueError):
        raw = {}
    return Settings(
        base_url=str(raw.get("base_url") or DEFAULT_BASE_URL),
        collection_id=str(raw.get("collection_id") or ""),
        owner_ids=_list(raw.get("owner_ids")),
        user_names=_list(raw.get("user_names")),
        time_zone=str(raw.get("time_zone") or ""),
        recall_limit=int(raw.get("recall_limit") or 5),
        recall_timeout_seconds=float(raw.get("recall_timeout_seconds") or 1.5),
        memory_tools=bool(raw.get("memory_tools", True)),
    )


def save_settings(hermes_home: str | Path, values: dict[str, Any]) -> None:
    """Merge ``values`` into the config file; secrets never go here."""
    path = config_path(hermes_home)
    try:
        current = json.loads(path.read_text())
    except (OSError, ValueError):
        current = {}
    current.update({k: v for k, v in values.items() if k != "api_key" and v is not None})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2))
    os.replace(tmp, path)


def collection_name(hermes_home: str | Path) -> str:
    """``hermes-<profile>-<random>``. Unique per install: an API key names an org,
    not a person, so two people's installs must never meet on one name."""
    home = Path(hermes_home)
    profile = home.name if home.parent.name == "profiles" else "default"
    return f"hermes-{profile}-{secrets.token_hex(4)}"


def ensure_collection(
    client: KFClient, hermes_home: str | Path, settings: Settings, *, timeout: float | None = None
) -> str:
    """The profile's collection id: the configured one, else a new collection,
    saved for next time. An existing collection is reused only by its id."""
    if settings.collection_id:
        return settings.collection_id
    cid = client.create_collection(
        collection_name(hermes_home),
        user_names=list(settings.user_names),
        time_zone=settings.time_zone,
        timeout=timeout,
    )
    save_settings(hermes_home, {"collection_id": cid})
    return cid


class KnowledgeFabricMemoryProvider(MemoryProvider):
    def __init__(self) -> None:
        self._home: Path | None = None
        self._settings = Settings()
        self._client: KFClient | None = None
        self._cid = ""
        self._session_id = ""
        self._platform = ""
        self._writes = False
        self._enabled = False
        self._author: Any = None
        self._context = ""
        self._tools: list[Tool] = []
        self._recall_key: tuple[str, str] | None = None
        self._recall_block = ""
        self._lock = threading.Lock()
        self._spool_lock = threading.Lock()
        self._outbox: queue.Queue[tuple[str, list[dict[str, Any]]] | None] = queue.Queue()
        self._sender: threading.Thread | None = None
        self._inflight: tuple[str, list[dict[str, Any]]] | None = None

    @property
    def name(self) -> str:
        return NAME

    # ----- setup ------------------------------------------------------------

    def is_available(self) -> bool:
        return bool(_api_key())

    def unavailable_reason(self) -> str:
        return f"Set {API_KEY_ENV} with `hermes memory setup`."

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [
            {
                "key": "api_key",
                "description": "Knowledge Fabric API key (sk_...)",
                "secret": True,
                "required": True,
                "env_var": API_KEY_ENV,
            },
            {
                "key": "user_names",
                "description": "The names you go by, comma-separated, full name first",
                "default": "",
            },
            {
                "key": "owner_ids",
                "description": "Messaging platforms only: your ids there as platform:id, comma-separated "
                "(e.g. telegram:123456). Memory stays off for anyone else and in group chats.",
                "default": "",
            },
            {
                "key": "collection_id",
                "description": "Existing memory collection id to reuse (e.g. from another machine); "
                "empty creates a new memory",
                "default": "",
            },
            {"key": "base_url", "description": "Knowledge Fabric URL", "default": DEFAULT_BASE_URL},
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        # A blank collection id means "keep mine", never "forget it".
        save_settings(hermes_home, {k: v for k, v in values.items() if k != "collection_id" or str(v or "").strip()})

    def post_setup(self, hermes_home: str, config: dict[str, Any]) -> None:
        """Create the profile's collection now, so the first chat has memory."""
        settings = load_settings(hermes_home)
        try:
            client = KFClient(settings.base_url, _api_key())
            cid = ensure_collection(client, hermes_home, settings)
            client.context(cid)  # a mistyped id fails here, not in the first chat
            print(f"Knowledge Fabric memory collection: {cid}")
        except KFError as e:
            print(f"Could not set up the Knowledge Fabric memory collection: {e}")

    # ----- lifecycle ----------------------------------------------------------

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        self._home = Path(kwargs["hermes_home"])
        self._settings = load_settings(self._home)
        self._client = KFClient(self._settings.base_url, _api_key())
        self._session_id = session_id
        self._platform = str(kwargs.get("platform") or "")
        self._writes = (kwargs.get("agent_context") or "primary") == "primary"
        self._author = kwargs.get("user_id")
        try:
            self._cid = ensure_collection(self._client, self._home, self._settings, timeout=_CONTEXT_TIMEOUT)
        except KFError as e:
            logger.warning("knowledge-fabric: no memory collection (%s); memory is off", e.code or e.status)
            return
        if self._is_group(kwargs.get("chat_type"), kwargs.get("chat_id"), kwargs.get("user_id")):
            return
        if not self._is_owner(self._author):
            return
        self._enabled = True
        kf_up = True
        try:
            self._context = self._client.context(self._cid, timeout=_CONTEXT_TIMEOUT)
        except KFError as e:
            kf_up = not e.retryable
            logger.warning("knowledge-fabric: context unavailable (%s)", e.code or e.status)
        if self._settings.memory_tools:
            # KF's live tool text wins over the snapshot shipped with the plugin;
            # when KF just failed to answer, don't wait on it a second time.
            tools = snapshot_tools()
            if kf_up:
                try:
                    tools = self._client.list_tools(timeout=_CONTEXT_TIMEOUT)
                except KFError as e:
                    logger.info("knowledge-fabric: using the bundled tool list (%s)", e.code or e.status)
            allowed = TOOLS if self._writes else TOOLS[:2]
            self._tools = [t for t in tools if t.name in allowed]
        if self._writes:
            self._sender = spawn_context_thread(self._send_loop, name="knowledge-fabric-sync")
            self._sender.start()

    def system_prompt_block(self) -> str:
        if not self._enabled:
            return ""
        parts = [render.rules([t.name for t in self._tools]), render.user_memory(self._context)]
        return "\n\n".join(p for p in parts if p)

    def on_turn_start(self, turn_number: int, message: str, author_id: Any = None) -> None:
        if author_id is not None:
            self._author = author_id

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if not self._enabled or not self._is_owner(self._author) or not query.strip():
            return ""
        sid = session_id or self._session_id
        key = (sid, query)
        with self._lock:
            if key == self._recall_key:
                return self._recall_block
        try:
            memories = self._client.recall(
                self._cid,
                query[:_QUERY_MAX_CHARS],
                k=self._settings.recall_limit,
                session_id=sid,
                timeout=self._settings.recall_timeout_seconds,
            )
        except KFError as e:
            logger.info("knowledge-fabric: recall skipped (%s)", e.code or e.status)
            memories = []
        block = render.recalled(memories, known=self._context)
        with self._lock:
            self._recall_key, self._recall_block = key, block
        return block

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        turn_author: dict[str, Any] | None = None,
    ) -> None:
        if not (self._enabled and self._writes):
            return
        author = turn_author or {}
        if author.get("is_bot") or not self._is_owner(author.get("id", self._author)):
            return
        sid = session_id or self._session_id
        now = int(time.time() * 1000)
        batch = [
            self._message(sid, role, text, now + i)
            for i, (role, text) in enumerate(
                (("user", render.strip_recalled(user_content or "")), ("agent", (assistant_content or "").strip()))
            )
            if text
        ]
        if batch:
            self._outbox.put((sid, batch))

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        # Hermes routes tools by the names it reads at registration, before
        # initialize(); after it, only the session's own tools are offered.
        if self._home is None:
            tools = snapshot_tools()
        elif self._enabled:
            tools = self._tools
        else:
            return []
        return [
            {"name": t.name, "description": t.description, "parameters": _without_collection(t.parameters)}
            for t in tools
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if not self._enabled or tool_name not in {t.name for t in self._tools}:
            return json.dumps({"error": f"{tool_name} is not available"})
        # The model never picks the collection: it is always this profile's.
        arguments = {**args, "collection_id": self._cid}
        try:
            text = self._client.call_tool(tool_name, arguments, timeout=_TOOL_TIMEOUT)
        except KFError as e:
            return json.dumps({"error": e.message or str(e)})
        try:
            json.loads(text)
            return text
        except ValueError:
            return json.dumps({"result": text})

    def shutdown(self) -> None:
        """Give the sender a moment, then keep on disk whatever it has not sent."""
        if not self._sender:
            return
        self._outbox.put(None)
        self._sender.join(timeout=_SHUTDOWN_WAIT)
        # The turn being sent may still land; kept too, KF stores it once.
        unsent = [self._inflight] if self._sender.is_alive() and self._inflight else []
        while True:
            try:
                item = self._outbox.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                unsent.append(item)
        if unsent:
            self._spool(unsent)

    # ----- delivery -----------------------------------------------------------

    def _message(self, session_id: str, role: str, text: str, at: int) -> dict[str, Any]:
        # The same id on a resend, so KF stores the message once.
        digest = hashlib.sha256(f"{session_id}\0{role}\0{at}\0{text}".encode()).hexdigest()[:32]
        return {
            "id": digest,
            "role": role,
            "text": text,
            "occurred_at": at,
            "metadata": {"source": "hermes", "platform": self._platform},
        }

    def _send_loop(self) -> None:
        self._flush_spool()
        while True:
            item = self._outbox.get()
            if item is None:
                return
            self._inflight = item
            delivered = self._deliver(*item)
            self._inflight = None
            if delivered:
                self._flush_spool()

    def _deliver(self, session_id: str, batch: list[dict[str, Any]]) -> bool:
        """Send one turn; a failure a retry can fix goes to the spool."""
        try:
            self._client.send_messages(self._cid, session_id, batch)
            return True
        except KFError as e:
            if e.retryable:
                self._spool([(session_id, batch)])
            else:
                logger.warning("knowledge-fabric: turn not stored (%s %s)", e.status, e.code)
            return False

    def _spool_path(self) -> Path:
        return Path(self._home) / NAME / "unsent.jsonl"

    def _spool(self, entries: list[tuple[str, list[dict[str, Any]]]]) -> None:
        """Add turns to the file of unsent ones, keeping the newest ``_SPOOL_MAX``."""
        with self._spool_lock:
            lines = self._spool_lines() + [json.dumps({"session_id": s, "messages": m}) for s, m in entries]
            self._write_spool(lines[-_SPOOL_MAX:])

    def _spool_lines(self) -> list[str]:
        try:
            return [line for line in self._spool_path().read_text().splitlines() if line.strip()]
        except OSError:
            return []

    def _write_spool(self, lines: list[str]) -> None:
        # Conversation text: readable by the user only.
        path = self._spool_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write("".join(line + "\n" for line in lines))
        os.replace(tmp, path)

    def _flush_spool(self) -> None:
        """Resend turns kept while KF was unreachable, oldest first; stop at the first failure."""
        with self._spool_lock:
            lines = self._spool_lines()
        if not lines:
            return
        done = 0
        for line in lines:
            try:
                entry = json.loads(line)
                session_id, messages = entry["session_id"], entry["messages"]
            except (ValueError, KeyError, TypeError):
                logger.warning("knowledge-fabric: dropped an unreadable kept turn")
                done += 1
                continue
            try:
                self._client.send_messages(self._cid, session_id, messages)
            except KFError as e:
                if e.retryable:
                    break
                logger.warning("knowledge-fabric: dropped a kept turn (%s %s)", e.status, e.code)
            done += 1
        with self._spool_lock:
            self._write_spool(self._spool_lines()[done:])

    # ----- who gets memory ----------------------------------------------------

    def _is_owner(self, author_id: Any) -> bool:
        if self._platform in LOCAL_PLATFORMS:
            return True
        if author_id is None or not self._settings.owner_ids:
            return False
        author = str(author_id)
        return author in self._settings.owner_ids or f"{self._platform}:{author}" in self._settings.owner_ids

    def _is_group(self, chat_type: Any, chat_id: Any, user_id: Any) -> bool:
        """Anything but a direct chat. Without Hermes' ``chat_type``, a chat whose
        id isn't the person's own counts as a group."""
        if self._platform in LOCAL_PLATFORMS:
            return False
        if chat_type:
            return str(chat_type) != "dm"
        if chat_id is None or user_id is None:
            return False
        return str(chat_id) != str(user_id)


def snapshot_tools() -> list[Tool]:
    """KF's memory tools as of this release (``tools.json``, from KF's MCP tools/list)."""
    raw = json.loads((Path(__file__).parent / "tools.json").read_text())
    return [Tool(name=t["name"], description=t["description"], parameters=t["parameters"]) for t in raw]


def _api_key() -> str:
    return (get_secret(API_KEY_ENV, "") or "").strip()


def _list(value: Any) -> tuple[str, ...]:
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    return tuple(s for s in (str(x).strip() for x in items) if s)


def _without_collection(schema: dict[str, Any]) -> dict[str, Any]:
    """The tool's parameters without ``collection_id``, which the provider fills in."""
    props = {k: v for k, v in (schema.get("properties") or {}).items() if k != "collection_id"}
    out = {**schema, "properties": props}
    if "required" in schema:
        out["required"] = [r for r in schema["required"] if r != "collection_id"]
    return out


def register(ctx: Any) -> None:
    ctx.register_memory_provider(KnowledgeFabricMemoryProvider())
