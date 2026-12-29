"""Knowledge Fabric memory provider for Hermes Agent.

One Hermes profile is one person's memory: one KF memory collection. Recall
before each turn, the turn sent to KF after it, KF's context block and memory
tools. On messaging platforms, only the owner's direct chats get memory.

Every hook fails open: when KF is slow, down or wrong, the agent answers
without memory and nothing here raises into Hermes.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import logging
import os
import queue
import secrets
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_sdk.memory import MemoryProvider, spawn_context_thread

try:
    import fcntl
except ImportError:  # Windows: one process at a time is all the lock can promise
    fcntl = None  # type: ignore[assignment]

from ..client import DEFAULT_BASE_URL, KFClient, KFError, Tool
from . import render

logger = logging.getLogger(__name__)

NAME = "sarvam-knowledge-fabric"
API_KEY_ENV = "SARVAM_KNOWLEDGE_FABRIC_API_KEY"
# Surfaces only the person at the machine can use: no owner check.
LOCAL_PLATFORMS = frozenset({"cli", "gui", "tui", "acp", "desktop"})
TOOLS = ("memory_find", "memory_read", *render.WRITE_TOOLS)
_CONTEXT_TIMEOUT = 3.0
_CONTEXT_WAIT = 1.0  # how long the system prompt waits for the context block
_SHUTDOWN_WAIT = 1.5
_TOOL_TIMEOUT = 30.0
_QUERY_MAX_CHARS = 2000
_QUERY_MIN_CHARS = 3  # Hermes already drops "ok", "thanks" and slash commands
_SPOOL_MAX = 1000
_SPOOL_MAX_BYTES = 8 << 20
_BREAKER_FAILURES = 2
_BREAKER_COOLDOWN = 30.0
_now = time.monotonic

Turn = tuple[str, list[dict[str, Any]]]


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
    """The profile's settings; a missing, unreadable or out-of-range value takes its default."""
    try:
        raw = json.loads(config_path(hermes_home).read_text())
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict):
        raw = {}

    def number(key: str, default: float, low: float, high: float) -> float:
        try:
            return min(max(float(raw.get(key) or default), low), high)
        except (TypeError, ValueError):
            return default

    return Settings(
        base_url=str(raw.get("base_url") or DEFAULT_BASE_URL),
        collection_id=str(raw.get("collection_id") or ""),
        # platform:id only: a bare id would match the same number on any platform.
        owner_ids=tuple(o for o in _list(raw.get("owner_ids")) if ":" in o),
        user_names=_list(raw.get("user_names")),
        time_zone=str(raw.get("time_zone") or ""),
        recall_limit=int(number("recall_limit", 5, 1, 20)),
        recall_timeout_seconds=number("recall_timeout_seconds", 1.5, 0.5, 5.0),
        memory_tools=raw.get("memory_tools", True) is not False,
    )


def save_settings(hermes_home: str | Path, values: dict[str, Any]) -> None:
    path = config_path(hermes_home)
    with _path_lock(path):
        try:
            current = json.loads(path.read_text())
        except (OSError, ValueError):
            current = {}
        current.update({k: v for k, v in values.items() if k != "api_key" and v is not None})
        _write_private(path, json.dumps(current, indent=2))


def collection_name(hermes_home: str | Path) -> str:
    """Unique per install: an API key names an org, so two people's installs must not share a name."""
    home = Path(hermes_home)
    profile = home.name if home.parent.name == "profiles" else "default"
    return f"hermes-{profile}-{secrets.token_hex(4)}"


def ensure_collection(client: KFClient, hermes_home: str | Path, *, timeout: float | None = None) -> str:
    """The configured collection id, else a new collection, saved for next time.
    One at a time per profile, across processes too, so two sessions starting together make one."""
    with _file_lock(Path(hermes_home) / NAME / "collection.lock"):
        settings = load_settings(hermes_home)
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


class _Call:
    """``fn`` on its own thread, so the caller can wait a fixed time on the clock:
    a socket timeout covers neither DNS nor a server that answers a byte at a time."""

    def __init__(self, fn: Callable[[], Any], name: str) -> None:
        self.result: Any = None
        self.error: BaseException | None = None
        self._fn = fn
        self._thread = spawn_context_thread(self._run, name=name)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.result = self._fn()
        except Exception as e:  # noqa: BLE001 - handed to the waiter
            self.error = e

    def done(self, wait: float) -> bool:
        self._thread.join(wait)
        return not self._thread.is_alive()


class _Breaker:
    """Stops calling a KF that is down: after two failures in a row, no call for
    30 s, then one probe. A refused key or a missing collection turns memory off
    for the session, since a retry will not fix it."""

    def __init__(self) -> None:
        self._failures = 0
        self._open_until = 0.0
        self.latched = False
        self._lock = threading.Lock()

    def allows(self) -> bool:
        return not self.latched and _now() >= self._open_until

    def succeeded(self) -> None:
        with self._lock:
            self._failures = 0

    def failed(self, error: BaseException | None) -> None:
        """``error`` is None when the call ran out of time."""
        status = error.status if isinstance(error, KFError) else 0
        with self._lock:
            if status in (401, 403, 404):
                if not self.latched:
                    logger.warning("%s: KF refused the key or the collection (%s); memory is off", NAME, status)
                self.latched = True
            elif status == 0 or status == 429 or status >= 500:
                self._failures += 1
                if self._failures >= _BREAKER_FAILURES:
                    self._open_until = _now() + _BREAKER_COOLDOWN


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
        self._context_call: _Call | None = None
        self._tools: list[Tool] = []
        self._recall_key: tuple[str, str] | None = None
        self._recall_block = ""
        self._breaker = _Breaker()
        self._lock = threading.Lock()
        self._outbox: queue.Queue[Turn | None] = queue.Queue()
        self._sender: threading.Thread | None = None
        self._inflight: Turn | None = None
        self._stop = threading.Event()
        self._spool_trimmed = False

    @property
    def name(self) -> str:
        return NAME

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
        try:
            client = KFClient(load_settings(hermes_home).base_url, _api_key(hermes_home))
            cid = ensure_collection(client, hermes_home)
            client.context(cid)  # a mistyped id fails here, not in the first chat
            print(f"Knowledge Fabric memory collection: {cid}")
        except KFError as e:
            print(f"Could not set up the Knowledge Fabric memory collection: {e}")

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        try:
            self._initialize(session_id, **kwargs)
        except Exception as e:  # noqa: BLE001 - a broken memory must not stop the agent
            self._enabled = False
            logger.warning("%s: memory is off (%s)", NAME, _describe(e))

    def _initialize(self, session_id: str, **kwargs: Any) -> None:
        self._home = Path(kwargs["hermes_home"])
        self._settings = load_settings(self._home)
        self._session_id = session_id
        self._platform = str(kwargs.get("platform") or "")
        context = kwargs.get("agent_context") or "primary"
        self._writes = context == "primary"
        self._author = kwargs.get("user_id")
        # Who may use memory is settled before anything is created or fetched for them.
        if self._is_group(kwargs.get("chat_type"), kwargs.get("chat_id"), kwargs.get("user_id")):
            return
        if not self._is_owner(self._author):
            return
        self._client = KFClient(self._settings.base_url, _api_key(self._home))
        self._cid = ensure_collection(self._client, self._home, timeout=_CONTEXT_TIMEOUT)
        self._enabled = True
        if self._settings.memory_tools:
            allowed = TOOLS if self._writes else TOOLS[:2]
            self._tools = [t for t in bundled_tools() if t.name in allowed]
        if not self._writes:
            return  # subagents and cron runs recall, but need neither the block nor a sender
        # Fetched while Hermes finishes starting; also opens the connection recall reuses.
        client, cid = self._client, self._cid
        self._context_call = _Call(lambda: client.context(cid, timeout=_CONTEXT_TIMEOUT), f"{NAME}-context")
        self._sender = spawn_context_thread(self._send_loop, name=f"{NAME}-sync")
        self._sender.start()

    def system_prompt_block(self) -> str:
        if not self._enabled:
            return ""
        call, self._context_call = self._context_call, None
        if call is not None:
            if call.done(_CONTEXT_WAIT) and call.error is None:
                self._context = str(call.result or "")
                self._breaker.succeeded()
            else:
                self._breaker.failed(call.error)
                logger.info("%s: no context block (%s)", NAME, _describe(call.error))
        parts = [render.rules([t.name for t in self._tools]), render.user_memory(self._context)]
        return "\n\n".join(p for p in parts if p)

    def on_turn_start(self, turn_number: int, message: str, author_id: Any = None, **kwargs: Any) -> None:
        if author_id is not None:
            self._author = author_id

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        try:
            return self._prefetch(query, session_id or self._session_id)
        except Exception as e:  # noqa: BLE001
            logger.debug("%s: recall skipped (%s)", NAME, _describe(e))
            return ""

    def _prefetch(self, query: str, session_id: str) -> str:
        if not self._enabled or not self._is_owner(self._author):
            return ""
        if len("".join(query.split())) < _QUERY_MIN_CHARS:
            return ""
        key = (session_id, query)
        with self._lock:
            if key == self._recall_key:
                return self._recall_block
        if not self._breaker.allows():
            return ""
        client, cid, settings = self._client, self._cid, self._settings
        budget = settings.recall_timeout_seconds
        call = _Call(
            lambda: client.recall(
                cid, query[:_QUERY_MAX_CHARS], k=settings.recall_limit, session_id=session_id, timeout=budget
            ),
            f"{NAME}-recall",
        )
        if not call.done(budget) or call.error is not None:
            self._breaker.failed(call.error)
            logger.info("%s: recall skipped (%s)", NAME, _describe(call.error))
            return ""
        self._breaker.succeeded()
        block = render.recalled(call.result, known=self._context)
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
        author = turn_author if isinstance(turn_author, dict) else {}
        if author.get("is_bot") or not self._is_owner(author.get("id", self._author)):
            return
        sid = session_id or self._session_id
        now = int(time.time() * 1000)
        batch = [
            self._message(sid, role, text, now + i)
            for i, (role, text) in enumerate(
                (("user", str(user_content or "").strip()), ("agent", str(assistant_content or "").strip()))
            )
            if text
        ]
        if batch:
            self._outbox.put((sid, batch))

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        # Hermes reads tool names at registration, before initialize().
        tools = bundled_tools() if self._home is None else self._tools
        return [
            {"name": t.name, "description": t.description, "parameters": _without_collection(t.parameters)}
            for t in tools
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        if not self._enabled or tool_name not in {t.name for t in self._tools}:
            return json.dumps({"error": f"{tool_name} is not available"})
        try:
            # The model never picks the collection: it is always this profile's.
            arguments = {**(args if isinstance(args, dict) else {}), "collection_id": self._cid}
            text = self._client.call_tool(
                tool_name, arguments, timeout=_TOOL_TIMEOUT, repeatable=tool_name in TOOLS[:2]
            )
        except KFError as e:
            return json.dumps({"error": e.message or f"memory failed ({e.status})"})
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": f"memory failed ({type(e).__name__})"})
        try:
            json.loads(text)
            return text
        except ValueError:
            return json.dumps({"result": text})

    def shutdown(self) -> None:
        if not self._sender:
            return
        # From here the sender keeps what it takes on disk; only a send already on the wire is waited for.
        self._stop.set()
        self._outbox.put(None)
        self._sender.join(timeout=_SHUTDOWN_WAIT)
        unsent: list[Turn] = []
        with self._lock:
            if self._sender.is_alive() and self._inflight:
                unsent.append(self._inflight)  # may still land; KF stores it once (same ids)
        while True:
            try:
                item = self._outbox.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                unsent.append(item)
        self._spool(unsent)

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
        self._guarded(self._flush_spool)
        while True:
            item = self._outbox.get()
            if item is None:
                return
            with self._lock:
                self._inflight = item
            self._guarded(self._deliver, item)
            with self._lock:
                self._inflight = None

    def _guarded(self, step: Callable[..., None], *args: Any) -> None:
        """A step of the sender that cannot end the thread; a turn it was sending is kept."""
        try:
            step(*args)
        except Exception as e:  # noqa: BLE001
            logger.warning("%s: sender error (%s)", NAME, _describe(e))
            self._spool(list(args))

    def _deliver(self, turn: Turn) -> None:
        """Send one turn. It is kept on disk when KF is down or refuses the key, and when Hermes is stopping."""
        if self._stop.is_set() or not self._breaker.allows():
            self._spool([turn])
            return
        try:
            self._client.send_messages(self._cid, *turn)
        except KFError as e:
            self._breaker.failed(e)
            if e.retryable or e.status == 401:
                self._spool([turn])
            else:
                logger.warning("%s: turn not stored (%s)", NAME, _describe(e))
            return
        self._breaker.succeeded()
        self._flush_spool()

    def _spool_path(self) -> Path:
        return Path(self._home) / NAME / "unsent.jsonl"

    def _spool(self, turns: list[Turn]) -> None:
        """Append turns to the profile's file of unsent ones. Never raises: a full disk must not break a turn."""
        if not turns:
            return
        path = self._spool_path()
        text = "".join(json.dumps({"session_id": s, "messages": m}) + "\n" for s, m in turns)
        try:
            with _path_lock(path):
                path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a") as f:
                    f.write(text)
                if path.stat().st_size > _SPOOL_MAX_BYTES:
                    self._rewrite_spool(path, lambda lines: lines)
        except OSError as e:
            logger.warning("%s: could not keep an unsent turn (%s)", NAME, type(e).__name__)

    def _spool_lines(self) -> list[str]:
        try:
            return [line for line in self._spool_path().read_text().splitlines() if line.strip()]
        except OSError:
            return []

    def _rewrite_spool(self, path: Path, keep: Callable[[list[str]], list[str]]) -> None:
        """Replace the file with ``keep(lines)``, trimmed to the newest that fit the caps.
        The caller holds the path's lock."""
        lines = keep(self._spool_lines())
        kept: list[str] = []
        size = 0
        for line in reversed(lines[-_SPOOL_MAX:]):
            size += len(line.encode()) + 1
            if size > _SPOOL_MAX_BYTES // 2:
                break
            kept.append(line)
        if len(kept) < len(lines) and not self._spool_trimmed:
            self._spool_trimmed = True
            logger.warning("%s: too many unsent turns; the oldest were dropped", NAME)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="unsent-", suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            f.write("".join(line + "\n" for line in reversed(kept)))
        os.replace(tmp, path)

    def _flush_spool(self) -> None:
        """Resend kept turns, oldest first; stop at the first one KF cannot take now."""
        path = self._spool_path()
        with _path_lock(path):
            lines = self._spool_lines()
        handled: set[str] = set()
        for line in lines:
            if self._stop.is_set() or not self._breaker.allows():
                break
            try:
                entry = json.loads(line)
                session_id, messages = entry["session_id"], entry["messages"]
            except (ValueError, KeyError, TypeError):
                handled.add(line)
                continue
            try:
                self._client.send_messages(self._cid, session_id, messages)
            except KFError as e:
                self._breaker.failed(e)
                if e.retryable or e.status == 401:
                    break
                logger.warning("%s: dropped a kept turn (%s)", NAME, _describe(e))
            handled.add(line)
        if not handled:
            return
        try:
            with _path_lock(path):
                # By content, not position: another session may have added lines meanwhile.
                self._rewrite_spool(path, lambda current: [line for line in current if line not in handled])
        except OSError as e:
            logger.warning("%s: could not update the unsent file (%s)", NAME, type(e).__name__)

    def _is_owner(self, author_id: Any) -> bool:
        if self._platform in LOCAL_PLATFORMS:
            return True
        if author_id is None:
            return False
        return f"{self._platform}:{author_id}" in self._settings.owner_ids

    def _is_group(self, chat_type: Any, chat_id: Any, user_id: Any) -> bool:
        """Not a direct chat. Without ``chat_type``, a chat id that isn't the person's own is a group."""
        if self._platform in LOCAL_PLATFORMS:
            return False
        if chat_type:
            return str(chat_type) != "dm"
        if chat_id is None or user_id is None:
            return False
        return str(chat_id) != str(user_id)


@functools.cache
def bundled_tools() -> tuple[Tool, ...]:
    """KF's memory tools (``tools.json``, a copy of KF's MCP tools/list)."""
    raw = json.loads((Path(__file__).parent / "tools.json").read_text())
    return tuple(Tool(name=t["name"], description=t["description"], parameters=t["parameters"]) for t in raw)


# Each profile's Hermes services, by its real home: one process can serve several profiles.
_services: dict[str, Any] = {}


def bind_services(services: Any) -> None:
    _services[os.path.realpath(services.profile_home)] = services


def _api_key(hermes_home: str | Path | None = None) -> str:
    """The profile's key from its own Hermes secrets. The environment is read only
    before Hermes has bound any profile: after that it may hold another profile's key."""
    if not _services:
        return (os.environ.get(API_KEY_ENV) or "").strip()
    if hermes_home is None:  # is_available(): the provider does not know its profile yet
        return next((key for key in map(_secret, _services.values()) if key), "")
    services = _services.get(os.path.realpath(hermes_home))
    return _secret(services) if services is not None else ""


def _secret(services: Any) -> str:
    return (services.secrets.get(API_KEY_ENV) or "").strip()


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    """One lock per file for the whole process: sessions of a profile share its files."""
    with _locks_guard:
        return _locks.setdefault(os.path.realpath(path), threading.Lock())


@contextlib.contextmanager
def _file_lock(path: Path):
    """Held by one session at a time, in this process and in any other on the machine."""
    with _path_lock(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # closing releases the lock


def _write_private(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:  # mkstemp makes it 0600
        f.write(text)
    os.replace(tmp, path)


def _describe(error: BaseException | None) -> str:
    """An error for the log: a status and a code, never a response body or user text."""
    if error is None:
        return "timed out"
    if isinstance(error, KFError):
        return f"{error.status} {error.code}".strip()
    return type(error).__name__


def _list(value: Any) -> tuple[str, ...]:
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    return tuple(s for s in (str(x).strip() for x in items) if s)


def _without_collection(schema: dict[str, Any]) -> dict[str, Any]:
    props = {k: v for k, v in (schema.get("properties") or {}).items() if k != "collection_id"}
    out = {**schema, "properties": props}
    if "required" in schema:
        out["required"] = [r for r in schema["required"] if r != "collection_id"]
    return out
