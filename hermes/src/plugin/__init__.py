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

from ..client import DEFAULT_BASE_URL, KFClient, KFError, Tool, client_for
from . import render

logger = logging.getLogger(__name__)

NAME = "sarvam-knowledge-fabric"
API_KEY_ENV = "SARVAM_KNOWLEDGE_FABRIC_API_KEY"
# Surfaces only the person at the machine can use: no owner check.
LOCAL_PLATFORMS = frozenset({"cli", "gui", "tui", "acp", "desktop"})
TOOLS = ("memory_find", "memory_read", *render.WRITE_TOOLS)
_CONTEXT_TIMEOUT = 3.0
_CONTEXT_WAIT = 1.0  # how long a system prompt waits for the context block
_SHUTDOWN_WAIT = 1.5
_TOOL_WAIT = 10.0
_QUERY_MAX_CHARS = 2000
_QUERY_MIN_CHARS = 3  # Hermes already drops "ok", "thanks" and slash commands
_SPOOL_MAX_BYTES = 8 << 20
_SPOOL_MAX_AGE_MS = 7 * 24 * 3600 * 1000
_BREAKER_FAILURES = 2
_BREAKER_COOLDOWN = 30.0
_RETRY_AFTER_MAX = 300.0
# The person can fix these (the key, the collection id), so turns wait on disk for it.
_FIXABLE = frozenset({401, 403, 404})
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


class SettingsError(Exception):
    """config.json is there but cannot be read. It may hold the collection id, so
    nothing is created and the file is never written over."""


def _read_config(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raise SettingsError(f"{path.name} is not valid JSON; fix or remove it") from None
    if not isinstance(raw, dict):
        raise SettingsError(f"{path.name} is not a JSON object; fix or remove it")
    return raw


def load_settings(hermes_home: str | Path) -> Settings:
    """The profile's settings. A missing file or an out-of-range value takes the
    default; a file that cannot be read raises ``SettingsError``."""
    raw = _read_config(config_path(hermes_home))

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
        current = _read_config(path)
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
        try:
            save_settings(hermes_home, {"collection_id": cid})
        except (OSError, SettingsError):
            # Still used by this session: the next one would otherwise create another.
            logger.warning("%s: could not save collection_id %s to config.json; set it there yourself", NAME, cid)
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
    30 s, then one probe. Reads (recall, context, tools) and sends are counted
    apart, so sends that work do not hide a recall that does not. A refused key or
    a missing collection turns all of memory off for the session."""

    def __init__(self) -> None:
        self._failures = {"read": 0, "send": 0}
        self._open_until = {"read": 0.0, "send": 0.0}
        self._down = {"read": False, "send": False}
        self.latched = False
        self._lock = threading.Lock()

    def allows(self, kind: str) -> bool:
        return not self.latched and _now() >= self._open_until[kind]

    def succeeded(self, kind: str) -> None:
        with self._lock:
            self._failures[kind] = 0
            self._down[kind] = False

    def failed(self, kind: str, error: BaseException | None) -> None:
        """``error`` is None when the call ran out of time."""
        status = error.status if isinstance(error, KFError) else 0
        with self._lock:
            if status in _FIXABLE:
                if not self.latched:
                    logger.warning("%s: KF refused the key or the collection (%s); memory is off", NAME, status)
                self.latched = True
            elif status == 429 and error.retry_after:
                # The limit is the key's: every kind of call waits.
                until = _now() + min(error.retry_after, _RETRY_AFTER_MAX)
                self._open_until = {"read": until, "send": until}
            elif status == 0 or status == 429 or status >= 500:
                self._failures[kind] += 1
                if self._failures[kind] < _BREAKER_FAILURES:
                    return
                self._open_until[kind] = _now() + _BREAKER_COOLDOWN
                if not self._down[kind]:  # once per outage, not once per probe
                    logger.warning(
                        "%s: KF is not answering %s calls (%s); paused, retried every 30 s",
                        NAME,
                        kind,
                        _describe(error),
                    )
                self._down[kind] = True


def _fail_open(default: Callable[[], Any]) -> Callable[..., Any]:
    """A hook that answers ``default()`` when it fails: memory never raises into Hermes."""

    def wrap(hook: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(hook)
        def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return hook(self, *args, **kwargs)
            except Exception as e:  # noqa: BLE001
                logger.warning("%s: %s failed (%s)", NAME, hook.__name__, _describe(e))
                return default()

        return guarded

    return wrap


def _nothing() -> None:
    return None


class KnowledgeFabricMemoryProvider(MemoryProvider):
    def __init__(self) -> None:
        self._initialized = False
        self._sender: threading.Thread | None = None
        self._reset()

    def _reset(self) -> None:
        """One session's state: Hermes may initialize an instance again."""
        self._home: Path | None = None
        self._settings = Settings()
        self._client: KFClient | None = None
        # One slot: on a first run the collection is created off the caller's thread.
        self._collection = [""]
        self._session_id = ""
        self._platform = ""
        self._writes = False
        self._enabled = False
        self._author: Any = None
        self._context = ""
        self._start: _Call | None = None
        self._recall: _Call | None = None
        self._tools: list[Tool] = []
        self._recall_key: tuple[str, str] | None = None
        self._recall_block = ""
        self._breaker = _Breaker()
        self._lock = threading.Lock()
        self._outbox: queue.Queue[Turn | None] = queue.Queue()
        self._sender = None
        self._inflight: Turn | None = None
        self._stop = threading.Event()
        self._spool_trimmed = False

    @property
    def name(self) -> str:
        return NAME

    @property
    def _cid(self) -> str:
        return self._collection[0]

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
        try:
            # A blank collection id means "keep mine", never "forget it".
            save_settings(
                hermes_home, {k: v for k, v in values.items() if k != "collection_id" or str(v or "").strip()}
            )
        except SettingsError as e:
            print(f"Knowledge Fabric settings were not saved: {e}")

    def post_setup(self, hermes_home: str, config: dict[str, Any]) -> None:
        try:
            client = client_for(load_settings(hermes_home).base_url, _api_key(hermes_home))
            cid = ensure_collection(client, hermes_home)
            client.context(cid)  # a mistyped id fails here, not in the first chat
            print(f"Knowledge Fabric memory collection: {cid}")
        except (KFError, SettingsError) as e:
            print(f"Could not set up the Knowledge Fabric memory collection: {e}")
        except Exception as e:  # noqa: BLE001 - setup must end with a message, not a traceback
            print(f"Could not set up the Knowledge Fabric memory collection ({type(e).__name__})")

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        try:
            self._initialize(session_id, **kwargs)
        except Exception as e:  # noqa: BLE001 - a broken memory must not stop the agent
            self._enabled = False
            logger.warning("%s: memory is off (%s)", NAME, _describe(e))

    def _initialize(self, session_id: str, **kwargs: Any) -> None:
        self.shutdown()  # a second initialize: one sender, and nothing left from the last session
        self._reset()
        self._initialized = True
        self._home = Path(kwargs["hermes_home"])
        self._settings = load_settings(self._home)
        self._session_id = session_id
        self._platform = str(kwargs.get("platform") or "")
        self._writes = (kwargs.get("agent_context") or "primary") == "primary"
        self._author = kwargs.get("user_id")
        # Who may use memory is settled before anything is created or fetched for them.
        if self._is_group(kwargs.get("chat_type"), kwargs.get("chat_id"), kwargs.get("user_id")):
            return
        if not self._is_owner(self._author):
            return
        key = _api_key(self._home)
        if not key:
            return  # nothing could be sent, so nothing is kept on disk either
        self._client = client_for(self._settings.base_url, key)
        self._collection[0] = self._settings.collection_id
        if not (self._cid or self._writes):
            return  # no memory yet, and only the person's own session creates it
        self._enabled = True
        if self._settings.memory_tools:
            allowed = TOOLS if self._writes else TOOLS[:2]
            self._tools = [t for t in bundled_tools() if t.name in allowed]
        if not self._writes:
            return  # subagents and cron runs recall, but need neither the block nor a sender
        # Nothing here waits for the network: the collection (on a first run) and the
        # context block are fetched while Hermes finishes starting.
        self._start = _Call(functools.partial(_begin, self._client, self._home, self._collection), f"{NAME}-start")
        self._sender = spawn_context_thread(functools.partial(self._send_loop, self._outbox), name=f"{NAME}-sync")
        self._sender.start()

    def _settle(self, wait: float) -> None:
        """Take the session's start if it ends within ``wait``. A slow one is not
        a failure of KF's, and is taken on a later call."""
        call = self._start
        if call is None or not call.done(wait):
            return
        self._start = None
        if call.error is None:
            self._context = str(call.result or "")
            self._breaker.succeeded("read")
        else:
            self._breaker.failed("read", call.error)
            logger.info("%s: no context block (%s)", NAME, _describe(call.error))

    @_fail_open(str)
    def system_prompt_block(self) -> str:
        if not self._enabled:
            return ""
        self._settle(_CONTEXT_WAIT)
        parts = [render.rules([t.name for t in self._tools]), render.user_memory(self._context)]
        return "\n\n".join(p for p in parts if p)

    @_fail_open(_nothing)
    def on_turn_start(self, turn_number: int, message: str, author_id: Any = None, **kwargs: Any) -> None:
        if author_id is not None:
            self._author = author_id

    @_fail_open(str)
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        session_id = session_id or self._session_id
        if not self._enabled or not self._is_owner(self._author):
            return ""
        if len("".join(query.split())) < _QUERY_MIN_CHARS:
            return ""
        key = (session_id, query)
        with self._lock:
            if key == self._recall_key:
                return self._recall_block
        self._settle(0.0)
        client, cid, settings = self._client, self._cid, self._settings
        if not cid or not self._breaker.allows("read"):
            return ""
        if self._recall is not None and not self._recall.done(0.0):
            return ""  # the last recall has not come back: no second thread behind it
        budget = settings.recall_timeout_seconds
        call = self._recall = _Call(
            lambda: client.recall(
                cid, query[:_QUERY_MAX_CHARS], k=settings.recall_limit, session_id=session_id, timeout=budget
            ),
            f"{NAME}-recall",
        )
        if not call.done(budget) or call.error is not None:
            self._breaker.failed("read", call.error)
            logger.info("%s: recall skipped (%s)", NAME, _describe(call.error))
            return ""
        self._breaker.succeeded("read")
        block = render.recalled(call.result, known=self._context)
        with self._lock:
            self._recall_key, self._recall_block = key, block
        return block

    @_fail_open(_nothing)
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
            for i, (role, text) in enumerate((("user", _clean(user_content)), ("agent", _clean(assistant_content))))
            if text
        ]
        if batch:
            self._outbox.put((sid, batch))

    @_fail_open(list)
    def get_tool_schemas(self) -> list[dict[str, Any]]:
        # Hermes reads tool names at registration, before initialize().
        tools = self._tools if self._initialized else bundled_tools()
        return [
            {"name": t.name, "description": t.description, "parameters": _without_collection(t.parameters)}
            for t in tools
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        try:
            text = self._call_tool(tool_name, args)
        except KFError as e:
            if e.retryable or e.status == 401:
                self._breaker.failed("read", e)
            return json.dumps({"error": e.message or f"memory failed ({e.status})"})
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": f"memory failed ({type(e).__name__})"})
        try:
            json.loads(text)
            return text
        except ValueError:
            return json.dumps({"result": text})

    def _call_tool(self, tool_name: str, args: dict[str, Any]) -> str:
        if not self._enabled or tool_name not in {t.name for t in self._tools}:
            raise KFError(400, "no_tool", f"{tool_name} is not available")
        self._settle(0.0)
        client, cid = self._client, self._cid
        # A KF known to be down is not waited for inside the model's loop.
        if not cid or not self._breaker.allows("read"):
            raise KFError(400, "memory_off", "memory is not reachable right now")
        # The model never picks the collection: it is always this profile's.
        arguments = {**(args if isinstance(args, dict) else {}), "collection_id": cid}
        reads = tool_name in TOOLS[:2]
        call = _Call(
            lambda: client.call_tool(tool_name, arguments, timeout=_TOOL_WAIT, repeatable=reads), f"{NAME}-tool"
        )
        if not call.done(_TOOL_WAIT):
            late = "" if reads else "; the change may still have been saved"
            raise KFError(0, "timeout", f"memory did not answer in time{late}")
        if call.error is not None:
            raise call.error
        self._breaker.succeeded("read")
        return call.result

    @_fail_open(_nothing)
    def shutdown(self) -> None:
        sender, outbox = self._sender, self._outbox
        if sender is None:
            return
        self._sender = None
        # From here the sender keeps what it takes on disk; only a send already on the wire is waited for.
        self._stop.set()
        outbox.put(None)
        sender.join(timeout=_SHUTDOWN_WAIT)
        unsent: list[Turn] = []
        with self._lock:
            if sender.is_alive() and self._inflight:
                unsent.append(self._inflight)  # may still land; KF stores it once (same ids)
        while True:
            try:
                item = outbox.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                unsent.append(item)
        outbox.put(None)  # the drain took the first: a sender still in a send must find one and end
        self._spool(unsent)

    def _message(self, session_id: str, role: str, text: str, at: int) -> dict[str, Any]:
        # The same id on a resend, so KF stores the message once.
        digest = hashlib.sha256(f"{session_id}\0{role}\0{at}\0{text}".encode(errors="replace")).hexdigest()[:32]
        return {
            "id": digest,
            "role": role,
            "text": text,
            "occurred_at": at,
            "metadata": {"source": "hermes", "platform": self._platform},
        }

    def _send_loop(self, outbox: queue.Queue[Turn | None]) -> None:
        self._guarded(self._flush_spool)
        while (item := outbox.get()) is not None:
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
        """Send one turn. It is kept on disk when KF is down, refuses the key or
        the collection, or has no collection yet, and when Hermes is stopping."""
        if self._stop.is_set() or not self._cid or not self._breaker.allows("send"):
            self._spool([turn])
            return
        try:
            self._client.send_messages(self._cid, *turn)
        except KFError as e:
            self._breaker.failed("send", e)
            if _keeps(e):
                self._spool([turn])
            else:
                logger.warning("%s: turn not stored (%s)", NAME, _describe(e))
            return
        self._breaker.succeeded("send")
        self._flush_spool()

    def _spool_path(self) -> Path:
        return Path(self._home) / NAME / "unsent.jsonl"

    def _spool_lock(self) -> contextlib.AbstractContextManager[None]:
        """Sessions of the profile share the file, in this process and in others."""
        return _file_lock(self._spool_path().with_suffix(".lock"))

    def _spool(self, turns: list[Turn]) -> None:
        """Append turns to the profile's file of unsent ones. Never raises: a full disk must not break a turn."""
        if not turns or self._home is None:
            return
        path = self._spool_path()
        text = "".join(json.dumps({"session_id": s, "messages": m}) + "\n" for s, m in turns)
        try:
            with self._spool_lock():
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
        """Replace the file with ``keep(lines)``, trimmed to the newest that fit in
        half the size cap. The caller holds the file's lock."""
        lines = keep(self._spool_lines())
        kept: list[str] = []
        size = 0
        for line in reversed(lines):
            n = len(line.encode(errors="replace")) + 1
            if n > _SPOOL_MAX_BYTES // 2:
                continue  # one turn too large to keep; the others still are
            if size + n > _SPOOL_MAX_BYTES // 2:
                break
            size += n
            kept.append(line)
        if len(kept) < len(lines) and not self._spool_trimmed:
            self._spool_trimmed = True
            logger.warning("%s: too many unsent turns; the oldest were dropped", NAME)
        _write_private(path, "".join(line + "\n" for line in reversed(kept)))

    def _flush_spool(self) -> None:
        """Resend kept turns, oldest first, until KF cannot take one now. Turns
        older than a week are dropped, sent or not."""
        path = self._spool_path()
        if not path.exists():
            return
        with self._spool_lock():
            lines = self._spool_lines()
        cutoff = int(time.time() * 1000) - _SPOOL_MAX_AGE_MS
        handled: set[str] = set()
        blocked = False
        for line in lines:
            try:
                entry = json.loads(line)
                session_id, messages = entry["session_id"], entry["messages"]
                expired = messages[0]["occurred_at"] < cutoff
            except (ValueError, LookupError, TypeError):
                handled.add(line)
                continue
            if expired:
                handled.add(line)
                continue
            if blocked or self._stop.is_set() or not self._cid or not self._breaker.allows("send"):
                blocked = True
                continue
            try:
                self._client.send_messages(self._cid, session_id, messages)
            except KFError as e:
                self._breaker.failed("send", e)
                if _keeps(e):
                    blocked = True
                    continue
                logger.warning("%s: dropped a kept turn (%s)", NAME, _describe(e))
            handled.add(line)
        if not handled:
            return
        try:
            with self._spool_lock():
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


def _begin(client: KFClient, home: Path, collection: list[str]) -> str:
    """A session's start, off the caller's thread: the collection on a first run, then the context block."""
    if not collection[0]:
        collection[0] = ensure_collection(client, home, timeout=_CONTEXT_TIMEOUT)
    return client.context(collection[0], timeout=_CONTEXT_TIMEOUT)


def _keeps(error: KFError) -> bool:
    """Whether a turn KF did not take is kept for later."""
    return error.retryable or error.status in _FIXABLE


def _clean(text: Any) -> str:
    """Text that can be sent: half of a cut-off emoji cannot be encoded."""
    return str(text or "").encode("utf-8", "replace").decode("utf-8").strip()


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
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # closing releases the lock


def _write_private(path: Path, text: str) -> None:
    """Write a file only its owner can read, whole or not at all."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")  # 0600
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _describe(error: BaseException | None) -> str:
    """An error for the log: a status and a code, never a response body or user text."""
    if error is None:
        return "timed out"
    if isinstance(error, SettingsError):
        return str(error)
    if isinstance(error, KFError):
        # Without a status the words are this plugin's own (which network error), not KF's.
        return f"{error.status} {error.code}".strip() if error.status else f"{error.code}: {error.message}"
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
