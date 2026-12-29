from __future__ import annotations

import json
import os
import socketserver
import stat
import sys
import threading
import time
import types

import pytest

kfp = sys.modules["hermes_kf.plugin"]
serve = sys.modules["conftest"].serve


def provider(home, **kwargs):
    p = kfp.KnowledgeFabricMemoryProvider()
    p.initialize("s1", hermes_home=str(home), **({"platform": "cli"} | kwargs))
    return p


def drain(p):
    """Wait until the sender has sent everything queued."""
    deadline = time.time() + 5
    while not p._outbox.empty() and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.1)


def test_collection_is_created_once_and_setup_never_blanks_it(home, kf):
    first = provider(home)._cid
    assert kf.collections[first]["memory_settings"]["user_names"] == ["Asha Rao", "Asha"]
    kfp.KnowledgeFabricMemoryProvider().save_config({"collection_id": ""}, str(home))
    assert provider(home)._cid == first
    assert len(kf.collections) == 1


def test_two_installs_on_one_org_key_never_share_a_collection(tmp_path, kf, monkeypatch):
    # An API key names an org, not a person: same key, same profile name, two people.
    monkeypatch.setenv("SARVAM_KNOWLEDGE_FABRIC_API_KEY", "sk_test_key")
    ids = []
    for person in ("asha", "ravi"):
        person_home = tmp_path / person / ".hermes"
        person_home.mkdir(parents=True)
        kfp.save_settings(person_home, {"base_url": kf.url})
        ids.append(provider(person_home)._cid)
    assert ids[0] and ids[0] != ids[1]


def test_system_prompt_has_rules_and_context_without_ids(home, kf):
    block = provider(home).system_prompt_block()
    assert block.startswith("## Memory")
    assert "use memory_write" in block  # the rules name the tools the session has
    assert "The user is vegetarian." in block
    assert "[01ABC]" not in block


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user_id": "99", "chat_id": "99", "chat_type": "dm"},  # not the owner
        {"user_id": "42", "chat_id": "-100777", "chat_type": "group"},  # owner, in a group
        {"user_id": "42", "chat_id": "-100777"},  # older Hermes: no chat_type
        {},  # no identity
    ],
)
def test_memory_is_off_for_anyone_but_the_owner_in_a_direct_chat(home, kf, kwargs):
    p = provider(home, platform="telegram", **kwargs)
    assert p.system_prompt_block() == ""
    assert p.prefetch("where should I eat?") == ""
    assert p.get_tool_schemas() == []
    p.sync_turn("I'm vegan", "noted")
    drain(p)
    assert kf.requests == []  # nothing is created or fetched for them either


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user_id": "42", "chat_id": "42"},
        {"user_id": "42", "chat_id": "9876543", "chat_type": "dm"},  # a direct chat with its own id, as on Discord
    ],
)
def test_owner_direct_chat_gets_memory(home, kf, kwargs):
    p = provider(home, platform="telegram", **kwargs)
    assert p.system_prompt_block()
    p.sync_turn("hi", "hello", turn_author={"id": "42", "name": "Asha", "is_bot": False})
    drain(p)
    assert len(kf.sent) == 1


def test_prefetch_recalls_once_per_query(home, kf):
    p = provider(home)
    block = p.prefetch("where should I eat tonight?", session_id="s1")
    assert "(preference, 2026-12-28) The user prefers places near Baner." in block
    assert p.prefetch("where should I eat tonight?", session_id="s1") == block
    assert kf.recalls == [{"query": "where should I eat tonight?", "k": 5, "session_id": "s1"}]


def test_slow_recall_gives_no_block_instead_of_waiting(home, kf):
    kfp.save_settings(home, {"recall_timeout_seconds": 0.2})
    kf.recall_delay = 1.0
    started = time.time()
    assert provider(home).prefetch("anything") == ""
    assert time.time() - started < 0.9


def test_sync_turn_sends_the_user_then_the_agent(home, kf):
    p = provider(home)
    p.sync_turn("I'm moving to Pune", "Congrats!", session_id="s1")
    drain(p)
    (sent,) = kf.sent
    assert sent["session_id"] == "s1"
    assert [(m["role"], m["text"]) for m in sent["messages"]] == [
        ("user", "I'm moving to Pune"),
        ("agent", "Congrats!"),
    ]
    assert sent["messages"][0]["occurred_at"] < sent["messages"][1]["occurred_at"]


@pytest.mark.parametrize(
    "init, author",
    [({"agent_context": "subagent"}, None), ({"agent_context": "cron"}, None), ({}, {"id": "x", "is_bot": True})],
)
def test_subagents_cron_and_bots_are_not_stored(home, kf, init, author):
    p = provider(home, **init)
    p.sync_turn("hello", "hi", turn_author=author)
    drain(p)
    assert kf.sent == []


def test_turns_kept_while_kf_is_down_are_sent_later(home, kf):
    kf.fail_messages = [503]
    p = provider(home)
    p.sync_turn("first", "one")
    drain(p)
    assert kf.sent == [] and len(p._spool_lines()) == 1
    p.sync_turn("second", "two")
    drain(p)
    assert [b["messages"][0]["text"] for b in kf.sent] == ["second", "first"]
    assert p._spool_lines() == []


def test_a_refused_turn_is_not_kept(home, kf):
    kf.fail_messages = [402]  # no balance: a retry won't fix it
    p = provider(home)
    p.sync_turn("hello", "hi")
    drain(p)
    assert kf.sent == [] and p._spool_lines() == []


def test_shutdown_keeps_turns_that_were_not_sent(home, kf, monkeypatch):
    monkeypatch.setattr(kfp, "_SHUTDOWN_WAIT", 0.2)
    p = provider(home)
    release = threading.Event()
    real_send = p._client.send_messages
    p._client.send_messages = lambda *a, **k: (release.wait(5), real_send(*a, **k))[1]  # KF hangs
    p.sync_turn("first", "one")
    p.sync_turn("second", "two")
    time.sleep(0.1)
    p.shutdown()
    kept = [json.loads(line)["messages"][0]["text"] for line in p._spool_lines()]
    release.set()
    assert kept == ["first", "second"]


def test_unsent_file_is_private_and_a_bad_line_does_not_stop_sending(home, kf):
    p = provider(home)
    p._spool([("s1", [p._message("s1", "user", "kept", 1)])])
    path = p._spool_path()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.write_text("{not json\n" + path.read_text())
    p._flush_spool()
    assert [b["messages"][0]["text"] for b in kf.sent] == ["kept"]
    assert p._spool_lines() == []


def test_two_sessions_of_a_profile_share_the_unsent_file_without_losing_turns(home, kf):
    a, b = provider(home), provider(home)
    kf.fail_messages = [503] * 4

    def spool(p, name):
        for i in range(20):
            p._spool([("s", [p._message("s", "user", f"{name}{i}", i)])])

    threads = [threading.Thread(target=spool, args=(p, n)) for p, n in ((a, "a"), (b, "b"))]
    flusher = threading.Thread(target=a._flush_spool)
    for th in [*threads, flusher]:
        th.start()
    for th in [*threads, flusher]:
        th.join()
    kf.fail_messages = []
    a._breaker = kfp._Breaker()
    a._flush_spool()
    texts = {m["text"] for batch in kf.sent for m in batch["messages"]}
    assert texts == {f"{n}{i}" for n in "ab" for i in range(20)}
    assert a._spool_lines() == []


def test_a_page_answered_with_200_does_not_stop_the_sender(home, kf):
    p = provider(home)
    kf.html = True
    p.sync_turn("first", "one")
    drain(p)
    kf.html = False
    time.sleep(0.1)
    p._breaker = kfp._Breaker()
    p.sync_turn("second", "two")
    drain(p)
    assert p._sender.is_alive()
    assert [b["messages"][0]["text"] for b in kf.sent] == ["second", "first"]


def test_tool_names_are_known_before_initialize():
    # Hermes builds its tool routing when the provider is registered.
    names = [s["name"] for s in kfp.KnowledgeFabricMemoryProvider().get_tool_schemas()]
    assert sorted(names) == sorted(kfp.TOOLS)


def test_tools_hide_collection_id_and_always_use_the_profiles(home, kf):
    p = provider(home)
    find = {s["name"]: s for s in p.get_tool_schemas()}["memory_find"]["parameters"]
    assert "collection_id" not in find["properties"] and find["required"] == ["query"]
    out = p.handle_tool_call("memory_find", {"query": "food", "collection_id": "someone-elses"})
    assert json.loads(out) == {"results": [], "withheld_weak_matches": 0}
    assert kf.tool_calls[0]["arguments"]["collection_id"] == p._cid


def test_subagents_get_read_tools_only(home, kf):
    p = provider(home, agent_context="subagent")
    assert {s["name"] for s in p.get_tool_schemas()} == {"memory_find", "memory_read"}
    assert "error" in json.loads(p.handle_tool_call("memory_write", {"text": "x"}))


def bind(home, key):
    secrets = types.SimpleNamespace(get=lambda _name: key)
    kfp.bind_services(types.SimpleNamespace(profile_home=home, secrets=secrets))


def test_each_profile_reads_its_own_key_and_never_the_environments(tmp_path, kf, monkeypatch):
    # One process can serve several profiles; the environment may hold another profile's key.
    monkeypatch.setenv("SARVAM_KNOWLEDGE_FABRIC_API_KEY", "sk_test_key")
    for name, key in (("a", "sk_test_key"), ("b", "sk_wrong")):
        (tmp_path / name).mkdir()
        bind(tmp_path / name, key)
        kfp.save_settings(tmp_path / name, {"base_url": kf.url})
    (tmp_path / "link-to-b").symlink_to(tmp_path / "b")
    assert provider(tmp_path / "a")._cid
    assert provider(tmp_path / "link-to-b")._cid == ""  # b's own (wrong) key, through a symlinked home
    unbound = tmp_path / "c"
    kfp.save_settings(unbound, {"base_url": kf.url})
    assert provider(unbound)._cid == ""  # no key of its own: the environment's is not borrowed


def test_a_redirect_is_refused_and_the_key_goes_nowhere_else(home, kf):
    other = type(kf)()
    server = serve(other)
    try:
        kf.redirect_to = other.url + "/api/v1/collections"
        assert provider(home)._cid == ""
        assert other.requests == []
    finally:
        server.shutdown()


@pytest.mark.parametrize("url", ["http://example.com/kf", "file:///etc/passwd", "ftp://127.0.0.1/kf", "not a url"])
def test_only_https_or_a_local_kf_is_called(home, kf, url):
    kfp.save_settings(home, {"base_url": url})
    p = provider(home)
    assert p.system_prompt_block() == "" and kf.requests == []


def test_garbage_settings_fall_back_to_defaults(home, kf):
    kfp.save_settings(home, {"recall_limit": "many", "recall_timeout_seconds": 150, "owner_ids": 7, "user_names": None})
    assert stat.S_IMODE(kfp.config_path(home).stat().st_mode) == 0o600
    settings = kfp.load_settings(home)
    assert (settings.recall_limit, settings.recall_timeout_seconds, settings.owner_ids) == (5, 5.0, ())
    kfp.config_path(home).write_text("[1, 2")
    assert kfp.load_settings(home) == kfp.Settings()


def test_a_bare_owner_id_does_not_match_on_any_platform(home, kf):
    kfp.save_settings(home, {"owner_ids": "42"})
    assert provider(home, platform="telegram", user_id="42", chat_id="42").system_prompt_block() == ""


def test_recall_keeps_to_its_time_budget_when_kf_answers_a_byte_at_a_time(home, kf):
    kfp.save_settings(home, {"recall_timeout_seconds": 0.5})
    p = provider(home)
    p.system_prompt_block()
    kf.recall_drip = True  # every byte arrives inside the socket timeout
    started = time.time()
    assert p.prefetch("where should I eat tonight?") == ""
    assert time.time() - started < 0.7


def test_a_down_kf_is_not_called_again_until_the_cooldown_passes(home, kf, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(kfp, "_now", lambda: clock[0])
    p = provider(home)
    p.system_prompt_block()
    kf.fail_recalls = [503, 503]
    assert p.prefetch("first question") == "" and p.prefetch("second question") == ""
    started = time.time()
    assert p.prefetch("third question") == ""
    assert time.time() - started < 0.05 and len(kf.recalls) == 2
    clock[0] += 31
    assert "Baner" in p.prefetch("fourth question")
    assert "Baner" in p.prefetch("fifth question")


def test_a_refused_key_turns_recall_off_for_the_session_and_keeps_turns(home, kf):
    p = provider(home)
    p.system_prompt_block()
    kf.fail_recalls = [401]
    assert p.prefetch("first question") == ""
    assert p.prefetch("second question") == "" and len(kf.recalls) == 1
    p.sync_turn("remember this", "ok")
    drain(p)
    assert kf.sent == [] and len(p._spool_lines()) == 1


def test_connections_are_reused_and_a_dropped_one_is_retried_once(home, kf):
    p = provider(home)
    p.system_prompt_block()
    for q in ("question one", "question two", "question three"):
        assert p.prefetch(q)
    assert kf.connections <= 2  # the collection and context calls, then recall on the same connection
    kf.close_after_reply = True
    p.prefetch("question four")  # answered, then the server drops the idle connection
    kf.close_after_reply = False
    p._deliver(("s1", [p._message("s1", "user", "after a dropped connection", 1)]))
    assert [m["text"] for b in kf.sent for m in b["messages"]] == ["after a dropped connection"]


def test_a_short_query_is_not_recalled(home, kf):
    p = provider(home)
    assert p.prefetch("k ") == "" and all(r["query"] != "k " for r in kf.recalls)


def test_an_https_proxy_in_the_environment_is_used(monkeypatch):
    # The first client (urllib) honoured HTTPS_PROXY; a KF behind a corporate proxy must stay reachable.
    seen = []

    class Proxy(socketserver.StreamRequestHandler):
        def handle(self):
            seen.append(self.rfile.readline().decode().strip())
            while (line := self.rfile.readline().decode().strip()) != "":
                seen.append(line)
            self.wfile.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Proxy) as proxy:
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        monkeypatch.setenv("HTTPS_PROXY", f"http://asha:s3cret@127.0.0.1:{proxy.server_address[1]}")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        client = sys.modules["hermes_kf.client"].KFClient("https://kf.example/knowledge-fabric", "sk_test_key")
        with pytest.raises(sys.modules["hermes_kf.client"].KFError):
            client.context("c1", timeout=2)
        proxy.shutdown()
    assert seen[0] == "CONNECT kf.example:443 HTTP/1.1"
    assert "Proxy-Authorization: Basic YXNoYTpzM2NyZXQ=" in seen
    assert not any("sk_test_key" in line for line in seen)  # the KF key stays inside the tunnel


@pytest.mark.skipif(kfp.fcntl is None, reason="no file locks on this platform")
def test_another_process_creating_the_collection_is_waited_for(home, kf):
    lock = home / "sarvam-knowledge-fabric" / "collection.lock"
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)  # stands in for a second Hermes process
    kfp.fcntl.flock(fd, kfp.fcntl.LOCK_EX)
    started = threading.Thread(target=provider, args=(home,))
    started.start()
    time.sleep(0.3)
    assert kf.collections == {}  # waiting, not creating a second one
    kfp.save_settings(home, {"collection_id": "theirs"})  # the other process finishes first
    os.close(fd)
    started.join(5)
    assert kf.collections == {} and kfp.load_settings(home).collection_id == "theirs"
