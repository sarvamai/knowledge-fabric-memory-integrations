from __future__ import annotations

import json
import stat
import sys
import threading
import time

import pytest

kfp = sys.modules["hermes_kf"]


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


def test_creates_the_collection_once_and_reuses_it(home, kf):
    p = provider(home)
    assert p._cid == "c1"
    assert kf.collections["c1"]["memory_settings"]["user_names"] == ["Asha Rao", "Asha"]
    assert kfp.load_settings(home).collection_id == "c1"
    provider(home)
    assert len(kf.collections) == 1


def test_two_installs_on_one_org_key_never_share_a_collection(tmp_path, kf, monkeypatch):
    # An API key names an org, not a person: same key, same profile name, two people.
    monkeypatch.setenv("KNOWLEDGE_FABRIC_API_KEY", "sk_test_key")
    ids = []
    for person in ("asha", "ravi"):
        person_home = tmp_path / person / ".hermes"
        person_home.mkdir(parents=True)
        kfp.save_settings(person_home, {"base_url": kf.url, "user_names": person})
        ids.append(provider(person_home)._cid)
    assert ids[0] != ids[1]
    assert [c["memory_settings"]["user_names"] for c in kf.collections.values()] == [["asha"], ["ravi"]]


def test_a_configured_collection_is_reused_and_setup_never_blanks_it(home, kf):
    first = provider(home)._cid
    kfp.KnowledgeFabricMemoryProvider().save_config({"collection_id": "", "user_names": "Asha"}, str(home))
    assert provider(home)._cid == first
    assert len(kf.collections) == 1


def test_system_prompt_has_rules_and_context_without_ids(home, kf):
    block = provider(home).system_prompt_block()
    assert block.startswith("## Memory")
    assert "The user is vegetarian." in block
    assert "[01ABC]" not in block
    assert "### Asha" in block  # KF's top heading moved under the section's


@pytest.mark.parametrize(
    "kwargs",
    [
        {"platform": "telegram", "user_id": "99", "chat_id": "99", "chat_type": "dm"},  # not the owner
        {"platform": "telegram", "user_id": "42", "chat_id": "-100777", "chat_type": "group"},  # owner, in a group
        {"platform": "telegram", "user_id": "42", "chat_id": "42", "chat_type": "channel"},
        {"platform": "telegram", "user_id": "42", "chat_id": "-100777"},  # older Hermes: no chat_type
        {"platform": "telegram"},  # no identity
    ],
)
def test_memory_is_off_for_anyone_but_the_owner_in_a_direct_chat(home, kf, kwargs):
    p = provider(home, **kwargs)
    assert p.system_prompt_block() == ""
    assert p.prefetch("where should I eat?") == ""
    assert p.get_tool_schemas() == []
    p.sync_turn("I'm vegan", "noted")
    drain(p)
    assert kf.sent == [] and kf.recalls == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"user_id": "42", "chat_id": "42", "chat_type": "dm"},
        {"user_id": "42", "chat_id": "42"},  # older Hermes: no chat_type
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
    assert block.startswith("<recalled-memories>")
    assert "(preference, 2026-12-28) The user prefers places near Baner." in block
    assert p.prefetch("where should I eat tonight?", session_id="s1") == block
    assert len(kf.recalls) == 1
    assert kf.recalls[0] == {"query": "where should I eat tonight?", "k": 5, "session_id": "s1"}


def test_slow_recall_gives_no_block_instead_of_waiting(home, kf):
    kfp.save_settings(home, {"recall_timeout_seconds": 0.2})
    kf.recall_delay = 1.0
    p = provider(home)
    started = time.time()
    assert p.prefetch("anything") == ""
    assert time.time() - started < 0.9


def test_sync_turn_sends_user_and_agent_without_the_recall_block(home, kf):
    p = provider(home)
    user = "<recalled-memories>\n- old fact\n</recalled-memories>\nI'm moving to Pune"
    p.sync_turn(user, "Congrats!", session_id="s1")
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


def test_turns_kept_while_kf_is_down_are_sent_later_in_order(home, kf):
    kf.fail_messages = [503]
    p = provider(home)
    p.sync_turn("first", "one")
    drain(p)
    assert kf.sent == []
    assert len(p._spool_lines()) == 1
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


def test_a_kept_turn_resent_is_stored_once(home, kf):
    p = provider(home)
    msg = p._message("s1", "user", "hi", 1)
    assert p._message("s1", "user", "hi", 1)["id"] == msg["id"]
    kf.fail_messages = [503]
    assert not p._deliver("s1", [msg])
    assert p._deliver("s1", [msg])  # sent directly
    p._flush_spool()  # and again from the spool
    assert sum(len(b["messages"]) for b in kf.sent) == 2
    assert len(kf.seen_ids) == 1


def test_tools_hide_collection_id_and_always_use_the_profiles(home, kf):
    p = provider(home)
    schemas = {s["name"]: s for s in p.get_tool_schemas()}
    assert set(schemas) == {"memory_find", "memory_read", "memory_write", "memory_modify", "memory_delete"}
    assert "collection_id" not in schemas["memory_find"]["parameters"]["properties"]
    assert schemas["memory_find"]["parameters"]["required"] == ["query"]
    out = p.handle_tool_call("memory_find", {"query": "food", "collection_id": "someone-elses"})
    assert json.loads(out) == {"results": [], "withheld_weak_matches": 0}
    assert kf.tool_calls[0]["arguments"]["collection_id"] == "c1"


def test_subagents_get_read_tools_only(home, kf):
    p = provider(home, agent_context="subagent")
    assert {s["name"] for s in p.get_tool_schemas()} == {"memory_find", "memory_read"}
    assert "error" in json.loads(p.handle_tool_call("memory_write", {"text": "x"}))


def test_rules_name_the_write_tools(home, kf):
    block = provider(home).system_prompt_block()
    assert "use memory_write" in block
    assert "delete it with memory_delete" in block
    assert "you don't save anything yourself" not in block


def test_tool_names_are_known_before_initialize():
    # Hermes builds its tool routing when the provider is registered.
    names = [s["name"] for s in kfp.KnowledgeFabricMemoryProvider().get_tool_schemas()]
    assert sorted(names) == sorted(kfp.TOOLS)


def test_bundled_tools_stand_in_when_kf_cannot_list_them(home, kf):
    kf.fail_tools_list = True
    schemas = {s["name"]: s for s in provider(home).get_tool_schemas()}
    assert set(schemas) == set(kfp.TOOLS)
    assert "collection_id" not in schemas["memory_write"]["parameters"]["properties"]


def test_session_start_does_not_wait_on_kf_twice(home, kf):
    kf.fail_context = True
    p = provider(home)
    assert kf.tools_list_calls == 0
    assert {s["name"] for s in p.get_tool_schemas()} == set(kfp.TOOLS)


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
    good = json.dumps({"session_id": "s1", "messages": [p._message("s1", "user", "kept", 1)]})
    p._write_spool(["{not json", json.dumps({"no": "session"}), good])
    assert stat.S_IMODE(p._spool_path().stat().st_mode) == 0o600
    p._flush_spool()
    assert [b["messages"][0]["text"] for b in kf.sent] == ["kept"]
    assert p._spool_lines() == []
