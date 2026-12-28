from __future__ import annotations

import json
import sys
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


def test_reinstall_adopts_the_collection_of_the_same_name(home, kf):
    provider(home)
    kfp.save_settings(home, {"collection_id": ""})  # config lost, collection kept in KF
    assert provider(home)._cid == "c1"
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
        {"platform": "telegram", "user_id": "99", "chat_id": "99"},  # not the owner
        {"platform": "telegram", "user_id": "42", "chat_id": "-100777"},  # owner, in a group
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


def test_owner_direct_chat_gets_memory(home, kf):
    p = provider(home, platform="telegram", user_id="42", chat_id="42")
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
