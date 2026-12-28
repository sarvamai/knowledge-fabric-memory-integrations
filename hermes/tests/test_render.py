from __future__ import annotations

import sys

render = sys.modules["hermes_kf.render"]
Recalled = sys.modules["hermes_kf.kf"].Recalled


def test_context_hides_ids_and_cannot_close_its_fence():
    text = render.user_memory(
        "## Asha\n- Likes <b>tea</b>.  [01ABC]\n"
        "- Lives in Pune. (said 2026-12-28; memory_read history=true for earlier values)"
    )
    assert "[01ABC]" not in text
    assert "&lt;b>tea&lt;/b>" in text
    assert "history=true" not in text
    assert text.count("</user-memory>") == 1


def test_empty_context_adds_nothing():
    assert render.user_memory("  \n") == ""


def test_recall_leaves_out_what_the_context_already_says():
    memories = [
        Recalled(id="1", text="The user is vegetarian."),
        Recalled(id="2", type="event", text="Moving to Pune."),
    ]
    block = render.recalled(memories, known="- The user is vegetarian.")
    assert "vegetarian" not in block
    assert "- (event) Moving to Pune." in block


def test_nothing_left_to_recall_is_no_block():
    assert render.recalled([Recalled(id="1", text="The user is vegetarian.")], known="The user is vegetarian.") == ""


def test_strip_recalled_keeps_the_users_words():
    text = "<recalled-memories>\nBackground\n- x\n</recalled-memories>\n\nbook a table"
    assert render.strip_recalled(text) == "book a table"
