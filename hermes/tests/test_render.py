from __future__ import annotations

import sys

render = sys.modules["hermes_kf.plugin.render"]
Recalled = sys.modules["hermes_kf.client"].Recalled


def test_context_hides_ids_and_cannot_close_its_fence():
    text = render.user_memory("## Asha\n- Likes <b>tea</b>.  [01ABC]")
    assert "[01ABC]" not in text
    assert "&lt;b>tea&lt;/b>" in text
    assert text.count("</user-memory>") == 1


def test_recall_leaves_out_what_the_context_already_says():
    memories = [
        Recalled(id="1", text="The user is vegetarian."),
        Recalled(id="2", type="event", text="Moving to Pune."),
    ]
    block = render.recalled(memories, known="- The user is vegetarian.")
    assert "vegetarian" not in block
    assert "- (event) Moving to Pune." in block
    assert render.recalled(memories[:1], known="- The user is vegetarian.") == ""
