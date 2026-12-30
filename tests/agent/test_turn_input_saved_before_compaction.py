"""Turn-start compaction must not hold the only copy of the input it was started by.

The summary request can take minutes. The input's row used to be written after it, so a process that died
during the call lost what the user typed: neither the transcript nor the next turn's request had it.

Everything else this file used to pin is covered by the zero-mock properties in
``tests/agent/compaction/test_compaction_d6c_properties.py`` (group F). These two cases stay because a real
SQLite store cannot commit a write and then raise from it (every trigger aborts inside the same transaction),
so "the save committed but its acknowledgement was lost" needs a fault injected at the storage driver: making
``session_persistence`` ignore an unacknowledged row id is caught here and nowhere else.
"""

import sqlite3
from unittest.mock import patch

import pytest

from agent.turn_context import PreflightCompressionTimedOut
from tests.agent.turn_input_saved_before_compaction_support import _reply, _saved
from tests.fixtures.storage_read import transcript_rows

pytest_plugins = ["tests.agent.turn_input_saved_before_compaction_support"]


@pytest.mark.parametrize("fault", ["ack_lost", "ack_lost_unreadable"])
def test_failed_first_save_is_never_summarized_unsaved_nor_written_twice(chat, fault):
    """A save that raised may have committed. The turn's context is injected afterwards, so a blind retry no
    longer matches the stored row: the outcome is read back first, and nothing is summarized until it is known."""
    messages = type(chat.db.messages)
    real_append, real_read = messages.append_batch, messages.read_transcript
    faults, unreadable, at_summary = [fault], [fault == "ack_lost_unreadable"], []

    def append(self, session_id, rows, **kw):
        if faults and any("LIVE ASK" in str(r.content) for r in rows):
            if faults.pop() != "rejected":
                real_append(self, session_id, rows, **kw)
            raise sqlite3.OperationalError("disk I/O error")
        return real_append(self, session_id, rows, **kw)

    def read(self, *a, **kw):
        if not faults and unreadable and unreadable.pop():
            raise sqlite3.OperationalError("disk I/O error")
        return real_read(self, *a, **kw)

    def summary(**_kw):
        at_summary.append(len(_saved(chat, "LIVE ASK")))
        return _reply("## Goal\nSteps.")

    with patch.object(messages, "append_batch", append), patch.object(messages, "read_transcript", read), \
            patch("hermes_cli.lifecycle.invoke_hook",
                  side_effect=lambda name, **_kw: [{"context": "PLUGIN"}] if name == "pre_llm_call" else []):
        chat.turn("LIVE ASK", summary)

    assert not faults
    assert at_summary == [1]  # unreadable: turn start skips, and the loop compacts once the row is known
    rows = [r for r in transcript_rows(chat.db, chat.agent.session_id) if r["content"] == "LIVE ASK"]
    assert len(rows) == 1 and "PLUGIN" in rows[0]["api_content"]


def test_turn_start_does_not_compact_an_input_that_stays_unsaved(chat):
    messages, real = type(chat.db.messages), type(chat.db.messages).append_batch

    def refuse(self, session_id, rows, **kw):
        if any("LIVE ASK" in str(r.content) for r in rows):
            raise sqlite3.OperationalError("disk I/O error")
        return real(self, session_id, rows, **kw)

    with patch.object(messages, "append_batch", refuse), \
            patch.object(chat.agent, "_compress_context", wraps=chat.agent._compress_context) as compress:
        chat.turn("LIVE ASK")
    assert "turn_start_threshold" not in [c.kwargs["trigger"] for c in compress.call_args_list]


def test_refusal_after_a_committed_pass_keeps_the_input_marked_saved(chat):
    """The pass replaced the row, so nothing is withdrawn; unmarking the staged input would let the CLI's
    close-time flush write a second copy."""
    compress = chat.agent._compress_context

    def commit_then_refuse(messages, system, **kw):
        assert compress(messages, system, **kw)[0] is not messages
        raise PreflightCompressionTimedOut("too large; the provider call was not sent")

    staged = {"role": "user", "content": "LIVE ASK"}
    chat.agent._pending_cli_user_message = staged
    with patch.object(chat.agent, "_compress_context", commit_then_refuse):
        chat.turn("LIVE ASK")
    assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]
    chat.agent._flush_messages_to_session_db([staged])
    assert _saved(chat, "LIVE ASK") == ["LIVE ASK"]
