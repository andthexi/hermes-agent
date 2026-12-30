"""Compaction distinguishes unread deliveries from loaded or surface-shaped history."""

from unittest.mock import patch

import pytest

from tests.agent.turn_input_saved_before_compaction_support import (
    _mirror_around_the_save,
    _stands_for_unnamed_rows,
    _turn_with_history,
)
from tests.fixtures.storage_read import transcript_rows

pytest_plugins = ["tests.agent.turn_input_saved_before_compaction_support"]


@pytest.mark.parametrize("shape", ["lost_names", "superseded_drafts"])
def test_rows_the_turn_did_read_are_not_kept_beside_the_unread_delivery(chat, monkeypatch, shape):
    """Counting rows behind a dict took the delivery for a dropped draft, or left summarized rows live."""
    from session_rules.turns import PROVISIONAL_FINISH_REASONS
    from tests.fixtures.storage_seed import seed_messages

    if shape == "superseded_drafts":
        draft = {"role": "assistant", "finish_reason": min(PROVISIONAL_FINISH_REASONS)}
        seed_messages(chat.db, "sid", {"role": "user", "content": "OLD ASK"}, {**draft, "content": "DRAFT 1"},
                      {**draft, "content": "DRAFT 2"}, {"role": "assistant", "content": "FINAL", "finish_reason": "stop"})

    def lose_names(history):
        for m in history[-8:-4] if shape == "lost_names" else ():
            m.pop("message_uid", None)

    loaded = len(transcript_rows(chat.db, "sid"))
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user"])
    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), patch.object(chat.agent, "_compress_context", compress):
        _turn_with_history(chat, "LIVE ASK", lose_names)
    rows = transcript_rows(chat.db, chat.agent.session_id)
    assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
    assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
    assert len(rows) < loaded
    old = [r["content"] for r in rows if str(r["content"]).startswith(("step ", "DRAFT"))]
    assert len(old) == len(set(old))


@pytest.mark.parametrize("too_long", [False, True], ids=["fits", "refused"])
def test_a_turn_that_cannot_tell_unread_rows_apart_never_compacts_them(chat, monkeypatch, too_long):
    """The turn-start check is over when the loop measures the request again: the refusal holds for the turn, and
    only for it. A request the provider refuses ends in a notice instead of dropping the delivery."""
    agent, triggers = chat.agent, []
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user"])
    refusal = RuntimeError("This model's maximum context length is 1000 tokens. However, your messages resulted in 2000 tokens.")
    refusal.status_code = 400

    def one_pass(messages, system, **kw):
        out = compress(messages, system, **kw)
        triggers.append((kw["trigger"], out[0] is messages, chat.db.coordination.get_compression_lock_holder(session_id="sid")))
        return out

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", side_effect=[200_000] + [1_000] * 20):
        result = _turn_with_history(chat, "LIVE ASK", _stands_for_unnamed_rows, 200_000, refusal if too_long else None)

    assert triggers[0][0] == "turn_start_threshold" and len(triggers) > 1
    assert all(same and holder is None for _, same, holder in triggers)
    assert agent.session_id == "sid"
    assert bool(result.get("compression_deferred")) is too_long and not result.get("compression_exhausted")
    assert bool(result["final_response"])

    def compacted_rows():
        rows = transcript_rows(chat.db, agent.session_id)
        assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
        assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
        return len(rows)

    before = compacted_rows()
    _turn_with_history(chat, "NEXT ASK")
    assert compacted_rows() < before
    assert str(agent.client.chat.completions.create.call_args.kwargs["messages"]).count("BRIEF 0") == 1


def test_history_without_row_names_compacts_as_before(chat):
    """A client that sends its own trimmed history: rows it left out are not deliveries, and nothing is put off."""
    def client_copy(history):
        history[:] = [{"role": m["role"], "content": f"{m['content']} (client)"} for m in history[4:]]

    chat.agent.context_compressor.last_prompt_tokens = 200_000
    with patch.object(chat.agent, "_compress_context", wraps=chat.agent._compress_context) as compress, \
            patch("agent.turn_context._preflight_request_tokens", side_effect=[200_000] + [1_000] * 20):
        _turn_with_history(chat, "LIVE ASK", client_copy)
    assert [c.kwargs["trigger"] for c in compress.call_args_list] == ["turn_start_threshold"]
    assert sum("COMPACTION" in str(r["content"]) or "## Goal" in str(r["content"])
               for r in transcript_rows(chat.db, chat.agent.session_id)) == 1


def test_completed_exchange_loaded_before_the_turn_stays_ordered(chat, monkeypatch):
    """An exchange loaded by the turn stays ordered before its new input in the stable session.

    The old rotation/adoption-only test injected this exchange after history was loaded.
    Upstream retired that mode; retain the generic ordering and single-copy assertions here.
    """
    _uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, ["user", "assistant"])
    hook("pre_llm_call")  # mirror before chat.turn reloads the history
    with patch.object(chat.agent, "_compress_context", compress):
        chat.turn("LIVE ASK")
    assert chat.agent.session_id == "sid"
    rows = [str(r["content"]) for r in transcript_rows(chat.db, chat.agent.session_id)]
    order = [next(i for i, c in enumerate(rows) if text in c) for text in ("BRIEF 0", "BRIEF 1", "LIVE ASK")]
    assert order == sorted(order) and sum("LIVE ASK" in c for c in rows) == 1
    sent = str(chat.agent.client.chat.completions.create.call_args.kwargs["messages"])
    assert sent.count("BRIEF 0") == sent.count("BRIEF 1") == 1
