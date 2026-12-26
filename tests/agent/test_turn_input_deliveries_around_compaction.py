"""Turn-start compaction keeps unread deliveries once, without sending them early."""

from unittest.mock import patch

import pytest

from persistence.conversation.messages import ConversationRequest
from tests.agent.turn_input_saved_before_compaction_support import (
    IMAGE,
    _mirror_around_the_save,
    _reply,
)
from tests.fixtures.storage_read import conversation, transcript_rows

pytest_plugins = ["tests.agent.turn_input_saved_before_compaction_support"]


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize("arrives", ["during_summary", "before_lease"])
@pytest.mark.parametrize("chat", [False], indirect=True, ids=["rotate"])
def test_delivery_mirrored_during_compaction_reaches_the_live_chat_unsent(chat, monkeypatch, arrives, passes):
    """The early-save mark names a row of the session it was written in. Counted against a later pass's child it
    hid a cron delivery mirrored into the chat meanwhile: neither summarized nor carried, it stayed behind in a
    closed session."""
    from gateway.mirror import mirror_to_session
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(chat.path.parent))

    agent, compress, summaries, sessions, mirrored = chat.agent, chat.agent._compress_context, [], [], []

    def mirror():
        if not mirrored:
            assert mirror_to_session("telegram", "1", "CRON BRIEF", role="user", session_id=agent.session_id)
            mirrored.append(transcript_rows(chat.db, agent.session_id)[-1]["message_uid"])

    def summary(**kw):
        summaries.append(str(kw["messages"]))
        mirror()
        return _reply("## Goal\nSteps.")

    def one_pass(messages, system, **kw):
        if arrives == "before_lease":
            mirror()
        agent.context_compressor.tail_token_budget = 7_000 - 3_000 * len(sessions)  # each pass has rows left to fold
        out = compress(messages, system, **kw)
        sessions.append(agent.session_id)
        return out

    def tokens(*_a, **_kw):
        return 1_000 if len(sessions) >= passes else 200_000 - 15_000 * len(sessions)

    with patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", tokens):
        chat.turn("LIVE ASK", summary)

    assert len(summaries) == passes
    assert len({"sid", *sessions}) == passes + 1
    fresh = open_persistence(profile_scope(home=chat.path.parent))
    try:
        rows = [r for r in transcript_rows(fresh, agent.session_id) if r["role"] == "user"]
        live = [m["content"] for m in conversation(fresh, agent.session_id, ConversationRequest())]
    finally:
        fresh.close()
    assert [r["message_uid"] for r in rows if "CRON BRIEF" in r["content"]] == mirrored
    assert sum("CRON BRIEF" in str(c) for c in live) == sum("LIVE ASK" in str(c) for c in live) == 1
    # The next turn reads it: no summary and no request of the running turn carries it.
    assert not any("CRON BRIEF" in s for s in summaries)
    assert "CRON BRIEF" not in str(agent.client.chat.completions.create.call_args.kwargs["messages"])


@pytest.mark.parametrize("passes", [1, 2, 3])
@pytest.mark.parametrize("before, after", [
    (["user"], []), (["user", "user"], []), (["user"], ["user"]), (["assistant", "user"], ["user"]),
], ids=["one", "two", "straddling", "mixed_roles"])
def test_delivery_that_landed_before_the_early_save_stays_in_the_live_chat(chat, monkeypatch, before, after, passes):
    """It sits below the saved input, so an id range that keeps it copies the input twice and one that does not
    drops it. The held list never had it: every row the turn did not read must stay, once and unsent."""
    from persistence_assembly import open_persistence, profile_scope

    agent, sessions, summaries, in_place = chat.agent, [], [], chat.agent.compression_in_place
    uids, hook, compress = _mirror_around_the_save(chat, monkeypatch, before, after)

    def one_pass(*args, **kw):
        agent.context_compressor.tail_token_budget = 7_000 - 3_000 * len(sessions)  # each pass has rows left to fold
        out = compress(*args, **kw)
        sessions.append(agent.session_id)
        return out

    def summary(**kw):
        summaries.append(str(kw["messages"]))
        return _reply("## Goal\nSteps.")

    def tokens(*_a, **_kw):
        return 1_000 if len(sessions) >= passes else 200_000 - 15_000 * len(sessions)

    with patch("hermes_cli.lifecycle.invoke_hook", side_effect=hook), \
            patch.object(agent, "_compress_context", one_pass), \
            patch("agent.turn_context._preflight_request_tokens", tokens):
        result = chat.turn([{"type": "text", "text": "LIVE ASK"}, IMAGE], summary)

    assert len(summaries) == passes
    # Only the pass that met the unread rows commits in place; a rotating chat rotates again after it.
    assert len({"sid", *sessions}) == (1 if in_place else passes)
    assert agent.compression_in_place is in_place
    fresh = open_persistence(profile_scope(home=chat.path.parent))
    try:
        rows = transcript_rows(fresh, agent.session_id)
    finally:
        fresh.close()
    assert [r["message_uid"] for r in rows if "BRIEF" in str(r["content"])] == uids
    assert sum("LIVE ASK" in str(r["content"]) for r in rows) == 1
    assert any(IMAGE in m["content"] for m in result["messages"] if isinstance(m["content"], list))
    assert not any("BRIEF" in s for s in summaries)
    assert "BRIEF" not in str(agent.client.chat.completions.create.call_args.kwargs["messages"])
