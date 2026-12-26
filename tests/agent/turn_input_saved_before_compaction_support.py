"""Fresh-chat setup shared by the turn-input compaction behavior tests.

Keep fourteen real setup turns per case. Splitting the behavior files bounds
per-file runtime without seeding replacement state or sharing mutable chats.
"""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence.conversation.messages import ConversationRequest
from tests.fixtures.storage_read import conversation, transcript_rows

IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}


class Killed(BaseException):
    """Stands for the process dying: nothing after the summary request runs."""


def _reply(content, prompt_tokens=5_000):
    message = SimpleNamespace(content=content, tool_calls=None)
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=100, total_tokens=prompt_tokens + 100)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")], model="test/model", usage=usage)


@pytest.fixture(params=[True, False], ids=["in_place", "rotate"])
def chat(request, tmp_path, monkeypatch):
    """A chat whose last answer reported usage over the threshold, so its next turn compacts first."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("agent.title_generator.call_llm", lambda **_kw: _reply("Title"))
    db = open_persistence(profile_scope(home=tmp_path))
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
                        quiet_mode=True, persistence=db, session_id="sid", skip_context_files=True, skip_memory=True)
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent.compression_in_place = request.param
    agent.context_compressor.prepared_compaction = None  # the summary is asked for at turn start, not ahead of it

    def turn(text, summary=None, tokens=5_000, **kwargs):
        history = [m for m in conversation(db, agent.session_id, ConversationRequest(repair_alternation=True))]
        agent.client.chat.completions.create.reset_mock()
        agent.client.chat.completions.create.side_effect = [_reply("answer " + "lorem ipsum " * 300, tokens)]
        with patch("agent.context_compressor.call_llm", summary or (lambda **_kw: _reply("## Goal\nSteps."))):
            return agent.run_conversation(text, conversation_history=history, task_id="sid", **kwargs)

    for n in range(14):
        turn(f"step {n}", tokens=200_000 if n == 13 else 5_000)
    yield SimpleNamespace(db=db, agent=agent, turn=turn, path=tmp_path / "state.db")
    db.close()


def _saved(chat, text):
    """Active rows holding ``text`` as an independent process sees them."""
    with sqlite3.connect(f"file:{chat.path}?mode=ro", uri=True) as conn:
        return [r[0] for r in conn.execute(
            "SELECT content FROM messages WHERE active = 1 AND role = 'user' AND content LIKE ?", (f"%{text}%",))]


def _mirror_around_the_save(chat, monkeypatch, before, after=()):
    """Mirror deliveries on both sides of the early save: ``before`` once the history is loaded, ``after`` ahead
    of the first pass. Returns the uids written and the replacements for the hook and ``_compress_context``."""
    from gateway.mirror import mirror_to_session

    monkeypatch.setenv("HERMES_HOME", str(chat.path.parent))
    compress, uids = chat.agent._compress_context, []

    def mirror(roles):
        for role in roles:
            assert mirror_to_session("telegram", "1", f"BRIEF {len(uids)}", role=role, session_id=chat.agent.session_id)
            uids.append(transcript_rows(chat.db, chat.agent.session_id)[-1]["message_uid"])

    def hook(name, **_kw):
        if name == "pre_llm_call":
            mirror(before)
        return []

    def one_pass(*args, **kw):
        if len(uids) == len(before):
            mirror(after)
        return compress(*args, **kw)

    return uids, hook, one_pass


def _turn_with_history(chat, text, reshape=None, tokens=5_000, error=None):
    """One turn over the reloaded chat; ``reshape`` edits the loaded history as a surface or a repair would."""
    history = conversation(chat.db, chat.agent.session_id, ConversationRequest(repair_alternation=True))
    if reshape:
        reshape(history)
    create = chat.agent.client.chat.completions.create
    create.reset_mock()
    create.side_effect = error or [_reply("answer " + "lorem ipsum " * 300, tokens)] * 3
    with patch("agent.context_compressor.call_llm", lambda **_kw: _reply("## Goal\nSteps.")):
        return chat.agent.run_conversation(text, conversation_history=history, task_id="sid")


def _stands_for_unnamed_rows(history):
    from session_rules.turns import UNNAMED_DURABLE_ROWS

    history[-1][UNNAMED_DURABLE_ROWS] = 1
