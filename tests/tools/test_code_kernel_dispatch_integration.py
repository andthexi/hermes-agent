"""Cell dispatch combines exact grants with shared sandbox tracking."""

import json

from agent import session_worktrees
from tools import calls
from tools.code_kernel import CellAuthority
from tools.context import current_exact_tool_scope, exact_tool_scope
from tools.file_tools_read_tracking import is_programmatic_read


def test_cell_dispatch_binds_exact_scope_and_shared_sandbox_context(monkeypatch):
    events = []

    def handle(name, args, **identity):
        events.append(("dispatch", name, dict(identity)))
        assert current_exact_tool_scope() == frozenset({"read_file"})
        assert is_programmatic_read()
        return json.dumps({"content": "fixture"})

    agent = object()

    def record(caller, name, args, task_id, result):
        events.append(("record", name, task_id))
        assert caller is agent
        assert current_exact_tool_scope() == frozenset({"read_file"})
        assert not is_programmatic_read()
        assert json.loads(result) == {"content": "fixture"}

    monkeypatch.setattr(calls, "handle_function_call", handle)
    monkeypatch.setattr(session_worktrees, "note_tool_call", record)
    with exact_tool_scope({"execute_code", "read_file"}), session_worktrees.recording_nested_calls(agent):
        authority = CellAuthority("task", frozenset({"read_file", "write_file"}),
                                  session_id="session", turn_id="turn", conversation_id="conversation")
    assert authority.allowed_tools == frozenset({"read_file"})
    assert json.loads(authority.dispatch("read_file", {"path": "fixture"})) == {"content": "fixture"}
    assert events == [
        ("dispatch", "read_file", {"task_id": "task", "session_id": "session",
                                    "turn_id": "turn", "conversation_id": "conversation"}),
        ("record", "read_file", "task"),
    ]
    assert current_exact_tool_scope() is None
    assert not is_programmatic_read()
    assert "exact tool grant" in json.loads(authority.dispatch("write_file", {}))["error"]
    authority.retire()
    assert "retired" in json.loads(authority.dispatch("read_file", {}))["error"]
    assert len(events) == 2