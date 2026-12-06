"""Per-child iteration budgets through registered delegation and real child execution."""

import json

import pytest

from hermes_constants import get_hermes_home
from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.storage_read import session_row
from tests.tools.test_delegate_continue import _completion
from agent.subagents.sessions import stored_child_session
from tools.registry import registry


@pytest.fixture
def delegation_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    with FakeLLMServer() as server:
        home = tmp_path / "profile"
        write_hermes_home(home, server.base_url, extra_config="delegation:\n  max_iterations: 5\n")
        monkeypatch.setenv("HERMES_HOME", str(home))
        with open_persistence(profile_scope()) as store:
            parent = AIAgent(
                model=MODEL_ID, provider="custom", base_url=server.base_url, api_key="sk-fake-e2e",
                api_mode="chat_completions", max_iterations=11, session_id="budget-parent",
                session_db=store, persistence=store, enabled_toolsets=["file", "delegation"], quiet_mode=True,
                skip_memory=True, skip_context_files=True, save_trajectories=False,
            )
            parent._ensure_db_session()
            try:
                yield parent, store, server, home
            finally:
                parent.close()


def _call(parent, *, dispatch="registry", **args):
    raw = parent._dispatch_delegate_task(args) if dispatch == "agent" else registry.dispatch("delegate_task", args, parent_agent=parent)
    assert isinstance(raw, str)
    result = json.loads(raw)
    if result.get("status") == "dispatched":
        settled = _completion(result["delegation_id"])
        assert isinstance(settled, dict)
        return {**settled, "results": sorted([*result.get("refused", []), *settled["results"]], key=lambda item: item["task_index"])}
    return result


def _budget(store, parent, entry):
    sid = stored_child_session(store, entry["subagent_id"], [parent.session_id])
    assert sid is not None
    row = session_row(store, sid)
    assert row is not None
    return json.loads(row["model_config"])["max_iterations"]


@pytest.mark.parametrize("dispatch", ["registry", "agent"])
def test_siblings_have_independent_budgets_and_omission_keeps_config_default(delegation_run, dispatch):
    parent, store, server, home = delegation_run
    protected = (home / "config.yaml").read_bytes()
    server.push(Text("first child done"), Text("second child done"), Text("third child done"))
    result = _call(parent, dispatch=dispatch, tasks=[
        {"goal": "Inspect the first module", "max_iterations": 1},
        {"goal": "Inspect the second module", "max_iterations": 7},
        {"goal": "Inspect the third module"},
    ])
    assert not result.get("error"), result
    assert len(result["results"]) == 3
    for entry, expected in zip(result["results"], [1, 7, 5], strict=True):
        assert entry["status"] == "completed", entry
        assert _budget(store, parent, entry) == expected
    assert parent.max_iterations == parent.iteration_budget.max_total == 11
    assert (home / "config.yaml").read_bytes() == protected
    assert len(server.main_requests()) == 3
    assert get_hermes_home() == home


@pytest.mark.parametrize("budget", [0, -1, True, False, 1.5, "5", None])
def test_invalid_child_budget_refuses_before_model_calls(delegation_run, budget):
    parent, store, server, _home = delegation_run
    result = _call(parent, tasks=[{"goal": "Inspect the module", "max_iterations": budget}])
    assert "max_iterations" in (result.get("error") or ""), result
    assert server.requests == []
    assert tuple(entry for entry in store.sessions.list_sessions(
        SessionQuery(include_children=True, include_subagents=True, include_hidden=True, include_archived=True,
                     project_compression_tips=False), SessionWindow(limit=None),
    ) if entry.session.parent_session_id == parent.session_id) == ()


def test_invalid_budget_does_not_stop_a_valid_sibling(delegation_run):
    parent, store, server, _home = delegation_run
    server.push(Text("valid sibling done"))
    result = _call(parent, tasks=[
        {"goal": "Inspect the invalid module", "max_iterations": 0},
        {"goal": "Inspect the valid module", "max_iterations": 3},
    ])
    refused, completed = result["results"]
    assert refused["status"] == "error", refused
    assert "max_iterations" in refused["error"]
    assert completed["status"] == "completed", completed
    assert _budget(store, parent, completed) == 3
    assert len(server.main_requests()) == 1


@pytest.mark.parametrize("budget", [None, 1])
@pytest.mark.parametrize("restart", [False, True])
def test_budget_continuation_preserves_explicit_value_or_uses_current_default(delegation_run, budget, restart):
    parent, store, server, home = delegation_run
    args = {} if budget is None else {"max_iterations": budget}
    server.push(Text("initial report"))
    first = _call(parent, tasks=[{"goal": "Inspect the fixture", **args}])
    entry = first["results"][0]
    protected = (home / "config.yaml").read_text()
    (home / "config.yaml").write_text(protected.replace("max_iterations: 5", "max_iterations: 8"))
    if restart:
        from tests.tools.test_delegate_resumable import _forget_process_state
        _forget_process_state()
    server.push(Text("final report"))
    continued = _call(parent, action="continue", subagent_id=entry["subagent_id"], message="Finalize your findings")
    assert not continued.get("error"), continued
    assert _budget(store, parent, continued["results"][0]) == (8 if budget is None else budget)


@pytest.mark.parametrize("restart", [False, True])
def test_explicit_budget_is_used_by_real_loop_and_retained_on_continue(delegation_run, tmp_path, restart):
    parent, store, server, _home = delegation_run
    target = tmp_path / "input.txt"
    target.write_text("fixture contents")
    server.push(ToolCall("read_file", {"path": str(target)}), Text("budget checkpoint"))
    first = _call(parent, tasks=[{
        "goal": "Read the fixture and report its contents", "max_iterations": 1,
    }])
    assert not first.get("error"), first
    entry = first["results"][0]
    assert _budget(store, parent, entry) == 1
    assert entry["truncated"] is True
    assert entry["exit_reason"] == "max_iterations"
    assert entry["api_calls"] <= 2
    assert len(server.main_requests()) <= 2
    if restart:
        from tests.tools.test_delegate_resumable import _forget_process_state
        _forget_process_state()
    server.drop_unconsumed()
    server.push(Text("continued result"))
    continued = _call(parent, action="continue", subagent_id=entry["subagent_id"], message="Return your final report")
    assert not continued.get("error"), continued
    again = continued["results"][0]
    assert again["subagent_id"] == entry["subagent_id"]
    assert _budget(store, parent, again) == 1
    assert again["summary"] == "continued result"
