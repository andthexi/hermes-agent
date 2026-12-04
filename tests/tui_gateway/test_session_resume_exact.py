import types
from tests.tui_gateway.fixtures.session_resume import (
    install_resume_store,
    resume_messages,
    restore_stdout as _restore_stdout,
)


def test_session_resume_exact_skips_descendant_resolution(server, monkeypatch):
    seen = []

    class _DB:
        def get_session(self, sid):
            return {"id": sid, "message_count": 1}

        def get_session_by_title(self, _title):
            return None

        def resolve_resume_session_id(self, sid):
            seen.append(sid)
            return "unrelated-descendant"

        def get_resume_conversations(self, session_id):
            history = [{"role": "user", "content": session_id}]
            return history, history

        def reopen_session(self, _sid):
            return None

        def get_ancestor_display_prefix(self, _sid):
            return []

    def resolve_target(sid):
        seen.append(sid)
        return "unrelated-descendant"

    stored = resume_messages([{"role": "user", "content": "selected-child"}])
    install_resume_store(server, monkeypatch, row=lambda sid: {"id": sid, "message_count": 1},
                         lineage=types.SimpleNamespace(resolve_resume_target=resolve_target,
                                                       tip=resolve_target, ancestor_display_prefix=lambda _sid: ()),
                         messages=types.SimpleNamespace(assert_resume_safe=lambda *_a, **_k: 0,
                             read_resume_conversations=lambda _sid: types.SimpleNamespace(model=stored, display=stored)))
    monkeypatch.setattr(server, "_make_agent", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(server, "_init_session", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server, "_session_info", lambda *_args, **_kwargs: {"model": "test/model"})

    response = server.handle_request(
        {
            "id": "r-exact",
            "method": "session.resume",
            "params": {
                "session_id": "selected-child",
                "exact": True,
                "eager_build": True,
            },
        }
    )

    assert "error" not in response
    assert response["result"]["resumed"] == "selected-child"
    assert seen == []
