import sys
import types

import pytest

_original_stdout = sys.stdout


@pytest.fixture(autouse=True)
def restore_stdout():
    yield
    sys.stdout = _original_stdout


def resume_messages(rows):
    return tuple(types.SimpleNamespace(as_openai_message=lambda row=row: dict(row)) for row in rows)


def install_resume_store(server, monkeypatch, *, row, messages=None, lineage=None, retire=None):
    def get(sid):
        found = row(sid)
        if found is None:
            return None
        return types.SimpleNamespace(cwd=found.get("cwd"), git_branch=None, git_repo_root=None,
                                     as_session_row=lambda: dict(found))

    store = types.SimpleNamespace(
        sessions=types.SimpleNamespace(get=get, get_by_title=lambda _title: None,
                                       is_kanban_owned=lambda _sid: False,
                                       retire_undrained_queue_rows=retire or (lambda _sid: 0)),
        lineage=lineage or types.SimpleNamespace(resolve_resume_target=lambda sid: sid, tip=lambda sid: sid,
                                                 ancestor_display_prefix=lambda _sid: ()),
        messages=messages or types.SimpleNamespace(
            assert_resume_safe=lambda *_a, **_k: 0, read_conversation=lambda *_a, **_k: (),
            read_resume_conversations=lambda _sid: types.SimpleNamespace(model=(), display=())))
    monkeypatch.setattr(server, "_get_db", lambda: store)
    monkeypatch.setattr(server, "_persistence_beside", lambda db: db)
    monkeypatch.setattr(server, "_release_persistence", lambda _handle: None)
    return store
