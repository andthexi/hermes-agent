import pytest
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


class TestWebSessionTreeEndpoints:
    @pytest.fixture(autouse=True)
    def _setup_test_client(self, authenticated_web_client):
        self.client = authenticated_web_client

    def test_session_tree_children_classify_and_return_direct_rows(self):
        from hermes_state import SessionDB

        db = SessionDB()
        try:
            db.create_session(session_id="tree-root", source="cli")
            db.create_session(
                session_id="tree-branch",
                source="desktop",
                parent_session_id="tree-root",
                model_config={"_branched_from": "tree-root"},
            )
            db.create_session(
                session_id="tree-subagent",
                source="tool",
                parent_session_id="tree-root",
                model_config={"_delegate_from": "tree-root"},
            )
            db.create_session(
                session_id="tree-compression",
                source="desktop",
                parent_session_id="tree-root",
            )
            db.create_session(
                session_id="tree-other",
                source="desktop",
                parent_session_id="tree-root",
            )
            db.end_session("tree-root", "compression")
        finally:
            db.close()

        resp = self.client.get("/api/sessions/tree-root/children")
        assert resp.status_code == 200
        children = {row["id"]: row for row in resp.json()["children"]}
        assert set(children) == {
            "tree-branch",
            "tree-subagent",
            "tree-compression",
            "tree-other",
        }
        assert children["tree-branch"]["kind"] == "branch"
        assert children["tree-subagent"]["kind"] == "subagent"
        assert children["tree-compression"]["kind"] == "compression"
        assert children["tree-other"]["kind"] == "compression"

        listed = self.client.get("/api/sessions?tree=true&limit=100").json()
        ids = {row["id"] for row in listed["sessions"]}
        assert "tree-root" in ids
        assert not ids.intersection(children)

    def test_session_messages_exact_does_not_follow_compression_child(self):
        from hermes_state import SessionDB

        db = SessionDB()
        try:
            db.create_session(session_id="exact-parent", source="cli")
            db.create_session(
                session_id="exact-child",
                source="cli",
                parent_session_id="exact-parent",
            )
            db.append_message("exact-parent", "user", "parent transcript")
            db.append_message("exact-child", "user", "child transcript")
            db.end_session("exact-parent", "compression")
        finally:
            db.close()

        exact = self.client.get(
            "/api/sessions/exact-parent/messages?exact=true&limit=500&order=latest"
        )
        assert exact.status_code == 200
        assert exact.json()["session_id"] == "exact-parent"
        assert exact.json()["messages"][0]["content"] == "parent transcript"

        resolved = self.client.get("/api/sessions/exact-parent/messages")
        assert resolved.status_code == 200
        assert resolved.json()["session_id"] == "exact-child"

    def test_latest_descendant_survives_parent_cycle(self):
        db = open_persistence(profile_scope())
        try:
            seed_session(db, "cyc-a", "cli")
            seed_session(db, "cyc-b", "cli", parent_session_id="cyc-a")
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET parent_session_id='cyc-b' WHERE id='cyc-a'"
            ))
        finally:
            db.close()

        resp = self.client.get("/api/sessions/cyc-a/latest-descendant")
        assert resp.status_code == 200
        assert resp.json()["session_id"] == "cyc-b"

    def test_latest_descendant_never_resumes_into_a_subagent_or_branch_child(self):
        db = open_persistence(profile_scope())
        try:
            seed_session(db, "primary", "tui")
            seed_session(db, "primary-sub", "tui", parent_session_id="primary",
                         lineage_kind=SessionLineageKind.DELEGATE)
            seed_session(db, "primary-fork", "tui", parent_session_id="primary",
                         lineage_kind=SessionLineageKind.BRANCH)
            db.sessions.end("primary", "ws_orphan_reap")
            assert self.client.get("/api/sessions/primary/latest-descendant").json()["session_id"] == "primary"

            raw_holder(db)._execute_write(lambda conn: conn.execute(
                "UPDATE sessions SET end_reason='compression' WHERE id='primary'"
            ))
            seed_session(db, "primary-cont", "tui", parent_session_id="primary")
        finally:
            db.close()

        resp = self.client.get("/api/sessions/primary/latest-descendant")
        assert resp.status_code == 200
        assert resp.json()["session_id"] == "primary-cont"
