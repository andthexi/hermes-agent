"""Selected-profile credential-pool route isolation across real delegated child calls."""

import json

import hermes_yaml as yaml

from agent.subagents.spawn import delegate_task
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text


def test_selected_profile_pool_isolated_through_real_child_lease_and_loopback(tmp_path, monkeypatch):
    """Children on one shared gateway acquire and send only their selected profile pool key."""
    from agent.credential_pool import CredentialPool, load_pool, _CLEAR_STATUS
    from agent.secret_scope import get_secret
    from hermes_constants import get_hermes_home
    from agent.subagents.routes import delegated_profile_scope, _profile_route

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    os_home = tmp_path / "os-home"
    launch = os_home / ".hermes"
    profile_a, profile_b = launch / "profiles" / "worker-a", launch / "profiles" / "worker-b"
    provider = "fixture-gateway"
    pool_keys = {"launch": "fixture-launch-pool", "worker-a": "fixture-profile-a-pool",
                 "worker-b": "fixture-profile-b-pool"}
    fixed_keys = {"launch": "fixture-launch-fixed", "worker-a": "fixture-a-fixed",
                  "worker-b": "fixture-b-fixed"}
    scopes = {"launch": "fixture-launch-scope", "worker-a": "fixture-a-scope",
              "worker-b": "fixture-b-scope"}

    profiles = ((launch, "launch", "launch-model"), (profile_a, "worker-a", "fake-model"),
                (profile_b, "worker-b", "fake-model"))
    with FakeLLMServer(lambda req: Text(f"completed {req['body']['model']}"),
                       api_key=tuple(pool_keys.values()) + tuple(fixed_keys.values()), record_get=True) as server:
        for home, name, model in profiles:
            home.mkdir(parents=True, exist_ok=True)
            (home / "config.yaml").write_text(yaml.safe_dump({
                "model": {"provider": provider, "default": model},
                "providers": {provider: {"api": server.base_url, "key_env": "FIXTURE_GATEWAY_KEY"}},
                "agent": {"api_max_retries": 1},
            }), encoding="utf-8")
            (home / ".env").write_text(f"FIXTURE_GATEWAY_KEY={fixed_keys[name]}\nFIXTURE_SCOPE={scopes[name]}\n", encoding="utf-8")
            row = {"id": name, "label": name, "auth_type": "api_key", "priority": 0,
                   "source": "manual", "access_token": pool_keys[name], "base_url": server.base_url}
            (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {provider: [row]}}),
                                            encoding="utf-8")
        monkeypatch.setenv("HOME", str(tmp_path / "os-home-anchor"))
        monkeypatch.setenv("HERMES_HOME", str(launch))
        monkeypatch.setenv("FIXTURE_GATEWAY_KEY", fixed_keys["launch"])
        monkeypatch.setenv("FIXTURE_SCOPE", scopes["launch"])

        with delegated_profile_scope(launch):
            parent_route = _profile_route(launch)
            assert [entry.access_token for entry in load_pool(provider).entries()] == [pool_keys["launch"]]
            parent = AIAgent(provider=parent_route.creds["provider"], requested_provider=provider,
                             model=parent_route.creds["model"], base_url=parent_route.creds["base_url"],
                             api_key=parent_route.creds["api_key"], api_mode=parent_route.creds["api_mode"],
                             credential_pool=load_pool(provider),
                             enabled_toolsets=["file"], quiet_mode=True, skip_context_files=True, skip_memory=True,
                             save_trajectories=False)
        assert [entry.access_token for entry in parent._credential_pool.entries()] == [pool_keys["launch"]]
        protected = {path: path.read_bytes() for home in (launch, profile_a, profile_b)
                     for path in (home / "config.yaml", home / ".env")}
        auth_before = {home: json.loads((home / "auth.json").read_text(encoding="utf-8"))
                       for home, _name, _model in profiles}

        leases = []
        acquire = CredentialPool.acquire_lease
        def observe_acquire(pool, credential_id=None):
            lease_id = acquire(pool, credential_id)
            if lease_id:
                entry = next(row for row in pool.entries() if row.id == lease_id)
                leases.append((str(get_hermes_home()), pool.provider, entry.access_token, get_secret("FIXTURE_SCOPE")))
            return lease_id
        monkeypatch.setattr(CredentialPool, "acquire_lease", observe_acquire)
        try:
            result = json.loads(delegate_task(tasks=[
                {"goal": "Identify the worker-a pool acquisition", "profile": "worker-a"},
                {"goal": "Identify the worker-b pool acquisition", "profile": "worker-b"},
            ], parent_agent=parent))
        finally:
            parent.close()

        assert "results" in result, result
        entries = {entry["task_index"]: entry for entry in result["results"]}
        assert {i: entry["status"] for i, entry in entries.items()} == {0: "completed", 1: "completed"}, entries
        assert [entry["summary"] for entry in entries.values()] == ["completed fake-model", "completed fake-model"]
        lease_scopes = {
            home: {(token, scope) for seen_home, _provider, token, scope in leases if seen_home == home}
            for home in (str(profile_a), str(profile_b))
        }
        assert lease_scopes == {
            str(profile_a): {(pool_keys["worker-a"], scopes["worker-a"])},
            str(profile_b): {(pool_keys["worker-b"], scopes["worker-b"])},
        }
        assert all(_provider == provider for _home, _provider, _token, _scope in leases)
        main_requests = [req for req in server.requests if req["kind"] == "main"]
        requests_by_profile = {
            name: [req for req in main_requests if goal in json.dumps(req["body"]["messages"])]
            for name, goal in (("worker-a", "Identify the worker-a pool acquisition"),
                               ("worker-b", "Identify the worker-b pool acquisition"))
        }
        assert {name: len(requests) for name, requests in requests_by_profile.items()} == {
            "worker-a": 1, "worker-b": 1,
        }
        assert {name: requests[0]["auth"] for name, requests in requests_by_profile.items()} == {
            "worker-a": f"Bearer {pool_keys['worker-a']}",
            "worker-b": f"Bearer {pool_keys['worker-b']}",
        }
        assert {path: path.read_bytes() for path in protected} == protected
        for home, _name, _model in profiles:
            auth_after = json.loads((home / "auth.json").read_text(encoding="utf-8"))
            before_pool = auth_before[home]["credential_pool"][provider]
            after_pool = auth_after["credential_pool"][provider]
            assert len(after_pool) == len(before_pool) == 1
            expected_count = before_pool[0].get("request_count", 0) + int(home != launch)
            assert after_pool[0].get("request_count", 0) >= expected_count
            auth_before[home].pop("updated_at", None)
            auth_after.pop("updated_at", None)
            for document in (auth_before[home], auth_after):
                document.setdefault("providers", {})
                for rows in document["credential_pool"].values():
                    for row in rows:
                        row.pop("request_count", None)
                        for status_field in _CLEAR_STATUS:
                            row.pop(status_field, None)
            assert auth_after == auth_before[home]
        assert [entry.access_token for entry in load_pool(provider).entries()] == [pool_keys["launch"]]
        selected = {}
        for home in (profile_a, profile_b):
            with delegated_profile_scope(home):
                selected[str(home)] = [entry.access_token for entry in load_pool(provider).entries()]
        assert selected == {str(profile_a): [pool_keys["worker-a"]], str(profile_b): [pool_keys["worker-b"]]}
        assert get_hermes_home() == launch and get_secret("FIXTURE_SCOPE") == scopes["launch"]
        assert all(secret not in json.dumps(result) for secret in (*pool_keys.values(), *fixed_keys.values()))
