"""PUT /api/config `unset`: the deep merge can only add or change keys, so a removal names its path."""

import pytest
import hermes_yaml as yaml

import hermes_cli.config as config_mod

_CONFIG = """# hand-written: keep me
display:
  personality: poet
personalities:
  poet:
    description: Verse
    system_prompt: Answer in rhyming couplets.
  pirate-ish: Talk like a pirate.
agent:
  personalities:
    poet: Overridden in agent.
"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    from starlette.testclient import TestClient
    from tui_gateway import server
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._RAW_CONFIG_CACHE.clear()
    (tmp_path / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    c = TestClient(app, raise_server_exceptions=False)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    yield c, tmp_path / "config.yaml"
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def test_unset_removes_the_named_entries_and_keeps_their_siblings(client):
    c, path = client
    r = c.put("/api/config", json={
        "config": {"display": {"personality": ""}},
        "unset": [["personalities", "poet"], ["agent", "personalities", "poet"], ["personalities", "missing"]],
    })
    assert r.status_code == 200, r.text

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["personalities"] == {"pirate-ish": "Talk like a pirate."}
    assert "poet" not in (raw.get("agent") or {}).get("personalities", {})
    assert raw["display"]["personality"] == ""


def test_a_put_without_unset_still_never_drops_a_key(client):
    c, path = client
    r = c.put("/api/config", json={"config": {"personalities": {"bard": {"system_prompt": "Sing."}}}})
    assert r.status_code == 200, r.text

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(raw["personalities"]) == {"poet", "pirate-ish", "bard"}


def test_unset_saves_through_the_round_trip_writer(client):
    """A removal is a full-state replace (``atomic_config_replace``), not a raw dump: comments stay."""
    c, path = client
    r = c.put("/api/config", json={"config": {}, "unset": [["personalities", "poet"]]})
    assert r.status_code == 200, r.text
    assert path.read_text(encoding="utf-8").startswith("# hand-written: keep me\n")


@pytest.mark.parametrize("path", [
    ["display"],                      # a whole section
    ["model", "default"],             # a setting
    ["personalities"],                # the block itself, not one entry
    ["agent", "personalities", "poet", "system_prompt"],  # inside an entry
    ["personalities", " "],
    [],
])
def test_unset_refuses_paths_outside_the_personality_entries(client, path):
    c, file = client
    before = file.read_bytes()
    r = c.put("/api/config", json={"config": {"display": {"personality": "x"}}, "unset": [path]})
    assert r.status_code == 422, r.text
    assert file.read_bytes() == before


def test_status_advertises_which_blocks_can_be_unset(client):
    c, _ = client
    body = c.get("/api/status").json()
    assert body["config_unset"] == ["personalities", "agent.personalities"]


def _effective(path):
    """The config the runtime loads next, read back from disk (not the PUT response)."""
    config_mod._LOAD_CONFIG_CACHE.clear()
    config_mod._RAW_CONFIG_CACHE.clear()
    return config_mod.load_config()


def test_unset_runs_before_the_merge_so_a_recreated_entry_replaces_the_old_one(client):
    """Delete then re-create under the same name in one save: the new entry must not inherit the
    deleted one's fields (its tone would reach the prompt)."""
    from hermes_cli.personality import resolve_ephemeral_system_prompt

    c, path = client
    path.write_text("display:\n  personality: poet\npersonalities:\n  poet:\n    description: Old\n"
                    "    system_prompt: old\n    tone: Stern\n", encoding="utf-8")
    r = c.put("/api/config", json={"config": {"personalities": {"poet": {"system_prompt": "new"}}},
                                   "unset": [["personalities", "poet"]]})
    assert r.status_code == 200, r.text

    cfg = _effective(path)
    assert cfg["personalities"] == {"poet": {"system_prompt": "new"}}
    assert resolve_ephemeral_system_prompt(cfg) == "new"


def test_unset_matches_a_yaml_key_that_is_not_a_string(client):
    """An unquoted ``42:`` loads as an int; the client names it ``"42"`` (JSON keys are strings)."""
    c, path = client
    path.write_text("personalities:\n  42: Answer.\n  bard: Sing.\n", encoding="utf-8")
    r = c.put("/api/config", json={"config": {}, "unset": [["personalities", "42"]]})
    assert r.status_code == 200, r.text

    assert _effective(path)["personalities"] == {"bard": "Sing."}

    # Replacing it (the client's delete + re-create, or edit) leaves one entry, not 42 and "42".
    path.write_text("personalities:\n  42: Answer.\n", encoding="utf-8")
    r = c.put("/api/config", json={"config": {"personalities": {"42": {"system_prompt": "Edited."}}},
                                   "unset": [["personalities", "42"]]})
    assert r.status_code == 200, r.text
    assert _effective(path)["personalities"] == {"42": {"system_prompt": "Edited."}}


def test_raw_yaml_and_reset_skip_save_transformers(client):
    c, path = client
    plugin = path.parent / "plugins" / "raw-save-fixture"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: raw-save-fixture\nversion: 1.0\nkind: standalone\n")
    (plugin / "__init__.py").write_text('''
def transform_config_save(config, *, context):
    config["unexpected_transform"] = True
    return config

def register(ctx):
    pass
''')
    path.write_text("plugins:\n  enabled: [raw-save-fixture]\n")
    manual = {"plugins": {"enabled": ["raw-save-fixture"]}, "manual": "value"}
    response = c.put("/api/config/raw", json={"yaml_text": yaml.safe_dump(manual)})
    assert response.status_code == 200, response.text
    assert yaml.safe_load(path.read_text()) == manual
    response = c.put("/api/config/raw", json={"yaml_text": '{"_config_version":12}'})
    assert response.status_code == 200, response.text
    assert yaml.safe_load(path.read_text()) == {"_config_version": 12}


def test_raw_export_resolves_named_profile_without_hydration(client, monkeypatch):
    from hermes_cli import web_server_profiles

    c, path = client
    named = path.parent / "profiles" / "secondary"
    named.mkdir(parents=True)
    (named / "config.yaml").write_text("model:\n  default: '${RAW_MODEL}'\n  provider: fixture\n")
    monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", lambda name: named)
    response = c.get("/api/config?raw_source=true&profile=secondary")
    assert response.status_code == 200, response.text
    assert response.json() == {"model": {"default": "${RAW_MODEL}", "provider": "fixture"}}
    assert path.read_text().startswith("# hand-written")


def test_raw_export_skips_transform_imports_and_refuses_malformed_source(client):
    c, path = client
    plugin = path.parent / "plugins" / "raw-fixture"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: raw-fixture\nversion: 1.0\nkind: standalone\n")
    (plugin / "__init__.py").write_text("raise RuntimeError('raw export must not import')\n")
    path.write_text("plugins:\n  enabled: [raw-fixture]\n")
    response = c.get("/api/config?raw_source=true")
    assert response.status_code == 200, response.text
    assert response.json() == {"plugins": {"enabled": ["raw-fixture"]}}
    path.write_text("plugins: [broken\n")
    assert c.get("/api/config?raw_source=true").status_code == 422


def test_raw_export_and_full_reset_preserve_raw_boundaries(client):
    c, path = client
    source = {"_config_version": 12, "model": {"default": "${MODEL}", "provider": "fixture"},
              "personalities": {"poet.name": "Verse"}, "raw-only": {"value": True}}
    path.write_text(yaml.safe_dump(source))
    response = c.get("/api/config?raw_source=true")
    assert response.status_code == 200, response.text
    assert response.json() == source
    response = c.put("/api/config/raw", json={"yaml_text": '{"_config_version":12}'})
    assert response.status_code == 200, response.text
    assert yaml.safe_load(path.read_text()) == {"_config_version": 12}


def test_managed_install_refuses_full_reset(client):
    c, path = client
    (path.parent / ".managed").write_text("nixos")
    before = path.read_bytes()
    response = c.put("/api/config/raw", json={"yaml_text": "{}"})
    assert response.status_code == 409, response.text
    assert path.read_bytes() == before


def test_a_managed_install_refuses_the_save_and_advertises_no_removal(client):
    """A package-managed config.yaml is never written: the PUT must say so, not answer ok."""
    c, path = client
    config_mod.ensure_hermes_home()  # a managed home is laid out by its activation, not by Hermes
    (path.parent / ".managed").write_text("nixos", encoding="utf-8")
    before = path.read_bytes()

    assert c.get("/api/status").json()["config_unset"] == []
    r = c.put("/api/config", json={"config": {}, "unset": [["personalities", "poet"]]})
    assert r.status_code == 409, r.text
    assert "managed" in r.json()["detail"]
    assert path.read_bytes() == before
    assert "poet" in _effective(path)["personalities"]
