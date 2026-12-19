"""Effective PM members come from explicit, profile-bound config transforms."""

from pathlib import Path

import pytest

from hermes_cli.config_transforms import ConfigTransformError
from pm.plugins_state import enabled_selection, read_home_selection
from pm.workspace import enabled_member_dirs


@pytest.fixture
def profile_homes(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home, work


def plugin(home, name, body="", *, kind="standalone"):
    tree = home / "plugins" / name
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(
        f"name: {tree.name}\nkind: {kind}\npython_dependencies: ['fixture-dep>=1,<2']\n",
        encoding="utf-8",
    )
    if body:
        (tree / "__init__.py").write_text(body, encoding="utf-8")
    if name == "policy" and "def transform_config_load" in body:
        from hermes_cli.home_layout import HomeLayout
        layout = HomeLayout.for_home(home)
        hooks = layout.root_home / "config_transforms"
        hooks.mkdir(parents=True, exist_ok=True)
        profile = layout.profile_name or "default"
        wrapper = f'''
_callback = transform_config_load

def transform_config_load(config, *, context):
    if context["profile"] == {profile!r} and "policy" in config.get("plugins", {{}}).get("enabled", []):
        return _callback(config, context=context)
    return config
'''
        (hooks / "__init__.py").write_text(body + wrapper, encoding="utf-8")
    return tree


def test_inherited_dependency_members_use_real_transform_without_persisting(profile_homes):
    home, _work = profile_homes
    root = plugin(home, "policy", '''
def transform_config_load(config, *, context):
    config["plugins"]["enabled"].append("inherited")
    return config

def register(ctx):
    raise AssertionError("PM must not register ordinary plugins")
''')
    inherited = plugin(home, "inherited", '''
def transform_config_load(config, *, context):
    raise AssertionError("inherited plugins must not join the transform roster")
''')
    path = home / "config.yaml"
    path.write_text("# raw activation\nplugins:\n  enabled: [policy]\n", encoding="utf-8")
    before = path.read_bytes()

    from pm.publication import PluginSelection

    assert enabled_member_dirs() == [root, inherited]
    candidate = PluginSelection({"home": str(home), "enabled": ["policy"], "disabled": []})
    assert candidate.members == [root, inherited]
    assert read_home_selection(home) == {"plugins": {"enabled": ["policy"]}}
    assert path.read_bytes() == before


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("warm_cache", [False, True])
def test_proposed_activation_precedes_transform_for_cold_named_profile(profile_homes, isolation, warm_cache):
    home, work = profile_homes
    (home / "config.yaml").write_text("plugins: {enabled: []}\n", encoding="utf-8")
    root = plugin(work, "policy", '''
def transform_config_load(config, *, context):
    assert context == {"profile": "work"}
    assert config["plugins"]["enabled"] == ["policy"]
    assert config["plugins"]["entries"] == {"policy": {"settings": {"keep": True}}}
    config["plugins"]["enabled"] += ["ordinary", "parked"]
    config["memory"] = {"provider": "memory-member"}
    return config

def register(ctx):
    raise AssertionError("PM must not register")
''')
    ordinary = plugin(work, "ordinary")
    plugin(work, "parked")
    memory = plugin(work, "memory-member", kind="exclusive")
    provider = plugin(work, "model-providers/model-member", kind="model-provider")
    plugin(work, "model-providers/parked-model", kind="model-provider")
    path = work / "config.yaml"
    path.write_text(f'''plugins:
  enabled: []
  isolation: {isolation}
  entries:
    policy:
      settings: {{keep: true}}
''', encoding="utf-8")
    before = path.read_bytes()
    from pm import plugins_state
    if warm_cache:
        with plugins_state.remembering_selections():
            cache = plugins_state._SelectionCache()
            cache.read(work)
            cache.store([home, work])
    cache_path = home / "cache" / "plugin-selection.json"
    cache_before = cache_path.read_bytes() if cache_path.exists() else None
    selected = enabled_selection(proposed_home=work, enabled=["policy"],
                                 disabled=["parked", "model-providers/parked-model"])
    assert (cache_path.read_bytes() if cache_path.exists() else None) == cache_before
    if cache_before is not None:
        assert b"settings" not in cache_before
        assert b"isolation" not in cache_before

    assert selected == {work / "plugins": [("policy", root), ("ordinary", ordinary),
                                          ("memory-member", None), ("model-providers/model-member", provider)]}
    assert memory.is_dir()
    assert path.read_bytes() == before
    assert read_home_selection(work)["plugins"]["enabled"] == []


@pytest.mark.parametrize("result", ['config["plugins"] = []', 'config["memory"] = []',
                                    'config["plugins"]["enabled"] = "broken"'])
def test_malformed_effective_selection_refuses_instead_of_shrinking(profile_homes, result):
    home, _work = profile_homes
    plugin(home, "policy", f'''
def transform_config_load(config, *, context):
    {result}
    return config
''')
    path = home / "config.yaml"
    path.write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="must be"):
        enabled_selection()
    assert path.read_bytes() == before


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_transform_failure_refuses_with_no_config_or_publication_writes(profile_homes, isolation):
    home, _work = profile_homes
    plugin(home, "policy", '''
def transform_config_load(config, *, context):
    raise RuntimeError("external policy is unavailable")
''')
    path = home / "config.yaml"
    path.write_text(f"plugins: {{enabled: [policy], isolation: {isolation}}}\n", encoding="utf-8")
    active = home / "installs" / "fixture" / "selected.json"
    active.parent.mkdir(parents=True)
    active.write_text('{"generation": "keep"}', encoding="utf-8")
    before = path.read_bytes(), active.read_bytes()
    from pm.publication import PluginSelection

    with pytest.raises(ConfigTransformError, match="root config_transforms.*external policy is unavailable"):
        PluginSelection({"home": str(home), "enabled": ["policy"], "disabled": []})
    assert (path.read_bytes(), active.read_bytes()) == before


def test_external_policy_is_recomputed_with_unchanged_yaml(profile_homes):
    home, _work = profile_homes
    policy = home / "policy.txt"
    policy.write_text("first", encoding="utf-8")
    root = plugin(home, "policy", f'''
from pathlib import Path

def transform_config_load(config, *, context):
    config["plugins"]["enabled"].append(Path({str(policy)!r}).read_text())
    return config
''')
    first, second = plugin(home, "first"), plugin(home, "second")
    path = home / "config.yaml"
    path.write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    before = path.read_bytes()
    assert enabled_member_dirs() == [root, first]
    policy.write_text("second", encoding="utf-8")
    assert enabled_member_dirs() == [root, second]
    assert path.read_bytes() == before


def test_staged_member_selection_uses_operator_root_before_first_publication(profile_homes, tmp_path):
    home, _work = profile_homes
    target = home / "plugins" / "policy"
    from tests.hermes_cli.test_config_transforms import make_root_hook
    make_root_hook(home, '''
def transform_config_load(config, *, context):
    config["plugins"]["enabled"].append("inherited")
    return config
''')
    staged = plugin(tmp_path / "candidate", "policy")
    inherited = plugin(home, "inherited")
    (home / "config.yaml").write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    assert enabled_selection(installing=target, staged=staged) == {
        home / "plugins": [("policy", target), ("inherited", inherited)]}
    assert not target.exists()


def test_effective_disable_refuses_default_on_model_provider_staging(profile_homes, tmp_path):
    from pm.workspace import staged_plugin_active

    home, _work = profile_homes
    plugin(home, "policy", '''
def transform_config_load(config, *, context):
    config["plugins"]["disabled"] = ["model-member"]
    return config
''')
    target = plugin(home, "model-member", kind="model-provider")
    staged = plugin(tmp_path / "candidate", "model-member", kind="model-provider")
    (home / "config.yaml").write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    assert not staged_plugin_active(staged, target)
