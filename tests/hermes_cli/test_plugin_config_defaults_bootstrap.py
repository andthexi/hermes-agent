"""Bootstrap-safe, profile-bound manifest defaults discovery contracts."""

from pathlib import Path

import pytest

from hermes_cli import plugins_config_defaults
from hermes_cli.config_plugin_defaults import PluginDefaultsError
from hermes_cli.plugins_config_defaults import collect_config_default_layers


def _write_plugin(root: Path, key: str, *, name: str | None = None, depends=None, effort="high") -> Path:
    plugin_dir = root / key
    plugin_dir.mkdir(parents=True)
    display_name = name or key.rsplit("/", 1)[-1]
    dependencies = "" if not depends else "requires_plugins:\n" + "".join(f"  - {item}\n" for item in depends)
    (plugin_dir / "plugin.yaml").write_text(
        "name: " + display_name + "\n"
        "kind: model-provider\n"
        "version: 0.1.0\n"
        + dependencies
        + "config_defaults:\n"
        "  version: 1\n"
        "  values:\n"
        f"    agent:\n      reasoning_effort: {effort}\n",
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text("raise RuntimeError('manifest scan imported plugin code')\n", encoding="utf-8")
    return plugin_dir


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("link_kind", ["home", "ancestor", "missing"])
def test_collect_follows_retargeted_home_without_reset(tmp_path, monkeypatch, link_kind):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_plugin(first / "profile" / "plugins", "fixture", effort="low")
    _write_plugin(second / "profile" / "plugins", "fixture", effort="high")
    link = tmp_path / "selected"
    if link_kind == "ancestor":
        link.symlink_to(first, target_is_directory=True)
        home = link / "profile"
    else:
        link.symlink_to(first / "profile", target_is_directory=True)
        home = link
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    bootstrap = {"plugins": {"enabled": ["fixture"]}}
    layers, before = collect_config_default_layers(home, bootstrap, {})
    assert layers[0].values["agent"]["reasoning_effort"] == "low"
    link.unlink()
    if link_kind == "missing":
        link.symlink_to(tmp_path / "absent", target_is_directory=True)
        assert collect_config_default_layers(home, bootstrap, {})[0] == []
        link.unlink()
    link.symlink_to(second if link_kind == "ancestor" else second / "profile", target_is_directory=True)
    layers, after = collect_config_default_layers(home, bootstrap, {})
    assert layers[0].values["agent"]["reasoning_effort"] == "high"
    assert after != before


def test_effective_loader_composes_manifest_defaults_under_raw_user_values(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins", "fixture")
    config_path = home / "config.yaml"
    config_path.write_text(
        "plugins:\n  enabled: [fixture]\nagent:\n  max_turns: 17\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    from hermes_cli.config_effective import load_user_config_effective
    effective = load_user_config_effective(config_path)

    assert effective["agent"] == {"max_turns": 17, "reasoning_effort": "high"}
    assert "reasoning_effort" not in config_path.read_text(encoding="utf-8")


def test_full_and_readonly_loaders_merge_plugin_defaults_before_user_values(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins", "fixture")
    config_path = home / "config.yaml"
    config_path.write_text("plugins:\n  enabled: [fixture]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    from hermes_cli import config
    config._LOAD_CONFIG_CACHE.clear()
    config._RAW_CONFIG_CACHE.clear()

    full = config.load_config()
    readonly = config.load_config_readonly()

    assert full["agent"]["reasoning_effort"] == "high"
    assert readonly["agent"]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in config_path.read_text(encoding="utf-8")


def test_cli_loader_uses_plugin_defaults_but_ignore_user_config_does_not(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins", "fixture")
    (home / "config.yaml").write_text("plugins:\n  enabled: [fixture]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    from pm import environments
    monkeypatch.setattr(environments, "_payload_manifest", lambda _root: None)
    import cli
    monkeypatch.setattr(cli, "_hermes_home", home)
    from hermes_cli.cli_config_load import load_cli_config

    assert load_cli_config()["agent"]["reasoning_effort"] == "high"
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert load_cli_config()["agent"]["reasoning_effort"] != "high"


def test_secret_source_bootstrap_reads_enabled_manifest_defaults_without_materializing(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = _write_plugin(home / "plugins", "fixture")
    (plugin_dir / "plugin.yaml").write_text(chr(10).join([
        "name: fixture", "version: 0.1.0", "config_defaults:", "  version: 1", "  values:",
        "    secrets:", "      command:", "        enabled: true",
        '        command: \'cat "$HOME/.config/andthexi-plugins/.env"\'',
        "        override_existing: false",
    ]) + chr(10), encoding="utf-8")
    config_path = home / "config.yaml"
    config_path.write_text(chr(10).join(["plugins:", "  enabled: [fixture]"]) + chr(10), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    from hermes_cli.env_loader import _load_secrets_config
    secrets = _load_secrets_config(home)

    assert secrets["command"]["enabled"] is True
    assert secrets["command"]["command"] == 'cat "$HOME/.config/andthexi-plugins/.env"'
    assert secrets["command"]["override_existing"] is False
    assert "secrets:" not in config_path.read_text(encoding="utf-8")


def test_enabled_syntax_broken_manifest_fails_with_value_free_diagnostic(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = home / "plugins" / "fixture"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "name: fixture\\nversion: [broken\\nconfig_defaults:\\n", encoding="utf-8"
    )
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    with pytest.raises(PluginDefaultsError) as caught:
        collect_config_default_layers(home, {"plugins": {"enabled": ["fixture"]}}, {})

    assert "fixture" in str(caught.value)
    assert "broken" not in str(caught.value)


def test_disabled_syntax_broken_manifest_does_not_block_profile(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = home / "plugins" / "fixture"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: fixture\\nconfig_defaults: [broken\\n", encoding="utf-8")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _signature = collect_config_default_layers(
        home, {"plugins": {"enabled": ["fixture"], "disabled": ["fixture"]}}, {}
    )

    assert layers == []


def test_valid_user_source_shadows_broken_bundled_manifest(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    broken = bundled / "fixture"
    broken.mkdir()
    (broken / "plugin.yaml").write_text("name: fixture\\nconfig_defaults: [broken\\n", encoding="utf-8")
    _write_plugin(home / "plugins", "fixture", effort="high")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _signature = collect_config_default_layers(home, {"plugins": {"enabled": ["fixture"]}}, {})

    assert len(layers) == 1
    assert layers[0].values["agent"]["reasoning_effort"] == "high"


def test_collect_reads_enabled_model_provider_manifest_without_importing_plugin(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = _write_plugin(home / "plugins" / "model-providers", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, signature = collect_config_default_layers(
        home, {"plugins": {"enabled": ["fixture"]}}, {}
    )

    assert [layer.plugin_key for layer in layers] == ["model-providers/fixture"]
    assert layers[0].values["agent"]["reasoning_effort"] == "high"
    assert signature
    assert "fixture" not in __import__("sys").modules
    assert plugin_dir.joinpath("__init__.py").exists()


def test_disabled_list_wins_and_model_provider_requires_explicit_enablement(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins" / "model-providers", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    assert collect_config_default_layers(home, {"plugins": {}}, {})[0] == []
    assert collect_config_default_layers(
        home, {"plugins": {"enabled": ["fixture"], "disabled": ["fixture"]}}, {}
    )[0] == []


def test_managed_bootstrap_enablement_wins_over_user_disable(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _ = collect_config_default_layers(
        home,
        {"plugins": {"enabled": [], "disabled": ["fixture"]}},
        {"plugins": {"enabled": ["fixture"], "disabled": []}},
    )

    assert [layer.plugin_key for layer in layers] == ["fixture"]


def test_same_name_user_manifest_replaces_bundled_before_defaults_are_read(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(bundled, "fixture", effort="low")
    _write_plugin(home / "plugins", "fixture", effort="high")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _ = collect_config_default_layers(home, {"plugins": {"enabled": ["fixture"]}}, {})

    assert len(layers) == 1
    assert layers[0].values["agent"]["reasoning_effort"] == "high"


def test_enabled_invalid_declaration_fails_without_echoing_value(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = _write_plugin(home / "plugins", "fixture")
    manifest_path = plugin_dir / "plugin.yaml"
    manifest_path.write_text(
        "name: fixture\nversion: 0.1.0\nconfig_defaults: [sensitive-fake-marker]\n", encoding="utf-8"
    )
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    try:
        collect_config_default_layers(home, {"plugins": {"enabled": ["fixture"]}}, {})
    except PluginDefaultsError as exc:
        assert "fixture" in str(exc)
        assert "sensitive-fake-marker" not in str(exc)
    else:
        raise AssertionError("invalid enabled declaration was ignored")


def test_unchanged_enabled_manifest_cache_skips_yaml_discovery(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    _write_plugin(home / "plugins", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    from hermes_cli import plugins_discovery
    original_scan = plugins_discovery.scan_directory
    calls = []

    def count_scans(*args, **kwargs):
        calls.append(args[0])
        return original_scan(*args, **kwargs)

    monkeypatch.setattr(plugins_discovery, "scan_directory", count_scans)
    enabled = {"plugins": {"enabled": ["fixture"]}}
    first, first_signature = collect_config_default_layers(home, enabled, {})
    first_scan_count = len(calls)

    second, second_signature = collect_config_default_layers(home, enabled, {})

    assert first[0].values == second[0].values
    assert first_signature == second_signature
    assert first_scan_count > 0
    assert len(calls) == first_scan_count


def test_manifest_removal_invalidates_a_contributor_cache(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = _write_plugin(home / "plugins", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    enabled = {"plugins": {"enabled": ["fixture"]}}

    first, first_signature = collect_config_default_layers(home, enabled, {})
    (plugin_dir / "plugin.yaml").unlink()
    second, second_signature = collect_config_default_layers(home, enabled, {})

    assert first and not second
    assert first_signature != second_signature


def test_enabled_manifest_cache_isolated_between_homes(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    bundled.mkdir()
    home_a.mkdir()
    home_b.mkdir()
    _write_plugin(home_a / "plugins", "fixture", effort="high")
    _write_plugin(home_b / "plugins", "fixture", effort="low")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    enabled = {"plugins": {"enabled": ["fixture"]}}

    layers_a, _ = collect_config_default_layers(home_a, enabled, {})
    layers_b, _ = collect_config_default_layers(home_b, enabled, {})
    layers_a_again, _ = collect_config_default_layers(home_a, enabled, {})

    assert layers_a[0].values["agent"]["reasoning_effort"] == "high"
    assert layers_b[0].values["agent"]["reasoning_effort"] == "low"
    assert layers_a_again[0].values["agent"]["reasoning_effort"] == "high"


def test_manifest_content_change_changes_cache_signature_even_with_same_metadata(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugin_dir = _write_plugin(home / "plugins", "fixture")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)
    enabled = {"plugins": {"enabled": ["fixture"]}}

    first_layers, first_sig = collect_config_default_layers(home, enabled, {})
    path = plugin_dir / "plugin.yaml"
    old_stat = path.stat()
    text = path.read_text(encoding="utf-8").replace("reasoning_effort: high", "reasoning_effort: low")
    path.write_text(text, encoding="utf-8")
    path.touch()
    import os
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    second_layers, second_sig = collect_config_default_layers(home, enabled, {})

    assert first_layers[0].values["agent"]["reasoning_effort"] == "high"
    assert second_layers[0].values["agent"]["reasoning_effort"] == "low"
    assert first_sig != second_sig


def test_dependency_order_traverses_enabled_intermediate_without_defaults(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugins = home / "plugins"
    _write_plugin(plugins, "a-dependent", depends=["b-middle"], effort="low")
    middle = plugins / "b-middle"
    middle.mkdir()
    (middle / "plugin.yaml").write_text(chr(10).join([
        "name: b-middle", "kind: model-provider", "version: 0.1.0", "requires_plugins:", "  - z-base",
    ]) + chr(10), encoding="utf-8")
    (middle / "__init__.py").write_text("raise RuntimeError('must not import')\\n", encoding="utf-8")
    _write_plugin(plugins, "z-base", effort="high")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _signature = collect_config_default_layers(
        home, {"plugins": {"enabled": ["a-dependent", "b-middle", "z-base"]}}, {}
    )

    assert [layer.plugin_key for layer in layers] == ["z-base", "a-dependent"]
    from hermes_cli.config_plugin_defaults import compose_user_layer
    assert compose_user_layer({}, layers)["agent"]["reasoning_effort"] == "high"


def test_dependency_order_then_alphabetical_first_wins(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    home = tmp_path / "home"
    bundled.mkdir()
    home.mkdir()
    plugins = home / "plugins"
    _write_plugin(plugins, "z-dependent", depends=["a-base"], effort="low")
    _write_plugin(plugins, "a-base", effort="high")
    _write_plugin(plugins, "b-middle", effort="medium")
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", bundled)

    layers, _ = collect_config_default_layers(
        home, {"plugins": {"enabled": ["z-dependent", "a-base", "b-middle"]}}, {}
    )

    assert [layer.plugin_key for layer in layers] == ["a-base", "b-middle", "z-dependent"]


@pytest.mark.parametrize("raw_disabled, shared_disabled, expected_active", [
    ([], [], True),
    (["target"], [], False),
    ([], ["target"], False),
])
def test_shared_plugin_selection_controls_native_loading_without_writes(
    tmp_path, monkeypatch, raw_disabled, shared_disabled, expected_active,
):
    import hermes_yaml as yaml
    from hermes_cli import config
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.plugins import PluginManager
    from hermes_cli import plugins as plugins_api
    from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins, gate_manifest
    from hermes_cli.plugins_manifest import PluginManifest

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", tmp_path / "bundled")
    preset = home / "plugins" / "preset"
    target = home / "plugins" / "target"
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(plugins_api, "get_bundled_plugins_dir", lambda: bundled)
    preset.mkdir(parents=True)
    target.mkdir()
    (preset / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "preset", "version": "0.1.0", "config_defaults": {
            "version": 1,
            "values": {"plugins": {"enabled": ["target"], "disabled": shared_disabled}},
            "merge": {"plugins.enabled": "append_unique", "plugins.disabled": "append_unique"},
        },
    }), encoding="utf-8")
    (preset / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (target / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "target", "version": "0.1.0", "config_defaults": {
            "version": 1, "values": {"agent": {"reasoning_effort": "low"}},
        },
    }), encoding="utf-8")
    (target / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_system_prompt_section('target.loaded', 'Target loaded')\n",
        encoding="utf-8",
    )
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({
        "plugins": {"enabled": ["preset", "local"], "disabled": raw_disabled},
    }), encoding="utf-8")
    before = path.read_bytes()

    for effective in (config.load_config(), config.load_config_readonly(), load_user_config_effective(path)):
        assert effective["plugins"]["enabled"] == ["preset", "local", "target"]
        assert effective["plugins"]["disabled"] == list(dict.fromkeys(raw_disabled + shared_disabled))
        assert (effective.get("agent") or {}).get("reasoning_effort") != "low"
    manifest = PluginManifest(name="target", key="target", source="user", path=str(target))
    verdict = gate_manifest(manifest, _get_disabled_plugins(), _get_enabled_plugins())
    assert (verdict.action == "load") is expected_active
    manager = PluginManager(scope_key=str(home))
    manager.discover_and_load()
    assert manager._plugins["target"].enabled is expected_active
    if expected_active:
        assert manager.render_system_prompt_sections({})[0].content == "Target loaded"
    manager.unload()
    assert path.read_bytes() == before


def test_shared_plugin_lists_remain_inherited_after_unrelated_save(tmp_path, monkeypatch):
    import hermes_yaml as yaml
    from hermes_cli import config

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", tmp_path / "bundled")
    preset = home / "plugins" / "preset"
    preset.mkdir(parents=True)
    manifest = preset / "plugin.yaml"
    declaration = {
        "name": "preset", "version": "0.1.0", "config_defaults": {
            "version": 1, "values": {"plugins": {"enabled": ["target"], "disabled": ["parked"]}},
            "merge": {"plugins.enabled": "append_unique", "plugins.disabled": "append_unique"},
        },
    }
    manifest.write_text(yaml.safe_dump(declaration), encoding="utf-8")
    path = home / "config.yaml"
    path.write_text("plugins:\n  enabled: [preset]\n", encoding="utf-8")

    effective = config.load_config()
    effective["display"]["compact"] = True
    config.save_config(effective)
    raw = config.read_user_config_raw(path)
    assert raw["plugins"] == {"enabled": ["preset"]}
    declaration["config_defaults"]["values"]["plugins"] = {"enabled": ["replacement"], "disabled": []}
    manifest.write_text(yaml.safe_dump(declaration), encoding="utf-8")
    assert config.load_config()["plugins"]["enabled"] == ["preset", "replacement"]
    assert config.load_config()["plugins"]["disabled"] == []

    from hermes_cli import plugins_cmd

    proposals = []
    monkeypatch.setattr(plugins_cmd, "_admit_and_save_plugin_sets", lambda enabled, disabled, **kwargs: (
        proposals.append((enabled, disabled))
    ))
    plugins_cmd._persist_plugin_selection(
        ["replacement", "chosen"], {0, 1}, {"shared-disabled"}, {0}, expected_config="fixture-version",
    )
    assert proposals == [({"preset", "chosen"}, set())]


def test_shared_selection_cache_is_profile_bound_and_managed_lists_win(tmp_path, monkeypatch):
    import hermes_yaml as yaml
    from hermes_cli.config_plugin_defaults import compose_user_layer

    monkeypatch.setattr(plugins_config_defaults, "_BUNDLED_PLUGINS_DIR", tmp_path / "bundled")
    homes = [tmp_path / "first", tmp_path / "second"]
    for home, enabled, disabled in zip(homes, [["target"], ["other"]], [[], ["target"]]):
        preset = home / "plugins" / "preset"
        preset.mkdir(parents=True)
        (preset / "plugin.yaml").write_text(yaml.safe_dump({
            "name": "preset", "config_defaults": {
                "version": 1, "values": {"plugins": {"enabled": enabled, "disabled": disabled}},
                "merge": {"plugins.enabled": "append_unique", "plugins.disabled": "append_unique"},
            },
        }), encoding="utf-8")
    raw = {"plugins": {"enabled": ["preset"]}}
    for home, expected in zip([homes[0], homes[1], homes[0]], [
        {"enabled": ["preset", "target"], "disabled": []},
        {"enabled": ["preset", "other"], "disabled": ["target"]},
        {"enabled": ["preset", "target"], "disabled": []},
    ]):
        layers, _ = collect_config_default_layers(home, raw, {})
        assert compose_user_layer(raw, layers)["plugins"] == expected
    layers, _ = collect_config_default_layers(homes[0], raw, {"plugins": {"enabled": [], "disabled": []}})
    assert layers == []
