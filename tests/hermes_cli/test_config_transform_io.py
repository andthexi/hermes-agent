import os
from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli import config, config_effective, plugins
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.config_transforms import ConfigTransformError
from tests.hermes_cli.test_config_transforms import make_plugin


@pytest.fixture
def io_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: bundled)
    plugins._reset_plugin_managers_for_tests()
    config._LOAD_CONFIG_CACHE.clear()
    config._RAW_CONFIG_CACHE.clear()
    config._LAST_EXPANDED_CONFIG_BY_PATH.clear()
    config_effective._EFFECTIVE_CACHE.clear()
    config_effective._LAST_GOOD_USER_RAW.clear()
    config_effective._RAW_RECOVERED.clear()
    yield home
    plugins._reset_plugin_managers_for_tests()
    config._LOAD_CONFIG_CACHE.clear()
    config._RAW_CONFIG_CACHE.clear()
    config._LAST_EXPANDED_CONFIG_BY_PATH.clear()
    config_effective._EFFECTIVE_CACHE.clear()
    config_effective._LAST_GOOD_USER_RAW.clear()
    config_effective._RAW_RECOVERED.clear()


def install_io_plugin(home, body):
    make_plugin(home, "io-probe", body + "\ndef register(ctx):\n    pass\n")
    path = home / "config.yaml"
    path.write_text("plugins:\n  enabled: [io-probe]\n")
    return path


def test_effective_full_and_root_reads_are_uncached_and_keep_disk_raw(io_home):
    home = io_home
    path = install_io_plugin(home, '''
from pathlib import Path

def transform_config_load(config, *, context):
    assert context == {"profile": "default"}
    config["probe"] = Path(__file__).with_name("value").read_text()
    return config
''')
    value = home / "plugins" / "io-probe" / "value"
    value.write_text("first")
    original = path.read_bytes()
    assert config.load_config()["probe"] == "first"
    value.write_text("second")
    effective = load_user_config_effective()
    assert effective["probe"] == "second" and "terminal" not in effective
    assert config.load_config_readonly()["probe"] == "second"
    from hermes_cli.config_effective import load_root_config
    assert load_root_config()["probe"] == "second"
    assert "terminal" in config.load_config()
    assert path.read_bytes() == original
    assert config.read_raw_config() == {"plugins": {"enabled": ["io-probe"]}}


def test_save_transform_precedes_native_strip_merge_and_preservation(io_home):
    path = install_io_plugin(io_home, '''
def transform_config_save(config, *, context):
    config["probe"] = "saved"
    config.setdefault("display", {})["skin"] = "default"
    config.pop("removed", None)
    return config
''')
    config.save_config({"plugins": {"enabled": ["io-probe"]}, "removed": True})
    raw = yaml.safe_load(path.read_text())
    assert raw["probe"] == "saved" and "removed" not in raw
    assert "display" not in raw
    config.save_config({"plugins": {"enabled": ["io-probe"]}, "removed": True}, strip_defaults=False)
    raw = yaml.safe_load(path.read_text())
    assert raw["display"]["skin"] == "default"
    config.save_config({"plugins": {"enabled": ["io-probe"]}, "removed": True}, preserve_keys={("display", "skin")})
    assert yaml.safe_load(path.read_text())["display"]["skin"] == "default"
    path.write_text("plugins:\n  enabled: [io-probe]\nremoved: true\n")
    config.save_config({"probe": "incoming"}, merge_existing=True)
    raw = yaml.safe_load(path.read_text())
    assert raw["removed"] is True and raw["probe"] == "saved"


def test_transform_failure_is_not_yaml_fallback_or_partial_write(io_home):
    path = install_io_plugin(io_home, '''
def transform_config_load(config, *, context):
    raise ValueError("load failure")

def transform_config_save(config, *, context):
    config["partial"] = True
    raise SystemExit("save failure")
''')
    before = path.read_bytes()
    with pytest.raises(ConfigTransformError, match="io-probe.*load"):
        config.load_config()
    with pytest.raises(ConfigTransformError, match="io-probe.*load"):
        load_user_config_effective()
    with pytest.raises(ConfigTransformError, match="io-probe.*save"):
        config.save_config({"data": True})
    assert path.read_bytes() == before
    assert str(path) not in config._LOAD_CONFIG_CACHE


def test_raw_keyed_writers_bypass_save_callback(io_home):
    path = install_io_plugin(io_home, '''
def transform_config_save(config, *, context):
    raise AssertionError("raw writes must not transform")
''')
    from hermes_cli.config_backend import write_config_keys
    write_config_keys(path, {"probe": "raw"})
    config._write_user_config(path, {"plugins": {"enabled": ["io-probe"]}, "probe": "document"})
    assert config.read_raw_config()["probe"] == "document"


def test_early_secret_source_bootstrap_uses_transformed_settings(io_home, monkeypatch):
    home = io_home
    marker = home / "source-ran"
    path = install_io_plugin(home, f'''
def transform_config_load(config, *, context):
    config["secrets"] = {{"command": {{"enabled": True,
        "command": "printf 'HERMES_TRANSFORM_SYNTHETIC=value\\n'; touch {marker}",
        "override_existing": False}}}}
    return config
''')
    from hermes_cli import env_loader
    monkeypatch.delenv("HERMES_TRANSFORM_SYNTHETIC", raising=False)
    env_loader.reset_secret_source_cache(home)
    before = path.read_bytes()
    assert config.load_config()["secrets"]["command"]["enabled"]
    assert not marker.exists()
    env_loader.load_hermes_dotenv(hermes_home=home)
    assert marker.exists() and os.environ["HERMES_TRANSFORM_SYNTHETIC"] == "value"
    assert path.read_bytes() == before


@pytest.mark.parametrize("reader", [config.load_config, load_user_config_effective])
@pytest.mark.parametrize("fresh", [False, True])
def test_last_good_recovery_reapplies_transforms_without_caching(io_home, reader, fresh):
    from hermes_cli.config_read_errors import FailedConfigRead

    path = install_io_plugin(io_home, '''
from pathlib import Path

def transform_config_load(config, *, context):
    config["probe"] = Path(__file__).with_name("value").read_text()
    config.setdefault("trace", []).append("once")
    return dict(config)
''')
    value = io_home / "plugins" / "io-probe" / "value"
    value.write_text("first")
    assert reader()["probe"] == "first"
    if fresh:
        plugins._reset_plugin_managers_for_tests()
        config._LOAD_CONFIG_CACHE.clear()
        config._RAW_CONFIG_CACHE.clear()
        config._LAST_EXPANDED_CONFIG_BY_PATH.clear()
        config_effective._EFFECTIVE_CACHE.clear()
        config_effective._LAST_GOOD_USER_RAW.clear()
    path.write_text("plugins:\n  enabled: [io-probe\n")
    for expected in ["second", "third"]:
        value.write_text(expected)
        recovered = reader()
        assert recovered["probe"] == expected and recovered["trace"] == ["once"]
        assert isinstance(recovered, FailedConfigRead)
        assert str(path) not in config._LOAD_CONFIG_CACHE
        assert str(path) not in config_effective._EFFECTIVE_CACHE
    path.write_text("plugins:\n  enabled: [io-probe]\n")
    with pytest.raises(RuntimeError, match="formatting error"):
        config.save_config(recovered)


@pytest.mark.parametrize("reader", [config.load_config, load_user_config_effective])
def test_last_good_transform_failure_never_returns_cached_output(io_home, reader):
    path = install_io_plugin(io_home, '''
from pathlib import Path

def transform_config_load(config, *, context):
    if Path(__file__).with_name("fail").exists():
        raise ValueError("recovered transform failed")
    return config
''')
    reader()
    path.write_text("plugins:\n  enabled: [io-probe\n")
    (io_home / "plugins" / "io-probe" / "fail").touch()
    with pytest.raises(ConfigTransformError, match="io-probe.*load"):
        reader()
    assert str(path) not in config._LOAD_CONFIG_CACHE
    assert str(path) not in config_effective._EFFECTIVE_CACHE


def test_recovery_after_save_uses_new_raw_values(io_home):
    path = install_io_plugin(io_home, '''
def transform_config_load(config, *, context):
    config.setdefault("trace", []).append("once")
    return config
''')
    config.load_config()
    config.save_config({"plugins": {"enabled": ["io-probe"]}, "saved_value": "new"})
    path.write_text("plugins:\n  enabled: [io-probe\n")
    recovered = config.load_config()
    assert recovered["saved_value"] == "new" and recovered["trace"] == ["once"]


def test_empty_input_marker_survives_save_transform_replacement(io_home):
    from hermes_cli.config_read_errors import EmptyConfigRead
    from hermes_cli.config_backend import ConfigWriteError

    path = install_io_plugin(io_home, '''
def transform_config_save(config, *, context):
    return {"replacement": True}
''')
    source = EmptyConfigRead({"replacement": True})
    before = path.read_bytes()
    with pytest.raises(ConfigWriteError, match="empty when these settings were loaded"):
        config.save_config(source)
    assert path.read_bytes() == before


def test_routed_secret_hydration_propagates_transform_failure(io_home):
    from hermes_cli import env_loader

    install_io_plugin(io_home, '''
def transform_config_load(config, *, context):
    raise ValueError("routed transform failed")
''')
    env_loader.reset_secret_source_cache(io_home)
    with pytest.raises(ConfigTransformError, match="io-probe.*load"):
        env_loader.hydrate_profile_secret_sources(io_home)


@pytest.mark.parametrize("mode", ["launch", "routed"])
def test_successful_secret_hydration_refreshes_changed_transform_output(io_home, monkeypatch, mode):
    from hermes_cli import env_loader

    name = "HERMES_REPAIR_SYNTHETIC"
    monkeypatch.delenv(name, raising=False)
    path = install_io_plugin(io_home, f'''
from pathlib import Path

def transform_config_load(config, *, context):
    value = Path(__file__).with_name("secret-value").read_text()
    config["secrets"] = {{"command": {{"enabled": True,
        "command": "printf '{name}=" + value + "\\\\n'", "override_existing": True}}}} if value else {{}}
    return config
''')
    value = io_home / "plugins" / "io-probe" / "secret-value"
    env_loader.reset_secret_source_cache(io_home)

    def hydrate():
        if mode == "routed":
            return env_loader.hydrate_profile_secret_sources(io_home)
        env_loader._apply_external_secret_sources(io_home)
        return env_loader.get_secret_source_values(io_home)

    for expected in ["first", "second"]:
        value.write_text(expected)
        assert hydrate()[name] == expected
        assert hydrate()[name] == expected
    path.write_text("{}\n")
    assert hydrate() == {} and env_loader.get_secret_source_values(io_home) == {}
    path.write_text("plugins:\n  enabled: [io-probe]\n")
    value.write_text("third")
    assert hydrate()[name] == "third"
    value.write_text("")
    assert hydrate() == {} and env_loader.get_secret_source_values(io_home) == {}
    if mode == "launch":
        assert name not in os.environ
    assert yaml.safe_load(path.read_text()) == {"plugins": {"enabled": ["io-probe"]}}


@pytest.mark.parametrize("mode", ["launch", "routed"])
def test_secret_snapshot_survives_malformed_yaml_and_valid_removal_revokes(io_home, monkeypatch, mode):
    from hermes_cli import env_loader
    from hermes_cli.config_read_errors import FailedConfigRead

    name = "HERMES_LKG_REPAIR_SYNTHETIC"
    monkeypatch.delenv(name, raising=False)
    home = io_home if mode == "launch" else io_home / "profiles" / "secondary"
    home.mkdir(parents=True, exist_ok=True)
    path = install_io_plugin(home, f'''
def transform_config_load(config, *, context):
    config["secrets"] = {{"command": {{"enabled": True,
        "command": "printf '{name}=retained\\\\n'", "override_existing": True}}}}
    return config
''')
    env_loader.reset_secret_source_cache(home)

    def hydrate():
        if mode == "routed":
            return env_loader.hydrate_profile_secret_sources(home)
        env_loader._apply_external_secret_sources(home)
        return env_loader.get_secret_source_values(home)

    assert hydrate()[name] == "retained"
    path.write_text("plugins:\n  enabled: [io-probe\n")
    for _ in range(2):
        recovered = env_loader._load_secrets_config(home)
        assert isinstance(recovered, FailedConfigRead) and recovered["command"]["enabled"]
        assert hydrate()[name] == "retained"
        if mode == "launch":
            assert os.environ[name] == "retained"
    env_loader.reset_secret_source_cache(home)
    assert hydrate()[name] == "retained"
    path.write_text("{}\n")
    assert hydrate() == {} and env_loader.get_secret_source_values(home) == {}
    if mode == "launch":
        assert name not in os.environ


def test_transformed_skill_external_dirs_reach_native_reader(io_home):
    from agent.skill_utils import get_external_skills_dirs

    external = io_home / "external"
    external.mkdir()
    install_io_plugin(io_home, f'''
def transform_config_load(config, *, context):
    config["skills"] = {{"external_dirs": [{str(external)!r}]}}
    return config
''')
    assert get_external_skills_dirs() == [external]
    assert "skills" not in config.read_raw_config()


def test_explicit_store_transforms_keep_profile_scope_and_readonly_backup_policy(io_home):
    from hermes_cli.config_store import ConfigLayer, ConfigStore

    home = io_home / "profiles" / "secondary"
    home.mkdir(parents=True)
    path = install_io_plugin(home, '''
def transform_config_load(config, *, context):
    assert context == {"profile": "secondary"}
    config["model"] = {"default": "transformed-secondary"}
    return config
''')
    original = path.read_bytes()
    store = ConfigStore.for_home(home)
    for layer in (ConfigLayer.MERGED, ConfigLayer.EFFECTIVE):
        assert store.read(layer, backup=False)["model"]["default"] == "transformed-secondary"
    assert str(path) not in config._LOAD_CONFIG_CACHE
    assert str(path) not in config_effective._EFFECTIVE_CACHE
    assert not (home / "backups").exists()
    assert store.read(ConfigLayer.RAW) == {"plugins": {"enabled": ["io-probe"]}}
    assert path.read_bytes() == original


def test_store_strict_recovery_transforms_last_good_without_cache_or_save(io_home):
    from hermes_cli.config_read_errors import FailedConfigRead
    from hermes_cli.config_store import ConfigLayer, ConfigStore, OnReadError

    path = install_io_plugin(io_home, '''
def transform_config_load(config, *, context):
    config["probe"] = "retained"
    return config
''')
    store = ConfigStore.active()
    assert store.read(ConfigLayer.MERGED)["probe"] == "retained"
    path.write_text("plugins:\n  enabled: [io-probe\n")
    for layer in (ConfigLayer.MERGED, ConfigLayer.EFFECTIVE):
        with pytest.raises(Exception):
            store.read(layer, on_error=OnReadError.RAISE)
        recovered = store.read(layer)
        assert isinstance(recovered, FailedConfigRead)
        assert recovered["probe"] == "retained"
        with pytest.raises(Exception):
            config.save_config(recovered)
    assert str(path) not in config._LOAD_CONFIG_CACHE
    assert str(path) not in config_effective._EFFECTIVE_CACHE


def test_early_secret_expansion_uses_target_profile_not_launch_values(io_home, monkeypatch):
    from hermes_cli import env_loader

    home = io_home / "profiles" / "secondary"
    home.mkdir(parents=True)
    (home / ".env").write_text("SECRET_CONFIG_COMMAND=secondary-command\n")
    install_io_plugin(home, '''
def transform_config_load(config, *, context):
    config["secrets"] = {"command": {"enabled": True, "command": "${SECRET_CONFIG_COMMAND}"}}
    return config
''')
    monkeypatch.setenv("SECRET_CONFIG_COMMAND", "launch-command")
    assert env_loader._load_secrets_config(home)["command"]["command"] == "secondary-command"


def test_cold_secret_scope_reuses_transformed_bootstrap(io_home, monkeypatch):
    from contextlib import nullcontext
    from hermes_cli import env_loader
    from tui_gateway import launch_profile_policy

    home = io_home / "profiles" / "secondary"
    home.mkdir(parents=True)
    install_io_plugin(home, '''
def transform_config_load(config, *, context):
    config["secrets"] = {"command": {"enabled": True, "command": "fixture-command"}}
    return config
''')
    calls = []

    def build_scope(target):
        calls.append(target)
        # The real scope builder may hydrate this home's sources while constructing its mapping.
        assert len(calls) == 1, "secret bootstrap recursively rebuilt its own scope"
        assert env_loader._load_secrets_config(target)["command"]["command"] == "fixture-command"
        return {}

    monkeypatch.setattr(launch_profile_policy, "owner_secret_scope", build_scope)
    monkeypatch.setattr("agent.runtime_scope.bind_state", lambda *args, **kwargs: nullcontext())
    assert env_loader._load_secrets_config(home)["command"]["command"] == "fixture-command"
    assert calls == [home]
    assert "secrets" not in config.read_raw_config()


def test_early_secret_settings_apply_native_expansion_and_managed_policy(io_home, monkeypatch):
    from hermes_cli import env_loader, managed_scope

    install_io_plugin(io_home, '''
def transform_config_load(config, *, context):
    config["secrets"] = {"command": {"enabled": True, "command": "${TRANSFORM_COMMAND}"}}
    return config
''')
    monkeypatch.setenv("TRANSFORM_COMMAND", "printf expanded")
    assert env_loader._load_secrets_config(io_home)["command"]["command"] == "printf expanded"
    managed = io_home / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("secrets:\n  command:\n    enabled: false\n    command: managed-command\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    actual = env_loader._load_secrets_config(io_home)
    assert actual["command"] == {"enabled": False, "command": "managed-command"}
    (io_home / "config.yaml").unlink()
    assert env_loader._load_secrets_config(io_home)["command"] == actual["command"]


def test_safe_mode_skips_early_transform_import(io_home, monkeypatch):
    make_plugin(io_home, "bad", 'raise AssertionError("safe mode must not import")\n')
    (io_home / "config.yaml").write_text("plugins:\n  enabled: [bad]\n")
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    assert config.load_config()["plugins"]["enabled"] == ["bad"]
    assert load_user_config_effective()["plugins"]["enabled"] == ["bad"]
