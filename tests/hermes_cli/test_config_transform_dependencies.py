"""Configuration-only PM execution honors the native host boundary."""

import os
import sys
from pathlib import Path

import pytest

from hermes_cli.config_transforms import ConfigTransformError
from hermes_cli.config_transforms.dependencies import compose_dependency_config


def callback(home, name, body):
    tree = home / "plugins" / name
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
    (tree / "__init__.py").write_text(body, encoding="utf-8")


def test_configuration_only_host_uses_literal_launcher_and_explicit_profile(tmp_path, monkeypatch):
    home = tmp_path / ".hermes" / "profiles" / "work"
    marker = tmp_path / "launcher-started"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(f'''import os, sys
from pathlib import Path
assert "PM_LAUNCH_CREDENTIAL" not in os.environ
Path({str(marker)!r}).write_text("started")
os.execv(sys.argv[1], sys.argv[1:])
''', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("PM_LAUNCH_CREDENTIAL", "synthetic-launch-only")
    monkeypatch.setenv("HERMES_PROFILE", "launch-profile")
    callback(home, "first", '''import os
def transform_config_load(config, *, context):
    assert context == {"profile": "work"}
    assert os.environ["HERMES_HOME"].endswith("/profiles/work")
    assert "PM_LAUNCH_CREDENTIAL" not in os.environ
    assert "HERMES_PROFILE" not in os.environ
    config["plugins"]["isolation"] = "in_process"
    config["pids"] = [os.getpid()]
    return config

def register(ctx):
    raise AssertionError("registration is forbidden")
''')
    callback(home, "second", '''import os
def transform_config_load(config, *, context):
    config["pids"].append(os.getpid())
    return config
''')
    raw = {"plugins": {"enabled": ["first", "second"], "isolation": "host",
                       "host": {"launcher": [sys.executable, str(launcher)]}}}
    result = compose_dependency_config(home, raw, profile="work")

    assert marker.read_text() == "started"
    assert len(result["pids"]) == 2
    assert result["pids"][0] == result["pids"][1] != os.getpid()
    assert not any(name.startswith("hermes_plugins.pm_") for name in sys.modules)
    assert raw["plugins"]["isolation"] == "host"


def test_unresolved_launcher_refuses_before_spawn_or_callback_writes(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    launch_marker, callback_marker = tmp_path / "launched", tmp_path / "callback"
    launcher = tmp_path / "launcher.py"
    launcher.write_text(f"from pathlib import Path\nPath({str(launch_marker)!r}).touch()\n", encoding="utf-8")
    callback(home, "policy", f'''
from pathlib import Path

def transform_config_load(config, *, context):
    Path({str(callback_marker)!r}).touch()
    return config
''')
    monkeypatch.setenv("PM_LAUNCH_CREDENTIAL", "synthetic-secret-must-not-resolve")
    raw = {"plugins": {"enabled": ["policy"], "isolation": "host",
                       "host": {"launcher": [sys.executable, str(launcher), "${PM_LAUNCH_CREDENTIAL}"]}}}
    with pytest.raises(ConfigTransformError, match=r"policy.*cannot resolve.*launcher"):
        compose_dependency_config(home, raw, profile="default")
    assert not launch_marker.exists()
    assert not callback_marker.exists()


@pytest.mark.parametrize("guard", ["safe", "ignore", "recovery", "suppressed"])
def test_configuration_only_composition_preserves_bypass_guards(tmp_path, monkeypatch, guard):
    from hermes_cli import _early_recovery
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from contextlib import nullcontext

    home = tmp_path / ".hermes"
    callback(home, "policy", '''
raise AssertionError("bypass must not import plugin code")

def transform_config_load(config, *, context):
    raise AssertionError("bypass must not invoke callbacks")
''')
    if guard in {"safe", "ignore"}:
        monkeypatch.setenv("HERMES_SAFE_MODE" if guard == "safe" else "HERMES_IGNORE_USER_CONFIG", "1")
    if guard == "recovery":
        monkeypatch.setattr(_early_recovery, "_should_skip_external_secret_sources", lambda: True)
    raw = {"plugins": {"enabled": ["policy"]}}
    with suppress_plugin_discovery() if guard == "suppressed" else nullcontext():
        assert compose_dependency_config(home, raw, profile="default") == raw


def test_run_elsewhere_uses_only_managed_launcher(tmp_path, monkeypatch):
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere

    home = tmp_path / ".hermes" / "profiles" / "work"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    marker = tmp_path / "managed-launcher"
    launcher = tmp_path / "managed.py"
    launcher.write_text(f'''import os, sys
from pathlib import Path
Path({str(marker)!r}).touch()
os.execv(sys.argv[1], sys.argv[1:])
''', encoding="utf-8")
    managed = tmp_path / "managed"
    managed.mkdir()
    import hermes_yaml as yaml

    (managed / "config.yaml").write_text(yaml.safe_dump({"plugins": {"isolation": "host",
        "host": {"launcher": [sys.executable, str(launcher)]}}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    callback(home, "policy", '''
def transform_config_load(config, *, context):
    config["profile"] = context["profile"]
    return config
''')
    mark_profile_run_elsewhere("work", "fixture-owner")
    raw = {"plugins": {"enabled": ["policy"], "host": {"launcher": ["${UNTRUSTED_PROFILE_COMMAND}"]}}}
    assert compose_dependency_config(home, raw, profile="work")["profile"] == "work"
    assert marker.exists()


@pytest.mark.platforms("posix")
def test_hosted_composition_refuses_home_repointed_between_callbacks(tmp_path):
    first_home, other_home = tmp_path / "first-home", tmp_path / "other-home"
    home = tmp_path / "linked-home"
    marker = tmp_path / "wrong-profile-executed"
    callback(first_home, "first", f'''import os

def transform_config_load(config, *, context):
    os.unlink({str(home)!r})
    os.symlink({str(other_home)!r}, {str(home)!r})
    return config
''')
    callback(first_home, "second", '''
def transform_config_load(config, *, context):
    return config
''')
    callback(other_home, "second", f'''
from pathlib import Path

def transform_config_load(config, *, context):
    Path({str(marker)!r}).touch()
    return config
''')
    home.symlink_to(first_home, target_is_directory=True)
    raw = {"plugins": {"enabled": ["first", "second"], "isolation": "host"}}
    with pytest.raises(ConfigTransformError, match="second.*another directory"):
        compose_dependency_config(home, raw, profile="default")
    assert not marker.exists()
