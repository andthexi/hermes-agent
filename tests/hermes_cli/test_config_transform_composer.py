"""Public shared composition contracts, independent of native profile bootstrap."""

import inspect
import json
import subprocess
import sys
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from hermes_cli.config_transforms import ConfigTransformError, compose_config
from hermes_cli.plugin_identity import plugin_listed


@dataclass(frozen=True)
class CallbackAdapter:
    plugin: str
    callback: Callable[..., Any] | None
    identity: frozenset[str]

    def eligible(self, selection: Mapping[str, Any]) -> bool:
        section = selection.get("plugins", {})
        return (plugin_listed(self.identity, section.get("enabled"))
                and not plugin_listed(self.identity, section.get("disabled")))

    def invoke(self, config, selection, *, context, operation):
        if self.callback is None:
            return config, False
        return self.callback(config, context=context), True


def test_compose_config_detaches_inputs_replacements_and_profile_context():
    raw = {"plugins": {"enabled": ["first", "second"]}, "nested": {"values": ["raw"]}}
    context = {"profile": "secondary"}
    replacement = {"nested": {"values": ["external"]}}

    def first(config, *, context):
        assert context == {"profile": "secondary"}
        config["nested"]["values"].append("first")
        context["profile"] = "must-not-leak"
        return config

    def second(config, *, context):
        assert context == {"profile": "secondary"}
        assert config["nested"]["values"] == ["raw", "first"]
        return replacement

    result, applied = compose_config(raw, [
        CallbackAdapter("first", first, frozenset({"first"})),
        CallbackAdapter("second", second, frozenset({"second"})),
    ], context=context)
    assert applied and result == replacement
    result["nested"]["values"].append("effective-only")
    assert replacement == {"nested": {"values": ["external"]}}
    assert raw == {"plugins": {"enabled": ["first", "second"]}, "nested": {"values": ["raw"]}}
    assert context == {"profile": "secondary"}


def test_compose_config_freezes_order_and_roster_with_forward_only_disabled_rules():
    raw = {"plugins": {"enabled": ["first-alias", "second", "third"], "disabled": ["second"]}}
    adapters = []

    def forbidden(config, *, context):
        raise AssertionError("disabled or newly inherited candidate must not run")

    def first(config, *, context):
        config["trace"] = ["z-first"]
        config["plugins"]["disabled"] = []
        config["plugins"]["enabled"].append("inherited")
        adapters.append(CallbackAdapter("inherited", forbidden, frozenset({"inherited"})))
        return config

    def second(config, *, context):
        config["trace"].append("a-second")
        config["plugins"]["disabled"] = ["first-alias", "third"]
        return config

    adapters.extend([
        CallbackAdapter("z-first", first, frozenset({"z-first", "first-alias"})),
        CallbackAdapter("a-second", second, frozenset({"a-second", "second"})),
        CallbackAdapter("third", forbidden, frozenset({"third"})),
    ])
    result, applied = compose_config(raw, adapters, context={"profile": "secondary"})
    assert applied and result["trace"] == ["z-first", "a-second"]
    assert result["plugins"]["enabled"] == ["first-alias", "second", "third", "inherited"]
    assert result["plugins"]["disabled"] == ["first-alias", "third"]
    assert raw["plugins"]["disabled"] == ["second"]


@pytest.mark.parametrize("invalid", [None, 42, [], "coroutine"])
def test_compose_config_rejects_invalid_sync_results_without_partial_output(invalid):
    raw = {"plugins": {"enabled": ["bad", "pending"]}, "nested": []}

    async def asynchronous():
        return {}

    returned = asynchronous() if invalid == "coroutine" else invalid

    def bad(config, *, context):
        config["nested"].append("partial")
        return returned

    def pending(config, *, context):
        raise AssertionError("composition must abort before pending callbacks")

    with pytest.raises(ConfigTransformError, match="bad.*load.*synchronously return a config dict") as failure:
        compose_config(raw, [
            CallbackAdapter("bad", bad, frozenset({"bad"})),
            CallbackAdapter("pending", pending, frozenset({"pending"})),
        ], context={"profile": "secondary"})
    assert failure.value.plugin == "bad" and failure.value.operation == "load"
    assert isinstance(failure.value.__cause__, TypeError)
    assert raw == {"plugins": {"enabled": ["bad", "pending"]}, "nested": []}
    if inspect.iscoroutine(returned):
        assert inspect.getcoroutinestate(returned) == inspect.CORO_CLOSED


def test_compose_config_attributes_callback_system_exit_and_keeps_raw_input():
    raw = {"plugins": {"enabled": ["broken"]}}

    def broken(config, *, context):
        config["partial"] = True
        raise SystemExit("callback rejected policy")

    with pytest.raises(ConfigTransformError, match="broken.*save.*callback rejected policy") as failure:
        compose_config(raw, [CallbackAdapter("broken", broken, frozenset({"broken"}))],
                       context={"profile": "secondary"}, operation="save")
    assert isinstance(failure.value.__cause__, SystemExit)
    assert raw == {"plugins": {"enabled": ["broken"]}}


def test_compose_config_retains_missing_callback_status_and_explicit_save_selection():
    incoming = {"plugins": {"enabled": ["new"], "disabled": ["old"]}}
    raw = {"plugins": {"enabled": ["old"]}}
    absent = CallbackAdapter("old", None, frozenset({"old"}))
    result, applied = compose_config(incoming, [absent], context={"profile": "secondary"},
                                    operation="save", selection=raw)
    assert not applied and result == incoming and result is not incoming

    def save(config, *, context):
        config["saved_by"] = "old"
        return config

    result, applied = compose_config(incoming, [CallbackAdapter("old", save, frozenset({"old"}))],
                                    context={"profile": "secondary"}, operation="save", selection=raw)
    assert applied and result["saved_by"] == "old"
    assert raw == {"plugins": {"enabled": ["old"]}}
    assert incoming == {"plugins": {"enabled": ["new"], "disabled": ["old"]}}


def test_compose_config_runs_real_callback_in_stdlib_only_python_without_env_or_registration(tmp_path):
    home = tmp_path / "home"
    profile = home / ".hermes" / "profiles" / "secondary"
    plugin = profile / "plugins" / "shared"
    plugin.mkdir(parents=True)
    (profile / ".env").write_text("COMPOSER_SYNTHETIC_SECRET=must-not-load\n")
    (plugin / "__init__.py").write_text('''
import os
from pathlib import Path

def transform_config_load(config, *, context):
    assert "COMPOSER_SYNTHETIC_SECRET" not in os.environ
    config["profile"] = context["profile"]
    config["plugins"]["enabled"].append("inherited")
    return config

def register(ctx):
    Path(__file__).with_name("registered").touch()
''')
    script = textwrap.dedent('''
        import importlib.abc
        import json
        import os
        import runpy
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        class BootstrapForbidden(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                blocked = ("dotenv", "pydantic", "jiter", "agent", "hermes_cli.plugins",
                           "hermes_cli.env_loader", "hermes_cli.profiles")
                if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
                    raise AssertionError("unexpected bootstrap import: " + fullname)
                return None

        def audit(event, args):
            if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                if Path(os.fsdecode(args[0])).name == ".env":
                    raise AssertionError("composition must not access profile .env")

        sys.meta_path.insert(0, BootstrapForbidden())
        sys.addaudithook(audit)
        sys.path.insert(0, sys.argv[1])
        from hermes_cli.config_transforms import compose_config
        module = runpy.run_path(sys.argv[2])

        def invoke(config, selection, *, context, operation):
            return module["transform_config_" + operation](config, context=context), True

        adapter = SimpleNamespace(plugin="shared", eligible=lambda selection: True, invoke=invoke)
        raw = {"plugins": {"enabled": ["shared"]}}
        result, applied = compose_config(raw, [adapter], context={"profile": "secondary"})
        assert applied and result["profile"] == "secondary"
        assert result["plugins"]["enabled"] == ["shared", "inherited"]
        assert raw == {"plugins": {"enabled": ["shared"]}}
        assert not Path(sys.argv[2]).with_name("registered").exists()
        print(json.dumps(result))
    ''')
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", script, str(Path(__file__).resolve().parents[2]),
         str(plugin / "__init__.py")],
        env={"HOME": str(home), "HERMES_HOME": str(home / ".hermes" / "profiles" / "launch"),
             "HERMES_DISABLE_LAZY_INSTALLS": "1", "UV_OFFLINE": "1", "UV_PYTHON_DOWNLOADS": "never"},
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert json.loads(child.stdout) == {"plugins": {"enabled": ["shared", "inherited"]}, "profile": "secondary"}
    assert not (plugin / "registered").exists()
