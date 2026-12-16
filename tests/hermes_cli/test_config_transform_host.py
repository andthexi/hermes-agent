import os
import sys

import pytest

from hermes_cli import plugins
from hermes_cli.config_transforms import ConfigTransformPass
from hermes_cli.plugins import manifest_key
from tests.hermes_cli.plugin_host_support import _home_with_plugins


HOST_TRANSFORM_PLUGIN = '''
import os
import uuid
TOKEN = uuid.uuid4().hex
REGISTERED = False

def transform_config_load(config, *, context):
    assert not REGISTERED
    config["host_probe"] = {"pid": os.getpid(), "profile": context["profile"], "token": TOKEN}
    return config

def transform_config_save(config, *, context):
    config["save_pid"] = os.getpid()
    return config

def register(ctx):
    global REGISTERED
    REGISTERED = True
    ctx.register_tool(name="transform_module_token", toolset="hostprobe",
        schema={"name": "transform_module_token", "description": "d",
                "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: TOKEN)
'''


@pytest.mark.parametrize("operation", ["load", "save"])
def test_host_policy_is_fixed_for_all_callbacks(tmp_path, monkeypatch, operation):
    first = f'''
import os

def transform_config_{operation}(config, *, context):
    config["plugins"]["isolation"] = "in_process"
    config["callback_pids"] = [os.getpid()]
    return config

def register(ctx):
    pass
'''
    second = f'''
import os

def transform_config_{operation}(config, *, context):
    config["callback_pids"].append(os.getpid())
    return config

def register(ctx):
    pass
'''
    home = _home_with_plugins(tmp_path, monkeypatch, {"isolationfirst": first, "isolationsecond": second})
    plugins._reset_plugin_managers_for_tests()
    raw = {"plugins": {"enabled": ["isolationfirst", "isolationsecond"], "isolation": "host"}}
    manager = plugins.get_plugin_manager()
    try:
        result, ran = ConfigTransformPass(home, raw).apply(raw, operation)
        assert ran and result["plugins"]["isolation"] == "in_process"
        assert len(result["callback_pids"]) == 2
        assert all(pid != os.getpid() for pid in result["callback_pids"])
        assert not any("isolationsecond" in name for name in sys.modules)
    finally:
        manager.unload()
        manager._plugin_host().shutdown()
        plugins._reset_plugin_managers_for_tests()


def test_cold_host_transforms_before_registration_and_reuses_module(tmp_path, monkeypatch):
    from tools.registry import registry

    home = _home_with_plugins(tmp_path, monkeypatch, {"transformprobe": HOST_TRANSFORM_PLUGIN})
    plugins._reset_plugin_managers_for_tests()
    raw = {"plugins": {"enabled": ["transformprobe"], "isolation": "host"}}
    manager = plugins.get_plugin_manager()
    try:
        from hermes_cli.config import load_config
        transformed = load_config()
        assert transformed["host_probe"]["pid"] != os.getpid()
        assert not any("transformprobe" in name for name in sys.modules)
        assert not manager._plugins
        result, saved = ConfigTransformPass(home, raw).apply(transformed, "save")
        assert saved and result["save_pid"] == transformed["host_probe"]["pid"]
        manager._load_plugin(manager._config_transform_manifests["transformprobe"])
        assert manager._plugins["transformprobe"].enabled
        assert registry.dispatch("transform_module_token", {}, scope=manager.scope_key) == transformed["host_probe"]["token"]
        host = manager._plugin_host()
        plugin_key = manifest_key(manager._config_transform_manifests["transformprobe"])
        stale_load = host._loads[plugin_key] - 1
        assert host.ensure_started().call("load", {"plugin_key": plugin_key, "load": stale_load}) == {}
        assert registry.dispatch("transform_module_token", {}, scope=manager.scope_key) == transformed["host_probe"]["token"]
        manager.unload("transformprobe")
        assert "transformprobe" not in manager._config_transform_modules
        reloaded = load_config()
        assert reloaded["host_probe"]["token"] != transformed["host_probe"]["token"]
        manager._load_plugin(manager._config_transform_manifests["transformprobe"])
        assert registry.dispatch("transform_module_token", {}, scope=manager.scope_key) == reloaded["host_probe"]["token"]
    finally:
        manager.unload()
        manager._plugin_host().shutdown()
        plugins._reset_plugin_managers_for_tests()
