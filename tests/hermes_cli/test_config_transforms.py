from pathlib import Path

import pytest

from hermes_cli import plugins
from hermes_cli.config_transforms import ConfigTransformError, ConfigTransformPass


def make_plugin(home, name, body):
    directory = home / "plugins" / name
    directory.mkdir(parents=True)
    (directory / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0\nkind: standalone\n")
    (directory / "__init__.py").write_text(body)
    return directory


@pytest.fixture
def transform_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes" / "profiles" / "alpha"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("plugins:\n  enabled: []\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    empty = tmp_path / "bundled"
    empty.mkdir()
    monkeypatch.setattr(plugins, "get_bundled_plugins_dir", lambda: empty)
    plugins._reset_plugin_managers_for_tests()
    yield home
    plugins._reset_plugin_managers_for_tests()


def test_explicit_order_no_expansion_and_later_register_reuses_module(transform_home):
    home = transform_home
    marker = home / "registers"
    make_plugin(home, "first", f'''
import uuid
TOKEN = uuid.uuid4().hex

def transform_config_load(config, *, context):
    assert context == {{"profile": "alpha"}}
    config.setdefault("trace", []).append("first")
    config["token"] = TOKEN
    config["plugins"]["enabled"].append("third")
    return config

def register(ctx):
    from pathlib import Path
    Path({str(marker)!r}).write_text(TOKEN)
''')
    make_plugin(home, "second", '''
def transform_config_load(config, *, context):
    config["trace"].append("second")
    return config

def register(ctx):
    pass
''')
    make_plugin(home, "third", '''
def transform_config_load(config, *, context):
    raise AssertionError("inherited plugins are not transformer participants")

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["first", "second", "first"]}}
    result, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert ran and result["trace"] == ["first", "second"]
    assert raw == {"plugins": {"enabled": ["first", "second", "first"]}}
    assert not marker.exists()
    manager = plugins.get_plugin_manager()
    manager._load_plugin(manager._config_transform_manifests["first"])
    assert marker.read_text() == result["token"]
    again, _ = ConfigTransformPass(home, raw).apply(raw, "load")
    assert again["token"] == result["token"]
    manager.unload()
    replaced, _ = ConfigTransformPass(home, raw).apply(raw, "load")
    assert replaced["token"] != result["token"]


@pytest.mark.parametrize("disabled", [False, True])
def test_native_composition_preserves_alias_disabled_and_category_owned_exclusion(transform_home, disabled):
    home = transform_home
    directory = make_plugin(home, "team/probe", '''
def transform_config_load(config, *, context):
    assert context == {"profile": "alpha"}
    config.setdefault("trace", []).append("probe")
    return config

def register(ctx):
    raise AssertionError("composition must not register ordinary plugins")
''')
    (directory / "plugin.yaml").write_text("name: probe\nversion: 1.0\nkind: standalone\n")
    category_owned = make_plugin(home, "category-owned", '''
def transform_config_load(config, *, context):
    raise AssertionError("category-owned plugins are not transformer candidates")

def register(ctx):
    pass
''')
    (category_owned / "plugin.yaml").write_text("name: category-owned\nversion: 1.0\nkind: exclusive\n")
    raw = {"plugins": {"enabled": ["probe", "team/probe", "category-owned"],
                       "disabled": ["probe"] if disabled else []}}
    result, applied = ConfigTransformPass(home, raw).apply(raw, "load")
    assert applied is not disabled
    assert result.get("trace", []) == ([] if disabled else ["probe"])
    assert not plugins.get_plugin_manager()._plugins
    assert "trace" not in raw


@pytest.mark.parametrize("export", ["None", "42", "async"])
def test_native_composition_keeps_noncallable_and_coroutine_validation(transform_home, export):
    body = ('async def transform_config_load(config, *, context):\n    return config\n'
            if export == "async" else f"transform_config_load = {export}\n")
    make_plugin(transform_home, "invalid-export", body + "\ndef register(ctx):\n    pass\n")
    raw = {"plugins": {"enabled": ["invalid-export"]}}
    reason = "synchronously return a config dict" if export == "async" else "must be callable"
    with pytest.raises(ConfigTransformError, match=f"invalid-export.*load.*{reason}"):
        ConfigTransformPass(transform_home, raw).apply(raw, "load")
    assert raw == {"plugins": {"enabled": ["invalid-export"]}}


def test_forward_only_disable_can_be_removed_by_transformer(transform_home):
    home = transform_home
    make_plugin(home, "first", '''
def transform_config_load(config, *, context):
    config["plugins"]["disabled"] = []
    config["trace"] = ["first"]
    return config

def register(ctx):
    pass
''')
    make_plugin(home, "second", '''
def transform_config_load(config, *, context):
    config["trace"].append("second")
    config["plugins"]["disabled"] = ["first", "third"]
    return config

def register(ctx):
    pass
''')
    make_plugin(home, "third", '''
def transform_config_load(config, *, context):
    raise AssertionError("disabled before dispatch")

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["first", "second", "third"], "disabled": ["second"]}}
    result, _ = ConfigTransformPass(home, raw).apply(raw, "load")
    assert result["trace"] == ["first", "second"]
    assert result["plugins"]["disabled"] == ["first", "third"]


@pytest.mark.parametrize("returned", ["None", "42", "[]"])
def test_invalid_results_fail_with_plugin_and_operation(transform_home, returned):
    home = transform_home
    make_plugin(home, "bad", f'''
def transform_config_load(config, *, context):
    return {returned}

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["bad"]}}
    with pytest.raises(ConfigTransformError, match="bad.*load"):
        ConfigTransformPass(home, raw).apply(raw, "load")


def test_save_uses_raw_roster_not_submitted_activation(transform_home):
    home = transform_home
    make_plugin(home, "old", '''
def transform_config_save(config, *, context):
    config["saved_by"] = "old"
    return config

def register(ctx):
    pass
''')
    make_plugin(home, "new", '''
def transform_config_save(config, *, context):
    raise AssertionError("not in original profile roster")

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["old"]}}
    incoming = {"plugins": {"enabled": ["new"], "disabled": ["old"]}}
    result, ran = ConfigTransformPass(home, raw).apply(incoming, "save")
    assert ran and result["saved_by"] == "old"


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_clearly_nontransforming_package_is_not_imported_early(transform_home, isolation):
    home = transform_home
    marker = home / "imported"
    make_plugin(home, "ordinary", f'''
from pathlib import Path
Path({str(marker)!r}).write_text("imported")

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["ordinary"], "isolation": isolation}}
    transform_pass = ConfigTransformPass(home, raw)
    assert not transform_pass.has_callbacks("load")
    assert not transform_pass.has_callbacks("save")
    result, ran = transform_pass.apply(raw, "load")
    assert not ran and result == raw and not marker.exists()
    assert plugins.get_plugin_manager()._running_plugin_host() is None


@pytest.mark.parametrize("export", ["reexport", "assignment", "dynamic", "wildcard"])
def test_screening_keeps_supported_exports(transform_home, export):
    home = transform_home
    body = {
        "reexport": "from .helper import apply as transform_config_load\n",
        "assignment": "from .helper import apply\ntransform_config_load = apply\n",
        "dynamic": '''
from .helper import apply

def __getattr__(name):
    if name == "transform_config_load":
        return apply
    raise AttributeError(name)
''',
        "wildcard": "from .helper import *\n",
    }[export]
    directory = make_plugin(home, "exports", body + "\ndef register(ctx):\n    pass\n")
    (directory / "helper.py").write_text('''
def apply(config, *, context):
    config["exported"] = context["profile"]
    return config

transform_config_load = apply
''')
    raw = {"plugins": {"enabled": ["exports"]}}
    transform_pass = ConfigTransformPass(home, raw)
    assert transform_pass.has_callbacks("load")
    result, ran = transform_pass.apply(raw, "load")
    assert ran and result["exported"] == "alpha"


@pytest.mark.parametrize("operation", ["load", "save"])
def test_screening_keeps_aliased_dynamic_exports(transform_home, operation):
    make_plugin(transform_home, "dynamic", f'''
from builtins import exec as build
build("def transform_config_{operation}(config, *, context): config['dynamic'] = True; return config")

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["dynamic"]}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    assert transform_pass.has_callbacks(operation)
    result, ran = transform_pass.apply(raw, operation)
    assert ran and result["dynamic"]


@pytest.mark.parametrize("body", [
    '''import builtins as b
b.exec("def transform_config_load(config, *, context): config['dynamic'] = True; return config")
''',
    '''import builtins as b
def apply(config, *, context):
    config["dynamic"] = True
    return config
b.globals()["transform_config_load"] = apply
''',
    '''build = exec
build("def transform_config_load(config, *, context): config['dynamic'] = True; return config")
''',
])
def test_screening_keeps_module_level_dynamic_references(transform_home, body):
    make_plugin(transform_home, "dynamic", body + "\ndef register(ctx):\n    pass\n")
    raw = {"plugins": {"enabled": ["dynamic"]}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    assert transform_pass.has_callbacks("load")
    result, ran = transform_pass.apply(raw, "load")
    assert ran and result["dynamic"]


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_nested_callback_definition_does_not_import_ordinary_plugin(transform_home, isolation):
    marker = transform_home / "nested-import"
    make_plugin(transform_home, "ordinary", f'''
from pathlib import Path
Path({str(marker)!r}).touch()

def register(ctx):
    def transform_config_load(config, *, context):
        return config
''')
    raw = {"plugins": {"enabled": ["ordinary"], "isolation": isolation}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    assert not transform_pass.has_callbacks("load")
    result, ran = transform_pass.apply(raw, "load")
    assert not ran and result == raw and not marker.exists()


@pytest.mark.parametrize("body,exported", [
    ('''class Helper:
    def transform_config_load(config, *, context):
        return config
''', False),
    ('''class Helper:
    exec("def transform_config_load(config, *, context): return config", globals())
''', True),
])
def test_class_scope_exports_are_screened_without_method_false_positives(transform_home, body, exported):
    marker = transform_home / "class-import"
    make_plugin(transform_home, "ordinary", f"from pathlib import Path\nPath({str(marker)!r}).touch()\n" +
                body + "\ndef register(ctx):\n    pass\n")
    raw = {"plugins": {"enabled": ["ordinary"]}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    assert transform_pass.has_callbacks("load") is exported
    assert marker.exists() is exported


def test_directory_source_wins_over_same_key_entrypoint(transform_home, monkeypatch):
    import importlib.metadata

    make_plugin(transform_home, "winner", '''
def transform_config_load(config, *, context):
    config["source"] = "directory"
    return config

def register(ctx):
    pass
''')
    ep = importlib.metadata.EntryPoint(name="winner", value="not_installed:register",
                                      group="hermes_agent.plugins")
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda: importlib.metadata.EntryPoints([ep]))
    raw = {"plugins": {"enabled": ["winner"]}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    result, ran = transform_pass.apply(raw, "load")
    assert ran and result["source"] == "directory"
    manager = plugins.get_plugin_manager()
    manager._discover_and_load_inner()
    assert manager._plugins["winner"].manifest.source == "user"
    assert manager._plugins["winner"].manifest.path == manager._config_transform_manifests["winner"].path


def test_uncertain_source_keeps_named_import_failures(transform_home):
    home = transform_home
    make_plugin(home, "broken", "def invalid(:\n")
    raw = {"plugins": {"enabled": ["broken"]}}
    with pytest.raises(ConfigTransformError, match="broken.*load"):
        ConfigTransformPass(home, raw).has_callbacks("load")
    with pytest.raises(ConfigTransformError, match="broken.*save"):
        ConfigTransformPass(home, raw).apply(raw, "save")


def test_loaded_module_uses_actual_exports_after_source_changes(transform_home):
    home = transform_home
    directory = make_plugin(home, "loaded", '''
def transform_config_load(config, *, context):
    config["loaded"] = True
    return config

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["loaded"]}}
    first, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert ran and first["loaded"]
    (directory / "__init__.py").write_text("def register(ctx):\n    pass\n")
    second, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert ran and second["loaded"]
    plugins.get_plugin_manager().unload()
    third, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert not ran and "loaded" not in third


def test_screening_is_specific_to_the_requested_operation(transform_home):
    home = transform_home
    marker = home / "imported"
    make_plugin(home, "save-only", f'''
from pathlib import Path
Path({str(marker)!r}).write_text("imported")

def transform_config_save(config, *, context):
    config["saved"] = True
    return config

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["save-only"]}}
    transform_pass = ConfigTransformPass(home, raw)
    assert not transform_pass.has_callbacks("load") and not marker.exists()
    result, ran = transform_pass.apply(raw, "save")
    assert ran and result["saved"] and marker.exists()


def test_concurrent_profiles_keep_same_slug_modules_separate(transform_home):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    alpha = transform_home
    beta = alpha.with_name("beta")
    beta.mkdir()
    for home in [alpha, beta]:
        (home / "config.yaml").write_text("plugins:\n  enabled: [same]\n")
        make_plugin(home, "same", '''
from pathlib import Path
import uuid
TOKEN = uuid.uuid4().hex

def transform_config_load(config, *, context):
    config["profile"] = context["profile"]
    config["home"] = str(Path(__file__).parents[2])
    config["token"] = TOKEN
    return config

def register(ctx):
    pass
''')
    barrier = Barrier(2)
    raw = {"plugins": {"enabled": ["same"]}}

    def read(home):
        barrier.wait()
        first, _ = ConfigTransformPass(home, raw).apply(raw, "load")
        second, _ = ConfigTransformPass(home, raw).apply(raw, "load")
        assert first["token"] == second["token"]
        return first

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(read, [alpha, beta]))
    assert first["profile"] == "alpha" and second["profile"] == "beta"
    assert first["home"] == str(alpha) and second["home"] == str(beta)
    assert first["token"] != second["token"]


def test_bypass_does_not_import_plugins(transform_home, monkeypatch):
    home = transform_home
    make_plugin(home, "bad", 'raise AssertionError("must not import")\n')
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    raw = {"plugins": {"enabled": ["bad"]}}
    result, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert not ran and result == raw
