"""Existing transform contracts migrated from plugin callbacks to fixed root hooks."""
from pathlib import Path

import pytest

from hermes_cli.config_transforms import ConfigTransformError, ConfigTransformPass
from hermes_cli.home_layout import HomeLayout


def make_root_hook(home, body):
    directory = HomeLayout.for_home(home).root_home / "config_transforms"
    directory.mkdir(parents=True, exist_ok=True)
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
    return home


@pytest.mark.parametrize("export", ["None", "42", "async"])
def test_native_composition_keeps_noncallable_and_coroutine_validation(transform_home, export):
    body = ('async def transform_config_load(config, *, context):\n    return config\n'
            if export == "async" else f"transform_config_load = {export}\n")
    make_root_hook(transform_home, body + "\ndef register(ctx):\n    pass\n")
    raw = {"plugins": {"enabled": ["invalid-export"]}}
    reason = "synchronously return a config dict" if export == "async" else "must be callable"
    with pytest.raises(ConfigTransformError, match=f"root config_transforms.*load.*{reason}"):
        ConfigTransformPass(transform_home, raw).apply(raw, "load")
    assert raw == {"plugins": {"enabled": ["invalid-export"]}}


@pytest.mark.parametrize("returned", ["None", "42", "[]"])
def test_invalid_results_fail_with_plugin_and_operation(transform_home, returned):
    home = transform_home
    make_root_hook(home, f'''
def transform_config_load(config, *, context):
    return {returned}

def register(ctx):
    pass
''')
    raw = {"plugins": {"enabled": ["bad"]}}
    with pytest.raises(ConfigTransformError, match="root config_transforms.*load"):
        ConfigTransformPass(home, raw).apply(raw, "load")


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
    directory = make_root_hook(home, body + "\ndef register(ctx):\n    pass\n")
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
    make_root_hook(transform_home, f'''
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
    make_root_hook(transform_home, body + "\ndef register(ctx):\n    pass\n")
    raw = {"plugins": {"enabled": ["dynamic"]}}
    transform_pass = ConfigTransformPass(transform_home, raw)
    assert transform_pass.has_callbacks("load")
    result, ran = transform_pass.apply(raw, "load")
    assert ran and result["dynamic"]


def test_uncertain_source_keeps_named_import_failures(transform_home):
    home = transform_home
    make_root_hook(home, "def invalid(:\n")
    raw = {"plugins": {"enabled": ["broken"]}}
    with pytest.raises(ConfigTransformError, match="root config_transforms.*load"):
        ConfigTransformPass(home, raw).has_callbacks("load")
    with pytest.raises(ConfigTransformError, match="root config_transforms.*save"):
        ConfigTransformPass(home, raw).apply(raw, "save")


def test_bypass_does_not_import_plugins(transform_home, monkeypatch):
    home = transform_home
    make_root_hook(home, 'raise AssertionError("must not import")\n')
    monkeypatch.setenv("HERMES_SAFE_MODE", "1")
    raw = {"plugins": {"enabled": ["bad"]}}
    result, ran = ConfigTransformPass(home, raw).apply(raw, "load")
    assert not ran and result == raw


def test_loaded_module_uses_actual_exports_after_source_changes(transform_home):
    home = transform_home
    directory = make_root_hook(home, '''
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



def test_concurrent_profiles_keep_same_slug_modules_separate(transform_home):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    alpha = transform_home
    beta = alpha.with_name("beta")
    beta.mkdir()
    for home in [alpha, beta]:
        (home / "config.yaml").write_text("plugins: {enabled: [same]}\n")
    make_root_hook(alpha, '''
import uuid
from hermes_constants import get_hermes_home
TOKEN = uuid.uuid4().hex
HOME = str(get_hermes_home())

def transform_config_load(config, *, context):
    config["profile"] = context["profile"]
    config["home"] = HOME
    config["token"] = TOKEN
    return config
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
