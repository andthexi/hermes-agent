"""Transform validation must distinguish cache-digest settling from actual writes."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_cli import config, config_effective
from hermes_cli.config_transforms import ConfigTransformError
from hermes_cli.config_transforms.root import ConfigTransformPass
from tests.hermes_cli.test_config_transforms import make_root_hook


@pytest.mark.parametrize("view", ["merged", "effective", "save"])
@pytest.mark.parametrize("layer", ["user", "managed", "watched"])
def test_transform_survives_unchanged_file_digest_settling(tmp_path, monkeypatch, view, layer):
    home = tmp_path / ".hermes"
    home.mkdir()
    path = home / "config.yaml"
    path.write_text("probe: first\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    directory = make_root_hook(home, '''
CONFIG_TRANSFORM_WATCH_FILES = ["value"]
def transform_config_load(config, *, context):
    config["transformed"] = True
    return config
def transform_config_save(config, *, context):
    config["transformed"] = True
    return config
''')
    watched = directory / "value"
    watched.write_text("unchanged")
    managed = tmp_path / "managed"
    managed.mkdir()
    managed_path = managed / "config.yaml"
    managed_path.write_text("managed_probe: true\n")
    if layer == "managed":
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    from utils import files
    racy = {str({"user": path, "managed": managed_path, "watched": watched}[layer])}
    digest = lambda p, sig: files._file_digest(p) if str(p) in racy else ""
    monkeypatch.setattr(files, "racy_content_digest", digest)
    import utils
    monkeypatch.setattr(utils, "racy_content_digest", digest)
    original_prepare = ConfigTransformPass.prepare

    def prepare(self, operation):
        original_prepare(self, operation)
        racy.clear()  # Same bytes/stat; only the cache's two-second digest window expires.

    monkeypatch.setattr(ConfigTransformPass, "prepare", prepare)
    before = path.read_bytes()
    if view == "save":
        config.save_config({"probe": "first"}, strip_defaults=False)
        assert config.read_raw_config()["transformed"] is True
    else:
        read = config.load_config if view == "merged" else config_effective.load_user_config_effective
        assert read()["transformed"] is True
        assert path.read_bytes() == before


@pytest.mark.parametrize("view", ["merged", "effective", "save"])
def test_transform_still_refuses_real_same_stat_write_after_digest_settles(tmp_path, monkeypatch, view):
    home = tmp_path / ".hermes"
    home.mkdir()
    path = home / "config.yaml"
    path.write_text("probe: first\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    make_root_hook(home, '''
CONFIG_TRANSFORM_WATCH_FILES = []
def transform_config_load(config, *, context): return config
def transform_config_save(config, *, context): return config
''')
    from utils import files
    original_signature = files.file_signature(path.stat())
    monkeypatch.setattr(files, "file_signature", lambda st: original_signature)
    racy = {str(path)}
    digest = lambda p, sig: files._file_digest(p) if str(p) in racy else ""
    monkeypatch.setattr(files, "racy_content_digest", digest)
    import utils
    monkeypatch.setattr(utils, "racy_content_digest", digest)
    original_prepare = ConfigTransformPass.prepare

    def prepare(self, operation):
        original_prepare(self, operation)
        path.write_text("probe: other\n")
        racy.clear()

    monkeypatch.setattr(ConfigTransformPass, "prepare", prepare)
    with pytest.raises(ConfigTransformError, match="configuration inputs changed"):
        if view == "save":
            config.save_config({"probe": "incoming"}, strip_defaults=False)
        else:
            read = config.load_config if view == "merged" else config_effective.load_user_config_effective
            read()
    assert path.read_text() == "probe: other\n"


def test_stable_signature_keeps_explicit_file_routing(tmp_path, monkeypatch):
    from hermes_cli import config_backend, managed_scope

    path = tmp_path / "import.yaml"
    path.write_text("probe: first\n")
    monkeypatch.setattr(config_backend, "get_config_backend", lambda: pytest.fail("explicit file selected a backend"))
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: None)
    before = config_backend.load_config_cache_sig(path, always_digest=True)
    assert before == config_backend.load_config_cache_sig(path, always_digest=True)
    path.write_text("probe: other\n")
    assert before != config_backend.load_config_cache_sig(path, always_digest=True)


def test_stable_signature_keeps_non_file_backend_opaque_token(tmp_path, monkeypatch):
    from hermes_cli import config_backend, managed_scope

    backend = Mock()
    backend.version.return_value = ("revision-one",)
    backend.cache_version.side_effect = lambda home, version: version
    monkeypatch.setattr(config_backend, "get_config_backend", lambda: backend)
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: None)
    path = tmp_path / "config.yaml"
    before = config_backend.load_config_cache_sig(path, always_digest=True)
    assert before[0] == ("revision-one",) and not path.exists()
    backend.version.return_value = ("revision-two",)
    assert before != config_backend.load_config_cache_sig(path, always_digest=True)


def test_effective_read_rejects_raw_cache_from_before_input_change(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    path = home / "config.yaml"
    path.write_text("probe: first\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert config.read_raw_config()["probe"] == "first"
    original_sig = config._load_config_cache_sig
    changed = False

    def signature(config_path, **kwargs):
        nonlocal changed
        result = original_sig(config_path, **kwargs)
        if not kwargs.get("always_digest") and not changed:
            changed = True
            path.write_text("probe: other\n")
        return result

    monkeypatch.setattr(config, "_load_config_cache_sig", signature)
    with pytest.raises(ConfigTransformError, match="configuration inputs changed"):
        config_effective.load_user_config_effective()
    assert changed and path.read_text() == "probe: other\n"


@pytest.mark.parametrize("changed", [False, True])
def test_watched_dependency_settling_and_real_write(tmp_path, monkeypatch, changed):
    from hermes_cli.config_transforms.cache import capture_transform
    from utils import files

    home = tmp_path / ".hermes"
    home.mkdir()
    path = home / "config.yaml"
    path.write_text("probe: first\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    directory = make_root_hook(home, "CONFIG_TRANSFORM_WATCH_FILES = ['value']\n")
    watched = directory / "value"
    watched.write_text("before")
    original_signature = files.file_signature(watched.stat())
    original_file_signature = files.file_signature
    monkeypatch.setattr(files, "file_signature", lambda st: original_signature
                        if st.st_ino == watched.stat().st_ino else original_file_signature(st))
    racy = True
    original_digest = files.racy_content_digest
    monkeypatch.setattr(files, "racy_content_digest", lambda p, sig: (
        files._file_digest(p) if racy else "") if Path(p) == watched else original_digest(p, sig))
    before = files.file_cache_version(watched)
    snapshot = capture_transform(path, {"probe": "first"}, config._load_config_cache_sig(path),
                                 view="effective", policy=())
    racy = False
    assert before != files.file_cache_version(watched)  # Prove a cache-key settling transition occurred.
    if changed:
        watched.write_text("after!")
        with pytest.raises(ConfigTransformError, match="configuration inputs changed"):
            snapshot.validate(path, operation="load")
        assert watched.read_text() == "after!"
    else:
        snapshot.validate(path, operation="load")
        assert watched.read_text() == "before"
