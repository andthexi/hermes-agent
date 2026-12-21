"""LSP consent edits retain the raw/transform boundary through schema migration."""

import pytest
import hermes_yaml as yaml

from hermes_cli import config
from tests.hermes_cli.test_config_transforms import make_root_hook

pytest_plugins = ["tests.hermes_cli.test_config_transform_io"]


@pytest.mark.parametrize("version", [59, 60])
def test_lsp_set_migrates_then_pins_raw_consent_without_saving_transform_defaults(io_home, version):
    make_root_hook(io_home, '''
def transform_config_load(config, *, context):
    config["inherited_probe"] = "effective only"
    return config

def transform_config_save(config, *, context):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    # The required schema migration uses save_config; the subsequent raw edit does not.
    assert context["raw_config"]["_config_version"] == 59
    assert config["_config_version"] == DEFAULT_CONFIG["_config_version"]
    assert ("raw_probe",) in context["preserve_keys"]
    assert config["raw_probe"] == context["raw_config"]["raw_probe"]
    return config
''')
    path = io_home / "config.yaml"
    path.write_text(yaml.safe_dump({"_config_version": version,
                                   "lsp": {"enabled": False, "install_strategy": "auto"},
                                   "raw_probe": "keep"}))
    config.set_config_value("lsp.enabled", "true")
    raw = yaml.safe_load(path.read_text())
    assert raw["lsp"]["enabled"] is True
    assert raw["lsp"]["install_strategy"] == ("manual" if version == 59 else "auto")
    assert raw["raw_probe"] == "keep" and "inherited_probe" not in raw
    assert raw["_config_version"] >= 60
    assert config.load_config()["inherited_probe"] == "effective only"
    assert "inherited_probe" not in yaml.safe_load(path.read_text())


def test_refused_lsp_migration_keeps_transform_profile_raw_bytes(io_home):
    make_root_hook(io_home, '''
def transform_config_load(config, *, context):
    config["inherited_probe"] = "effective only"
    return config

def transform_config_save(config, *, context):
    raise AssertionError("a refused edit must not run the save transformer")
''')
    path = io_home / "config.yaml"
    original = b"# keep\n_config_version: 11\nlsp: {enabled: false, install_strategy: auto}\n"
    path.write_bytes(original)
    with pytest.raises(config.InvalidUserConfigError, match="migrat"):
        config.set_config_value("lsp.enabled", "true")
    assert path.read_bytes() == original
    config.set_config_value("lsp.enabled", "false")
    raw = yaml.safe_load(path.read_text())
    assert raw["_config_version"] == 11 and raw["lsp"]["enabled"] is False
    assert "inherited_probe" not in raw
