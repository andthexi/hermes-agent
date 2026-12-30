"""Effective-config copy policy composes with transform cache freshness."""
import pytest

from hermes_cli import config_effective
from tests.hermes_cli.test_config_transforms import make_root_hook

pytest_plugins = ["tests.hermes_cli.test_config_transforms"]


@pytest.mark.parametrize("copy_result", [True, False])
def test_effective_copy_option_keeps_transform_dependencies_current(transform_home, copy_result):
    path = transform_home / "config.yaml"
    directory = make_root_hook(transform_home, '''
from pathlib import Path
CONFIG_TRANSFORM_WATCH_FILES = ["value"]
def transform_config_load(config, *, context):
    config["probe"] = Path(__file__).with_name("value").read_text()
    return config
''')
    watched = directory / "value"
    watched.write_text("first")
    first = config_effective.load_user_config_effective(path, want_deepcopy=copy_result)
    warm = config_effective.load_user_config_effective(path, want_deepcopy=copy_result)
    assert first == warm and warm["probe"] == "first"
    if copy_result:
        assert first is not warm
        warm["probe"] = "caller change"
        assert config_effective.load_user_config_effective(path)["probe"] == "first"
    else:
        assert warm is config_effective.load_user_config_effective(path, want_deepcopy=False)
    watched.write_text("other")
    current = config_effective.load_user_config_effective(path, want_deepcopy=copy_result)
    assert current["probe"] == "other"
    assert first["probe"] == "first"
    assert current is not first
