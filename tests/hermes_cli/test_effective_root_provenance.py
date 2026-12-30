"""A strict effective read retains root-shape provenance after a raw cache hit."""
from unittest.mock import Mock

from hermes_cli import config, config_effective


def test_strict_effective_read_reuses_verified_raw_cache_root(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("probe: present\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert config.read_raw_config()["probe"] == "present"
    read = Mock(wraps=config_effective.read_config_doc)
    monkeypatch.setattr(config_effective, "read_config_doc", read)
    first = config_effective.load_user_config_effective(path, fail_closed=True)
    assert first["probe"] == "present"
    assert read.call_count == 1
    read.reset_mock()
    second = config_effective.load_user_config_effective(path, fail_closed=True)
    assert second == first and second is not first
    read.assert_not_called()
