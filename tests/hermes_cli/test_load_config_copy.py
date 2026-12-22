"""``load_config()`` hands out an isolated tree without the cost of a generic deep copy."""
from __future__ import annotations

from datetime import date

import pytest

from hermes_cli import config as config_mod
from hermes_cli.config_read_errors import EmptyConfigRead, FailedConfigRead
from hermes_cli.config_store import copy_config


def test_cached_load_is_isolated_and_skips_the_generic_deepcopy(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "model:\n  default: m\ncustom_providers:\n- name: a\n  models: {x: {context_length: 1}}\n", encoding="utf-8")
    pristine = config_mod.load_config()

    generic = []
    real = config_mod.copy.deepcopy
    monkeypatch.setattr(config_mod.copy, "deepcopy", lambda *a, **k: generic.append(1) or real(*a, **k))
    first = config_mod.load_config()
    assert first == pristine
    first["custom_providers"][0]["models"]["x"]["context_length"] = 2
    first["model"]["default"] = "changed"
    first["custom_providers"].append({})

    assert config_mod.load_config() == pristine
    assert not generic


@pytest.mark.parametrize("kind", ["failed", "empty"])
def test_copy_config_keeps_marker_refusal_and_nested_isolation(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("custom:\n  items: [original]\n", encoding="utf-8")
    before = path.read_bytes()
    source = (FailedConfigRead({"custom": {"items": ["original"]}}, error=ValueError("parse failed"),
                               fallback="defaults", cache_key=("probe",))
              if kind == "failed" else EmptyConfigRead({"custom": {"items": ["original"]}}))
    copied = copy_config(source)
    assert type(copied) is type(source) and copied is not source
    if kind == "failed":
        assert type(copied.read_error) is ValueError and str(copied.read_error) == "parse failed"
        assert copied.fallback == "defaults" and copied.cache_key == ("probe",)
    else:
        assert copied._empty is True
    copied["custom"]["items"].append("mutated")
    assert source["custom"]["items"] == ["original"]
    copied.clear()
    with pytest.raises(RuntimeError, match="not saved"):
        config_mod.save_config(copied, apply_transforms=False)
    assert path.read_bytes() == before


def test_cached_load_keeps_yaml_dates_and_nested_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text("custom:\n  dates: [2026-12-22]\n", encoding="utf-8")
    config_mod.load_config()
    cached = config_mod.load_config()
    assert cached["custom"]["dates"] == [date(2026, 12, 22)]
    cached["custom"]["dates"].append(date(2026, 12, 23))
    assert config_mod.load_config()["custom"]["dates"] == [date(2026, 12, 22)]
