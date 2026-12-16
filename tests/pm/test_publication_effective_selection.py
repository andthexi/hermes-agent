"""Publication recomposes real profile policy before touching config, code or environment."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from hermes_cli.config_transforms import ConfigTransformError
from hermes_cli.runtime_state import finish_publication, runtime_lock
from hermes_yaml import safe_load
from pm.environments import install_state_dir, runtime_facts_path, selected_venv
from pm.publication import PluginSelection, SelectionChanged, StagedPlugin
from pm.store import tree_digest
from tests.pm.test_worker import _current_environment

pytest_plugins = ("tests.pm.test_worker",)


def _plugin(home: Path, name: str, body: str = "") -> Path:
    tree = home / "plugins" / name
    tree.mkdir(parents=True)
    (tree / "plugin.yaml").write_text(
        f"name: {tree.name}\npython_dependencies: ['fixture-dep>=1,<2']\n", encoding="utf-8",
    )
    if body:
        (tree / "__init__.py").write_text(body, encoding="utf-8")
    return tree


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    home = tmp_path / "home"
    work = home / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    project = _current_environment(tmp_path, monkeypatch, [])
    (home / "config.yaml").write_text("plugins: {enabled: []}\n", encoding="utf-8")
    return home, work, project


def _change(prepared, tmp_path, kind: str, isolation: str = "in_process"):
    _home, work, project = prepared
    policy = tmp_path / "policy.txt"
    policy.write_text("first", encoding="utf-8")
    body = f'''
from pathlib import Path

def transform_config_load(config, *, context):
    assert context == {{"profile": "work"}}
    assert config["plugins"]["enabled"] == ["policy"]
    name = Path({str(policy)!r}).read_text()
    if name == "fail":
        raise RuntimeError("external policy unavailable")
    config["plugins"]["enabled"].append(name)
    return config

def register(ctx):
    raise AssertionError("publication must not register plugins")
'''
    target = _plugin(work, "policy", body)
    first, second = _plugin(work, "first"), _plugin(work, "second")
    config = work / "config.yaml"
    config.write_text(
        f"# raw only\nmodel: keep\nplugins: {{enabled: [{'policy' if kind == 'staged' else ''}], "
        f"isolation: {isolation}, entries: {{policy: {{settings: {{keep: true}}}}}}}}\n",
        encoding="utf-8",
    )
    metadata = target.parent / ".install-metadata.json"
    metadata.write_text('{"policy": {"revision": "old"}}\n', encoding="utf-8")
    if kind == "selection":
        change = PluginSelection({"home": str(work), "enabled": ["policy"], "disabled": []})
        assert change.members == [target, first]
        staged = None
    else:
        staged = _plugin(tmp_path / "candidate", "policy", body)
        # Only the candidate's callback may decide the post-update dependency union.
        (target / "__init__.py").write_text(
            'raise AssertionError("installed transform must not execute during staging")\n', encoding="utf-8",
        )
        change = StagedPlugin({
            "target": str(target), "staged": str(staged), "target_digest": tree_digest(target),
            "old_metadata": {"policy": {"revision": "old"}},
            "new_metadata": {"policy": {"revision": "new"}},
        })
        assert change.active
        assert change.members == {target: staged, first: first}
    return change, policy, config, metadata, target, staged, first, second, project


@pytest.mark.parametrize("kind", ["selection", "staged"])
@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("mutation", ["policy", "failure", "declaration", "requirements"])
def test_changed_effective_inputs_refuse_before_any_publication(prepared, tmp_path, kind, isolation, mutation):
    with runtime_lock(prepared[2]):
        change, policy, config, metadata, target, staged, first, _second, project = _change(
            prepared, tmp_path, kind, isolation,
        )
        before = {path: path.read_bytes() for path in (config, metadata, runtime_facts_path(project))}
        installed_before = tree_digest(target)
        staged_before = tree_digest(staged) if staged is not None else None
        environment_before = selected_venv(project)
        if mutation == "policy":
            policy.write_text("second", encoding="utf-8")
        elif mutation == "failure":
            policy.write_text("fail", encoding="utf-8")
        elif mutation == "declaration":
            (first / "plugin.yaml").write_text("name: first\n", encoding="utf-8")
        else:
            (first / "plugin.yaml").write_text(
                "name: first\npython_dependencies: ['fixture-dep>=2,<3']\n", encoding="utf-8",
            )
        error = ConfigTransformError if mutation == "failure" else SelectionChanged
        message = "policy.*external policy unavailable" if mutation == "failure" else "changed"
        with pytest.raises(error, match=message):
            change.publish(project)

    assert {path: path.read_bytes() for path in before} == before
    assert tree_digest(target) == installed_before
    assert (tree_digest(staged) if staged is not None else None) == staged_before
    assert selected_venv(project) == environment_before
    assert not (install_state_dir(project) / "publication.json").exists()
    assert not list(target.parent.glob(".previous-*"))


@pytest.mark.parametrize("kind", ["selection", "staged"])
def test_stable_effective_selection_publishes_only_raw_activation(prepared, tmp_path, kind):
    with runtime_lock(prepared[2]):
        change, _policy, config, metadata, target, staged, _first, _second, project = _change(
            prepared, tmp_path, kind,
        )
        before = config.read_bytes()
        change.publish(project)
        finish_publication(project)

    raw = safe_load(config.read_bytes())
    assert raw["plugins"]["enabled"] == ["policy"]
    assert "first" not in config.read_text(encoding="utf-8")
    assert raw["plugins"]["entries"] == {"policy": {"settings": {"keep": True}}}
    assert raw["model"] == "keep"
    assert "# raw only" in config.read_text(encoding="utf-8")
    if staged is not None:
        assert config.read_bytes() == before
        assert not staged.exists()
        assert json.loads(metadata.read_text(encoding="utf-8"))["policy"] == {"revision": "new"}
        assert "installed transform must not execute" not in (target / "__init__.py").read_text(encoding="utf-8")
    assert not (install_state_dir(project) / "publication.json").exists()
    assert not list(target.parent.glob(".previous-*"))


def test_fresh_created_config_is_the_actual_hosted_dependency_proposal(prepared, tmp_path):
    _home, work, project = prepared
    (work / ".env").write_text("PUBLICATION_PRIVATE_VALUE=must-not-load\n", encoding="utf-8")
    root = _plugin(work, "policy", f'''
import os
import sys

def transform_config_load(config, *, context):
    assert context == {{"profile": "work"}}
    assert config["plugins"]["entries"] == {{"policy": {{"settings": {{"member": "first"}}}}}}
    assert os.getpid() != {os.getpid()}
    assert "PUBLICATION_PRIVATE_VALUE" not in os.environ
    assert "dotenv" not in sys.modules
    config["plugins"]["enabled"].append(config["plugins"]["entries"]["policy"]["settings"]["member"])
    return config

def register(ctx):
    raise AssertionError("no registration or application bootstrap")
''')
    inherited = _plugin(work, "first")
    config = work / "config.yaml"
    created = {"_config_version": 50, "plugins": {
        "isolation": "host", "entries": {"policy": {"settings": {"member": "first"}}},
    }}
    with runtime_lock(project):
        change = PluginSelection({
            "home": str(work), "enabled": ["policy"], "disabled": [], "created_config": created,
        })
        assert change.members == [root, inherited]
        assert not config.exists()
        change.publish(project)
        finish_publication(project)

    raw = safe_load(config.read_bytes())
    assert raw == {**created, "plugins": {**created["plugins"], "enabled": ["policy"], "disabled": []}}
    assert created["plugins"].get("enabled") is None


def test_unrelated_edit_that_changes_effective_members_is_not_overwritten(prepared, tmp_path):
    _home, work, project = prepared
    _plugin(work, "policy", '''
def transform_config_load(config, *, context):
    config["plugins"]["enabled"].append(config["model"])
    return config
''')
    _plugin(work, "first")
    _plugin(work, "second")
    config = work / "config.yaml"
    config.write_text("model: first\nplugins: {enabled: []}\n", encoding="utf-8")
    with runtime_lock(project):
        change = PluginSelection({"home": str(work), "enabled": ["policy"], "disabled": []})
        config.write_text("model: second\nplugins: {enabled: []}\n", encoding="utf-8")
        peer = config.read_bytes()
        with pytest.raises(SelectionChanged, match="changed"):
            change.publish(project)
    assert config.read_bytes() == peer
    assert not (install_state_dir(project) / "publication.json").exists()


@pytest.mark.parametrize("kind", ["selection", "staged"])
def test_changed_effective_alias_refuses_even_when_dependency_trees_are_identical(prepared, tmp_path, kind):
    _home, work, project = prepared
    policy = tmp_path / "alias.txt"
    policy.write_text("first", encoding="utf-8")
    body = f'''
from pathlib import Path

def transform_config_load(config, *, context):
    config["plugins"]["enabled"].append(Path({str(policy)!r}).read_text())
    return config
'''
    target = _plugin(work, "policy", body)
    inherited = _plugin(work, "installed-name")
    (inherited / "plugin.yaml").write_text(
        "name: first\npython_dependencies: ['fixture-dep>=1,<2']\n", encoding="utf-8",
    )
    config = work / "config.yaml"
    config.write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    with runtime_lock(project):
        if kind == "selection":
            change = PluginSelection({"home": str(work), "enabled": ["policy"], "disabled": []})
            assert change.members == [target, inherited]
        else:
            staged = _plugin(tmp_path / "candidate", "policy", body)
            change = StagedPlugin({
                "target": str(target), "staged": str(staged), "target_digest": tree_digest(target),
                "old_metadata": {}, "new_metadata": {"policy": {"revision": "new"}},
            })
            assert change.members == {target: staged, inherited: inherited}
        policy.write_text("installed-name", encoding="utf-8")
        before = config.read_bytes()
        with pytest.raises(SelectionChanged, match="changed"):
            change.publish(project)
    assert config.read_bytes() == before
    assert not (install_state_dir(project) / "publication.json").exists()


def test_memory_and_bundled_entries_with_unresolved_trees_are_revalidated(prepared, tmp_path):
    _home, work, project = prepared
    policy = tmp_path / "memory.txt"
    policy.write_text("first", encoding="utf-8")
    _plugin(work, "policy", f'''
from pathlib import Path

def transform_config_load(config, *, context):
    config["memory"] = {{"provider": Path({str(policy)!r}).read_text()}}
    config["plugins"]["enabled"].append("bundled-member")
    return config
''')
    first, _second = _plugin(work, "first"), _plugin(work, "second")
    bundled = _plugin(project, "bundled-member")
    config = work / "config.yaml"
    config.write_text("plugins: {enabled: []}\n", encoding="utf-8")
    with runtime_lock(project):
        change = PluginSelection({"home": str(work), "enabled": ["policy"], "disabled": []})
        assert first in change.members
        assert bundled in change.members
        policy.write_text("second", encoding="utf-8")
        with pytest.raises(SelectionChanged, match="changed"):
            change.publish(project)
    assert safe_load(config.read_bytes()) == {"plugins": {"enabled": []}}
    assert not (install_state_dir(project) / "publication.json").exists()


@pytest.mark.parametrize("kind", ["selection", "staged"])
@pytest.mark.parametrize("mutation", ["policy", "failure"])
def test_worker_refusal_keeps_the_real_active_generation_after_build(
    client, tmp_path, monkeypatch, isolated_python, kind, mutation,
):
    from pm.plugin_inputs import Selection, StagedUpdate
    from tests.pm._fixtures import installing_member, worker_toolchain

    home = tmp_path / "home"
    project = tmp_path / "core"
    project.mkdir()
    from pm import paths

    monkeypatch.setattr(paths, "repo_root", lambda: project)
    (project / "pyproject.toml").write_text(
        '[project]\nname="effective-publication-core"\nversion="1"\nrequires-python=">=3.11"\n'
        '[tool.uv]\npackage=false\n', encoding="utf-8",
    )
    worker_toolchain(client, monkeypatch, isolated_python)
    client.lock_project(project, offline=True, explicit=True)
    policy = tmp_path / "worker-policy.txt"
    policy.write_text("first", encoding="utf-8")
    body = f'''
from pathlib import Path

def transform_config_load(config, *, context):
    name = Path({str(policy)!r}).read_text()
    if name == "fail":
        raise RuntimeError("external policy unavailable")
    config["plugins"]["enabled"].append(name)
    return config
'''
    target = _plugin(home, "policy", body)
    (target / "plugin.yaml").write_text("name: policy\n", encoding="utf-8")
    for name in ("first", "second", "extra"):
        tree = _plugin(home, name)
        (tree / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
        installing_member(tree, name, tmp_path / "wheels")
    config = home / "config.yaml"
    config.write_text("# worker raw\nplugins: {enabled: [policy]}\n", encoding="utf-8")
    metadata = target.parent / ".install-metadata.json"
    metadata.write_text('{"policy": {"revision": "old"}}\n', encoding="utf-8")
    client.sync_venv(explicit=True)
    environment_before = selected_venv(project)
    before = {path: path.read_bytes() for path in (config, metadata, runtime_facts_path(project))}
    installed_before = tree_digest(target)
    if kind == "selection":
        proposal = Selection({"home": str(home), "enabled": ["policy", "extra"], "disabled": []})
        staged = None
    else:
        staged = _plugin(tmp_path / "candidate", "policy", body.replace(
            'config["plugins"]["enabled"].append(name)',
            'config["plugins"]["enabled"] += [name, "extra"]',
        ))
        (staged / "plugin.yaml").write_text("name: policy\n", encoding="utf-8")
        proposal = StagedUpdate({
            "target": str(target), "staged": str(staged), "target_digest": installed_before,
            "old_metadata": {"policy": {"revision": "old"}},
            "new_metadata": {"policy": {"revision": "new"}},
        })
    built = tmp_path / "built-environment.txt"
    # The real offline build completes; a competing policy writer moves only afterwards.
    worker_toolchain(client, monkeypatch, isolated_python,
        "from pm.packages import Venv\n"
        "original_apply = Venv.apply\n"
        "def apply(self, *args, **kwargs):\n"
        "    result = original_apply(self, *args, **kwargs)\n"
        f"    Path({str(built)!r}).write_text(str(result['environment']))\n"
        f"    Path({str(policy)!r}).write_text({'fail' if mutation == 'failure' else 'second'!r})\n"
        "    return result\n"
        "Venv.apply = apply\n",
    )
    error = RuntimeError if mutation == "failure" else SelectionChanged
    message = "policy.*external policy unavailable" if mutation == "failure" else "changed"
    with pytest.raises(error, match=message):
        client.sync_venv(explicit=True, plugins=proposal)

    assert Path(built.read_text()).is_dir()
    assert Path(built.read_text()) != environment_before
    assert selected_venv(project) == environment_before
    assert {path: path.read_bytes() for path in before} == before
    assert tree_digest(target) == installed_before
    if staged is not None:
        assert staged.is_dir()
    assert not (install_state_dir(project) / "publication.json").exists()
    assert not list(target.parent.glob(".previous-*"))
    receipt = json.loads((home / "logs/update_receipts/latest.json").read_text(encoding="utf-8"))
    assert receipt["outcome"] == "failed"


def test_effective_selection_keeps_an_edit_that_arrives_during_journaling(prepared, tmp_path, monkeypatch):
    from pm import publication

    with runtime_lock(prepared[2]):
        change, _policy, config, _metadata, _target, _staged, _first, _second, project = _change(
            prepared, tmp_path, "selection",
        )
        peer = config.read_bytes().replace(b"model: keep", b"model: peer")
        write = publication.durable_write_bytes

        def write_then_edit(path, data):
            write(path, data)
            if path.name == "publication.json":
                config.write_bytes(peer)

        monkeypatch.setattr(publication, "durable_write_bytes", write_then_edit)
        with pytest.raises(SelectionChanged, match="changed while publishing"):
            change.publish(project)
        assert config.read_bytes() == peer
        assert not (install_state_dir(project) / "publication.json").exists()

        monkeypatch.setattr(publication, "durable_write_bytes", write)
        change.publish(project)
        finish_publication(project)

    raw = safe_load(config.read_bytes())
    assert raw["model"] == "peer"
    assert raw["plugins"]["enabled"] == ["policy"]
    assert "first" not in config.read_text(encoding="utf-8")


def test_build_and_freshness_use_the_same_sorted_raw_transform_order(prepared):
    _home, work, project = prepared
    _plugin(work, "a-policy", '''
def transform_config_load(config, *, context):
    config["from_a"] = True
    return config
''')
    _plugin(work, "z-policy", '''
def transform_config_load(config, *, context):
    assert config["from_a"] is True
    config["plugins"]["enabled"].append("first")
    return config
''')
    inherited = _plugin(work, "first")
    config = work / "config.yaml"
    config.write_text("plugins: {enabled: []}\n", encoding="utf-8")
    proposal = {"home": str(work), "enabled": ["z-policy", "a-policy"], "disabled": []}
    with runtime_lock(project):
        change = PluginSelection(proposal)
        assert inherited in change.members
        proposal["enabled"][:] = ["unrelated-caller-edit"]
        change.publish(project)
        finish_publication(project)
    assert safe_load(config.read_bytes())["plugins"]["enabled"] == ["a-policy", "z-policy"]
    assert "from_a" not in safe_load(config.read_bytes())


@pytest.mark.parametrize("initially_active", [False, True])
def test_staged_publication_refuses_changed_effective_active_status(prepared, tmp_path, initially_active):
    _home, work, project = prepared
    policy = tmp_path / "activation.txt"
    policy.write_text("on" if initially_active else "off", encoding="utf-8")
    _plugin(work, "policy", f'''
from pathlib import Path

def transform_config_load(config, *, context):
    if Path({str(policy)!r}).read_text() == "on":
        config["plugins"]["enabled"].append("target")
    return config
''')
    target = _plugin(work, "target")
    staged = _plugin(tmp_path / "candidate", "target")
    config = work / "config.yaml"
    config.write_text("plugins: {enabled: [policy]}\n", encoding="utf-8")
    with runtime_lock(project):
        change = StagedPlugin({
            "target": str(target), "staged": str(staged), "target_digest": tree_digest(target),
            "old_metadata": {}, "new_metadata": {"target": {"revision": "new"}},
        })
        assert change.active is initially_active
        before = config.read_bytes(), tree_digest(target), tree_digest(staged)
        policy.write_text("off" if initially_active else "on", encoding="utf-8")
        with pytest.raises(SelectionChanged, match="activation changed"):
            change.publish(project)
    assert (config.read_bytes(), tree_digest(target), tree_digest(staged)) == before
    assert not (install_state_dir(project) / "publication.json").exists()


@pytest.mark.platforms("posix")
def test_additional_member_identity_is_frozen_before_its_symlink_moves(prepared, tmp_path):
    _home, work, project = prepared
    first = _plugin(tmp_path / "first", "same-member")
    second = _plugin(tmp_path / "second", "same-member")
    link = tmp_path / "candidate-link"
    link.symlink_to(first, target_is_directory=True)
    config = work / "config.yaml"
    config.write_text("plugins: {enabled: []}\n", encoding="utf-8")
    with runtime_lock(project):
        change = PluginSelection({
            "home": str(work), "enabled": [], "disabled": [], "extra_dirs": [str(link)],
        })
        assert change.members == [link]
        link.unlink()
        link.symlink_to(second, target_is_directory=True)
        with pytest.raises(SelectionChanged, match="changed"):
            change.publish(project)
    assert safe_load(config.read_bytes()) == {"plugins": {"enabled": []}}
    assert not (install_state_dir(project) / "publication.json").exists()
