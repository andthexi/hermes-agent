"""Plugin host binds its owner's secrets without losing an active config bootstrap."""
from pathlib import Path

import pytest

from agent.secret_scope import current_secret_scope, set_multiplex_active
from hermes_cli.config_transforms.runtime import bootstrap_config, bootstrap_reads
from hermes_cli.plugin_host import PluginHost
from hermes_cli.plugin_sdk.backends import host_start_secrets, no_caller
from hermes_constants import get_hermes_home
from tui_gateway import launch_profile_policy


@pytest.mark.parametrize("owner", ["launch", "secondary"])
@pytest.mark.parametrize("bootstrapping", [False, True])
def test_host_base_context_keeps_owner_and_bootstrap(tmp_path, monkeypatch, owner, bootstrapping):
    launch, secondary = tmp_path / "launch", tmp_path / "secondary"
    for home in (launch, secondary):
        home.mkdir()
        (home / ".env").write_text(f"HOST_FILE_KEY={home.name}\n")
        (home / "config.yaml").write_text("secrets: {}\n")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HOST_LAUNCH_ONLY_KEY", "synthetic-launch")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", {"HOST_LAUNCH_ONLY_KEY": "synthetic-launch"})
    monkeypatch.setattr(launch_profile_policy, "_snapshot_dotenv_record", {})
    monkeypatch.setattr(launch_profile_policy, "_snapshot_dotenv_names", frozenset())
    monkeypatch.setattr(launch_profile_policy, "_source_writes", {})
    home = launch if owner == "launch" else secondary
    bootstrap = {"secrets": {}, "bootstrap_witness": "retained"}
    original = launch_profile_policy.owner_secret_scope
    called = []

    def owner_scope(target):
        assert Path(target) == home
        assert bootstrap_config(home) == (bootstrap if bootstrapping else None)
        called.append(target)
        return original(target)

    monkeypatch.setattr(launch_profile_policy, "owner_secret_scope", owner_scope)
    host = object.__new__(PluginHost)
    host._home = home
    from contextlib import nullcontext

    set_multiplex_active(True)
    try:
        with bootstrap_reads(home, bootstrap) if bootstrapping else nullcontext():
            context = host._build_base_context()
        assert context.run(get_hermes_home) == home
        assert context.run(no_caller.get) is True
        secrets = context.run(current_secret_scope)
        assert secrets["HOST_FILE_KEY"] == home.name
        assert secrets.get("HOST_LAUNCH_ONLY_KEY") == ("synthetic-launch" if owner == "launch" else None)
        assert context.run(host_start_secrets.get) is secrets
        assert len(called) == 1
        assert context.run(bootstrap_config, home) is None
    finally:
        set_multiplex_active(False)
