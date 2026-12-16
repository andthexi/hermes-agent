"""Use the existing plugin-host wire for credential-free configuration callbacks only."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, BinaryIO, cast

from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugin_host_wire import Channel, PluginHostUnavailable, decode, encode
from hermes_cli.plugin_isolation import HOST_PROCESS_ENV, home_moved_refusal, host_launcher
from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
from hermes_cli.managed_scope import apply_managed_overlay
from hermes_cli.plugins_loader import PluginHomeMoved
from hermes_cli.plugins_manifest import PluginManifest, manifest_key


def _reject_request(method: str, _params: dict[str, Any], _origin: int | None) -> Any:
    raise ValueError(f"configuration-only plugin host cannot request {method!r}")


class ConfigurationTransformHost:
    """One disposable host per composition, never the application's registered-plugin host."""

    def __init__(self, home: Path, config: dict[str, Any]):
        self.home = home
        self.config = config
        self.proc: subprocess.Popen | None = None
        self.channel: Channel | None = None

    def _start(self) -> Channel:
        if self.channel is not None:
            return self.channel
        if moved := home_moved_refusal(self.home):
            raise PluginHomeMoved(moved)
        policy = apply_managed_overlay({} if run_elsewhere_refusal(self.home) is not None else self.config,
                                       strict=True)
        launcher = host_launcher(policy, home=self.home)
        if any("${" in part for part in launcher):
            raise ValueError("PM's configuration-only host cannot resolve plugins.host.launcher ${VAR} "
                             "references; configure a literal or already-resolved managed launcher "
                             "(profile .env and ambient credentials are not loaded)")
        env = {key: value for key, value in os.environ.items()
               if key in {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "TMPDIR", "TEMP", "TMP",
                          "SystemRoot", "WINDIR"}}
        env.update({"HERMES_HOME": str(self.home), "PYTHONPATH": project_root_str(),
                    HOST_PROCESS_ENV: "1", "HERMES_DISABLE_LAZY_INSTALLS": "1"})
        argv = [*launcher, sys.executable, "-P", "-m", "hermes_cli.plugin_host_child", "--config-transforms"]
        if moved := home_moved_refusal(self.home):
            raise PluginHomeMoved(moved)
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, cwd=str(self.home), bufsize=0)
        self.proc = proc
        # Drain plugin output without forwarding credentials or corrupting the protocol stream.
        threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True,
                         name=f"config-transform-host-{proc.pid}-stderr").start()
        # PIPE supplies binary streams; Popen's stubs leave them optional.
        channel = Channel(cast(BinaryIO, proc.stdout), cast(BinaryIO, proc.stdin), _reject_request,
                          name=f"config-transform-host[{proc.pid}]").start()
        self.channel = channel
        try:
            channel.call("hello", {}, timeout=30)
        except Exception as exc:
            self.close()
            raise PluginHostUnavailable(f"configuration-only plugin host failed to start: {exc}") from exc
        return channel

    @staticmethod
    def _drain_stderr(proc: subprocess.Popen) -> None:
        if proc.stderr is not None:
            for _line in proc.stderr:
                pass
            proc.stderr.close()

    def transform(self, manifest: PluginManifest, module_name: str, config: dict[str, Any],
                  context: dict[str, str], operation: str) -> tuple[dict[str, Any], bool]:
        response = self._start().call("transform_config", {
            "plugin_key": manifest_key(manifest), "name": manifest.name, "path": manifest.path,
            "module_name": module_name, "entrypoint": manifest.source == "entrypoint",
            "operation": operation, "config": encode(config), "context": context,
        })
        return decode(response["config"], None), response["invoked"]

    def close(self) -> None:
        proc, channel = self.proc, self.channel
        self.proc = self.channel = None
        if channel is not None:
            channel.close("configuration composition finished")
        if proc is not None:
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                from hermes_cli._subprocess_compat import kill_process_tree

                kill_process_tree(proc)
                proc.wait(timeout=3)
