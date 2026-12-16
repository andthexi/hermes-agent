"""Configuration-only transform adapter for PM's independent dependency runtime."""

from __future__ import annotations

import ast
import copy
import sys
import tokenize
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

from hermes_cli.managed_scope import apply_managed_overlay
from hermes_cli.plugin_host_child import _evict_module_tree, _import_plugin
from hermes_cli.plugin_identity import BUNDLED_OWN_DISCOVERY, keyed_identity, tree_key
from hermes_cli.plugin_isolation import ISOLATION_HOST, refuse_moved_home
from hermes_cli.plugins_discovery import (
    discover_entrypoint_manifests, gate_manifest, resolve_manifest_winners, scan_directory,
)
from hermes_cli.plugins_loader import _plugin_home_scope, hermes_fit_error
from hermes_cli.plugins_manifest import PluginManifest, manifest_key, parse_manifest_file, resolve_module_origin
from pm.paths import repo_root
from utils import env_var_enabled

from .composer import compose_config
from .host import ConfigurationTransformHost
from .runtime import _bypassed, _isolation, _possible_export, _selection, invoke_transform


def _manifests(home: Path, installing: Path | None, staged: Path | None) -> list[PluginManifest]:
    manifests = scan_directory(repo_root() / "plugins", "bundled", skip_names=set(BUNDLED_OWN_DISCOVERY))
    manifests.extend(scan_directory(home / "plugins", "user"))
    if installing is not None and staged is not None and installing.is_relative_to(home / "plugins"):
        manifests = [m for m in manifests if not m.path or Path(m.path).resolve() != installing.resolve()]
        manifest_file = next((staged / name for name in ("plugin.yaml", "plugin.yml")
                              if (staged / name).is_file()), None)
        if manifest_file is not None:
            relative = installing.relative_to(home / "plugins")
            prefix = relative.parent.as_posix() if len(relative.parts) > 1 else ""
            manifest = parse_manifest_file(manifest_file, staged, "user", prefix)
            if manifest is not None:
                manifests.append(replace(manifest, key=tree_key(prefix, installing.name, manifest.name),
                                         path=str(installing)))
    if env_var_enabled("HERMES_ENABLE_PROJECT_PLUGINS"):
        manifests.extend(scan_directory(Path.cwd() / ".hermes" / "plugins", "project"))
    directory_keys = {manifest_key(m) for m in manifests}
    manifests.extend(m for m in discover_entrypoint_manifests() if manifest_key(m) not in directory_keys)
    return manifests


@dataclass(frozen=True)
class _DependencyTransformAdapter:
    manifest: PluginManifest
    source: PluginManifest
    home: Path
    keys: frozenset[str]
    module_name: str
    host: ConfigurationTransformHost | None = None

    @property
    def plugin(self) -> str:
        return manifest_key(self.manifest)

    def eligible(self, selection: Mapping[str, Any]) -> bool:
        with _plugin_home_scope(self.home):
            enabled, disabled = _selection(apply_managed_overlay(copy.deepcopy(dict(selection)), strict=True))
            return (gate_manifest(self.manifest, disabled, set(enabled), self.keys,
                                  plugins_dir=self.home / "plugins").action == "load"
                    and not hermes_fit_error(self.source))

    def _may_export(self, operation: str) -> bool:
        name = f"transform_config_{operation}"
        try:
            origin = (resolve_module_origin(str(self.source.path).partition(":")[0])
                      if self.source.source == "entrypoint" else Path(cast(str, self.source.path)) / "__init__.py")
            if origin is None:
                return True
            with tokenize.open(str(origin)) as source:
                return _possible_export(ast.parse(source.read()), name)
        except (OSError, UnicodeError, SyntaxError, ValueError):
            return True

    def invoke(self, config: dict[str, Any], selection: Mapping[str, Any], *, context: dict[str, str],
               operation: Literal["load", "save"]) -> tuple[dict[str, Any], bool]:
        refuse_moved_home(self.home)
        if not self._may_export(operation):
            return config, False
        if self.host is not None and self.source.source != "bundled":
            return self.host.transform(self.source, self.module_name, config, context, operation)
        with _plugin_home_scope(self.home):
            refuse_moved_home(self.home)
            target = _import_plugin({"path": self.source.path, "name": self.source.name,
                                     "entrypoint": self.source.source == "entrypoint",
                                     "module_name": self.module_name})
            if callable(target):
                target = sys.modules.get(target.__module__)
            if target is None:
                raise ImportError("plugin entry point has no module")
            name = f"transform_config_{operation}"
            if not hasattr(target, name):
                return config, False
            return invoke_transform(getattr(target, name), config, context), True


def compose_dependency_config(home: Path, raw_config: dict[str, Any], *, profile: str,
                              installing: Path | None = None, staged: Path | None = None) -> dict[str, Any]:
    """Recompute from the explicit raw roster; never register plugins or hydrate profile env."""
    enabled, _disabled = _selection(raw_config)
    if not enabled or _bypassed():
        return copy.deepcopy(raw_config)
    with _plugin_home_scope(home):
        refuse_moved_home(home)
        winners = resolve_manifest_winners(_manifests(home, installing, staged))
    keys = frozenset(winners)
    with _plugin_home_scope(home):
        host = ConfigurationTransformHost(home, raw_config) if _isolation(raw_config) == ISOLATION_HOST else None
    adapters = []
    visited = set()
    namespace = f"hermes_plugins.pm_{uuid.uuid4().hex}"
    for name in enabled:
        for key, manifest in winners.items():
            if key in visited or name not in keyed_identity(key, manifest.name, keys):
                continue
            visited.add(key)
            source = (replace(manifest, path=str(staged))
                      if installing is not None and staged is not None and manifest.path
                      and Path(manifest.path).resolve() == installing.resolve() else manifest)
            if manifest.portable or manifest.kind not in {"standalone", "standard"}:
                continue
            if source.source != "entrypoint" and (not source.path or not (Path(source.path) / "__init__.py").is_file()):
                continue
            adapters.append(_DependencyTransformAdapter(manifest, source, home, keys,
                                                         f"{namespace}.{key.replace('/', '__').replace('-', '_')}", host))
    try:
        result, _applied = compose_config(raw_config, adapters, context={"profile": profile})
        return result
    finally:
        if host is not None:
            host.close()
        _evict_module_tree(namespace)
