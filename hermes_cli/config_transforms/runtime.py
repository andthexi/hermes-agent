from __future__ import annotations

import ast
import copy
import contextvars
import inspect
import os
import sys
import tokenize
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from .composer import ConfigTransformError, _validate_transform_result, compose_config

if TYPE_CHECKING:
    from hermes_cli.plugins_manifest import PluginManifest


_BOOTSTRAP_READ: contextvars.ContextVar[tuple[Path, dict[str, Any]] | None] = contextvars.ContextVar(
    "config_transform_bootstrap_read", default=None)


@contextmanager
def bootstrap_reads(home: Path, config: Mapping[str, Any]):
    token = _BOOTSTRAP_READ.set((Path(home).resolve(), copy.deepcopy(dict(config))))
    try:
        yield
    finally:
        _BOOTSTRAP_READ.reset(token)


def bootstrap_config(home: Path | None = None) -> dict[str, Any] | None:
    from hermes_constants import get_hermes_home

    bound = _BOOTSTRAP_READ.get()
    if bound is None or Path(home or get_hermes_home()).resolve() != bound[0]:
        return None
    return copy.deepcopy(bound[1])


def _selection(config: Mapping[str, Any]) -> tuple[list[str], set[str]]:
    section = config.get("plugins")
    section = section if isinstance(section, Mapping) else {}
    enabled = section.get("enabled")
    disabled = section.get("disabled")
    return (
        [value for value in enabled if isinstance(value, str)] if isinstance(enabled, list) else [],
        {value for value in disabled if isinstance(value, str)} if isinstance(disabled, list) else set(),
    )


def _isolation(config: Mapping[str, Any]) -> str:
    from hermes_cli.managed_scope import apply_managed_overlay
    from hermes_cli.plugin_isolation import isolation_mode

    return isolation_mode(apply_managed_overlay(copy.deepcopy(dict(config))))


def _bypassed() -> bool:
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli import _early_recovery
    from hermes_cli.config_backend import user_config_ignored
    from hermes_cli.plugins_discovery import plugin_discovery_suppressed

    return (
        user_config_ignored()
        or os.environ.get("HERMES_SAFE_MODE", "").strip().lower() in {"1", "true", "yes", "on"}
        or worker_config_snapshot() is not None
        or plugin_discovery_suppressed()
        or _early_recovery._should_skip_external_secret_sources()
    )


def _possible_export(tree: ast.AST, name: str) -> bool:
    dynamic = {"exec", "eval", "globals", "locals", "setattr"}
    pending = [(tree, True)]
    while pending:
        node, module_binding = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if module_binding and node.name in {name, "__getattr__"}:
                return True
            pending.extend((value, module_binding) for value in node.decorator_list + node.args.defaults)
            pending.extend((value, module_binding) for value in node.args.kw_defaults if value is not None)
            continue
        if isinstance(node, ast.ClassDef):
            pending.extend((value, module_binding) for value in node.decorator_list + node.bases + node.keywords)
            pending.extend((value, False) for value in node.body)
            continue
        if isinstance(node, ast.Lambda):
            pending.extend((value, module_binding) for value in node.args.defaults)
            pending.extend((value, module_binding) for value in node.args.kw_defaults if value is not None)
            continue
        if isinstance(node, ast.Name) and (
            node.id in dynamic or module_binding and node.id == name and isinstance(node.ctx, ast.Store)
        ):
            return True
        if isinstance(node, ast.Attribute) and node.attr in dynamic:
            return True
        if isinstance(node, ast.alias) and (node.name in dynamic or module_binding and (node.asname or node.name) in {name, "*"}):
            return True
        pending.extend((value, module_binding) for value in ast.iter_child_nodes(node))
    return False


class ConfigTransformPass:
    def __init__(self, home: Path, raw_config: Mapping[str, Any]):
        self.home = Path(home)
        self.raw_config = copy.deepcopy(dict(raw_config))
        self._manager: Any = None
        self._candidates: list[Any] | None = None
        self._keys: frozenset[str] = frozenset()

    def _resolve_candidates(self) -> list[Any]:
        if self._candidates is not None:
            return self._candidates
        self._candidates = []
        enabled, _disabled = _selection(self.raw_config)
        if not enabled or _bypassed():
            return self._candidates
        from hermes_cli.plugin_identity import keyed_identity
        from hermes_cli.plugins import get_plugin_manager
        from hermes_cli.plugins_discovery import (
            collect_directory_manifests, discover_entrypoint_manifests, resolve_manifest_winners,
        )
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.plugins_manifest import manifest_key

        with _plugin_home_scope(self.home):
            self._manager = get_plugin_manager()
            manifests = collect_directory_manifests(self.home)
            directory_keys = {manifest_key(manifest) for manifest in manifests}
            manifests.extend(manifest for manifest in discover_entrypoint_manifests()
                             if manifest_key(manifest) not in directory_keys)
            winners = resolve_manifest_winners(manifests)
        self._keys = frozenset(winners)
        visited: set[str] = set()
        for name in enabled:
            for key, manifest in winners.items():
                if key in visited or name not in keyed_identity(key, manifest.name, self._keys):
                    continue
                visited.add(key)
                if manifest.portable or manifest.kind not in {"standalone", "standard"}:
                    continue
                if manifest.source != "entrypoint" and (
                    not manifest.path or not (Path(manifest.path) / "__init__.py").is_file()
                ):
                    continue
                self._candidates.append(manifest)
                self._manager._config_transform_manifests[manifest_key(manifest)] = manifest
        return self._candidates

    def _eligible(self, manifest: Any, config: Mapping[str, Any]) -> bool:
        from hermes_cli.managed_scope import apply_managed_overlay
        from hermes_cli.plugins_discovery import gate_manifest
        from hermes_cli.plugins_loader import hermes_fit_error

        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self.home):
            enabled, disabled = _selection(apply_managed_overlay(copy.deepcopy(dict(config))))
            verdict = gate_manifest(manifest, disabled, set(enabled), self._keys)
            return verdict.action == "load" and not hermes_fit_error(manifest)

    def _module(self, manifest: Any) -> Any:
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.plugins_manifest import manifest_key

        key = manifest_key(manifest)
        manager = self._manager
        with manager._config_transform_lock, _plugin_home_scope(manager.owner_home):
            module = manager._config_transform_modules.get(key)
            if module is None:
                loaded = manager._plugins.get(key)
                module = loaded.module if loaded is not None and loaded.enabled else None
            if module is None:
                if manifest.source == "entrypoint":
                    target = manager._load_entrypoint_module(manifest)
                    module = target if inspect.ismodule(target) else sys.modules.get(target.__module__)
                else:
                    module = manager._predeclared_modules.get(key)
                    if module is None:
                        module = manager._load_directory_module(manifest)
                if module is None:
                    raise ImportError("plugin entry point has no module")
                manager._predeclared_modules[key] = module
            manager._config_transform_modules[key] = module
            return module

    def _may_export(self, manifest: Any, operation: str) -> bool:
        from hermes_cli.plugins_manifest import manifest_key, resolve_module_origin

        key = manifest_key(manifest)
        module = self._manager._config_transform_modules.get(key)
        if module is None:
            loaded = self._manager._plugins.get(key)
            module = loaded.module if loaded is not None and loaded.enabled else None
        name = f"transform_config_{operation}"
        if module is not None and not isinstance(module, str):
            return hasattr(module, name)
        try:
            origin = (resolve_module_origin(str(manifest.path).partition(":")[0])
                      if manifest.source == "entrypoint" else Path(manifest.path) / "__init__.py")
            if origin is None:
                return True
            with tokenize.open(str(origin)) as source:
                tree = ast.parse(source.read())
        except (OSError, UnicodeError, SyntaxError, ValueError):
            return True
        return _possible_export(tree, name)

    def has_callbacks(self, operation: Literal["load", "save"]) -> bool:
        from hermes_cli.plugin_isolation import ISOLATION_HOST
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.plugins_manifest import manifest_key

        candidates = self._resolve_candidates()
        with _plugin_home_scope(self.home):
            isolated = _isolation(self.raw_config) == ISOLATION_HOST if candidates else False
        for manifest in candidates:
            if not self._eligible(manifest, self.raw_config):
                continue
            try:
                with _plugin_home_scope(self._manager.owner_home):
                    if not self._may_export(manifest, operation):
                        continue
                    if manifest.source != "bundled" and isolated:
                        with bootstrap_reads(self.home, self.raw_config):
                            _, available = self._manager._plugin_host().transform_config(
                                manifest, self.raw_config, operation, bootstrap_config=self.raw_config, probe=True)
                    else:
                        available = hasattr(self._module(manifest), f"transform_config_{operation}")
                if available:
                    return True
            except (Exception, SystemExit) as exc:
                raise ConfigTransformError(manifest_key(manifest), operation, str(exc)) from exc
        return False

    def apply(self, config: dict[str, Any], operation: Literal["load", "save"]) -> tuple[dict[str, Any], bool]:
        from hermes_cli.plugin_isolation import ISOLATION_HOST
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_cli.plugins_manifest import manifest_key

        candidates = self._resolve_candidates()
        with _plugin_home_scope(self.home):
            isolated = _isolation(self.raw_config) == ISOLATION_HOST if candidates else False
            context = {}
            if candidates:
                from hermes_cli.profiles import get_active_profile_name
                context = {"profile": get_active_profile_name()}
        adapters = [_NativeTransformAdapter(self, manifest, manifest_key(manifest), isolated)
                    for manifest in candidates]
        return compose_config(
            config, adapters, context=context, operation=operation,
            selection=self.raw_config if operation == "save" else None,
        )


@dataclass(frozen=True)
class _NativeTransformAdapter:
    transform_pass: ConfigTransformPass
    manifest: PluginManifest
    plugin: str
    isolated: bool

    def eligible(self, selection: Mapping[str, Any]) -> bool:
        return self.transform_pass._eligible(self.manifest, selection)

    def invoke(
        self,
        config: dict[str, Any],
        selection: Mapping[str, Any],
        *,
        context: dict[str, str],
        operation: Literal["load", "save"],
    ) -> tuple[dict[str, Any], bool]:
        from hermes_cli.plugins_loader import _plugin_home_scope

        candidate = self.transform_pass
        with _plugin_home_scope(candidate._manager.owner_home):
            if not candidate._may_export(self.manifest, operation):
                return config, False
            if self.manifest.source != "bundled" and self.isolated:
                with bootstrap_reads(candidate.home, selection):
                    return candidate._manager._plugin_host().transform_config(
                        self.manifest, config, operation, bootstrap_config=selection)
            module = candidate._module(self.manifest)
            callback = getattr(module, f"transform_config_{operation}", None)
            if callback is None and not hasattr(module, f"transform_config_{operation}"):
                return config, False
            return invoke_transform(callback, config, context), True


def invoke_transform(callback: Any, config: dict[str, Any], context: dict[str, str]) -> dict[str, Any]:
    if not callable(callback):
        raise TypeError("transformer must be callable")
    return _validate_transform_result(callback(config, context=context))
