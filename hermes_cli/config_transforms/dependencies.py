"""Composition-local fixed-root hooks for PM's independent dependency selection."""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

from hermes_scope import BoundSecrets, current_scope, push_state

from .errors import ConfigTransformError
from .root import ConfigTransformPass, _RootHooks
from .runtime import _bypassed


class _DependencyTransformPass(ConfigTransformPass):
    """PM binds the native target scope with empty secrets, without profile hydration."""

    def __init__(self, home: Path, raw_config: Mapping[str, Any], profile: str):
        self.home = Path(home)
        self.profile_name = profile
        self.raw_config = copy.deepcopy(dict(raw_config))
        self.bypassed = _bypassed()
        self.hooks = None if self.bypassed else _RootHooks(self.home)

    def _profile(self) -> str:
        return self.profile_name

    def _scope(self):
        current = current_scope()
        if current is None:
            return push_state(home=str(self.home), secrets=BoundSecrets({}, str(self.home)))
        from agent.runtime_scope import bind_state, scope_for_profile
        target = scope_for_profile(self.home)
        if target is not current:
            target = replace(target, owner=current.owner, can_administer=current.can_administer)
        return bind_state(target, secrets={}, hydrate_secrets=False, defer_terminal=True)

    def close(self) -> None:
        if self.hooks is not None:
            namespace = f"_hermes_root_config_transforms_{self.hooks.generation}"
            for name in tuple(sys.modules):
                if name == namespace or name.startswith(f"{namespace}."):
                    sys.modules.pop(name, None)


def compose_dependency_config(home: Path, raw_config: dict[str, Any], *, profile: str) -> dict[str, Any]:
    """Use the original managed-effective isolation policy, never hook output or staged plugin code."""
    from hermes_cli.managed_scope import apply_managed_overlay
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode, refuse_moved_home

    if _bypassed():
        return copy.deepcopy(raw_config)
    if current_scope() is not None:
        from agent.runtime_scope import scope_for_profile
        scope_for_profile(home)
    candidate = _DependencyTransformPass(home, raw_config, profile)
    host = None
    try:
        try:
            refuse_moved_home(home)
            from hermes_cli.home_layout import HomeLayout
            try:
                (HomeLayout.for_home(home).root_home / "config_transforms").lstat()
            except FileNotFoundError:
                return copy.deepcopy(raw_config)
        except (Exception, SystemExit) as exc:
            raise ConfigTransformError("root config_transforms", "load", str(exc)) from exc
        # Native routing/binding failures are not operator hook failures.
        with candidate._scope():
            try:
                policy = apply_managed_overlay(copy.deepcopy(raw_config), strict=True)
                if isolation_mode(policy) == ISOLATION_HOST:
                    from .host import ConfigurationTransformHost
                    host = ConfigurationTransformHost(home, raw_config)
                    result, _ = host.transform(raw_config, profile)
                else:
                    result, _ = candidate.apply(raw_config, "load")
                refuse_moved_home(home)
                return result
            except (Exception, SystemExit) as exc:
                if isinstance(exc, ConfigTransformError):
                    raise
                raise ConfigTransformError("root config_transforms", "load", str(exc)) from exc
    finally:
        if host is not None:
            host.close()
        candidate.close()
