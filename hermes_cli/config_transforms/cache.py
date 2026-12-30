"""Retained root-hook descriptors for the native layered caches and protected saves."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hermes_cli.config_backend import ConfigBackend, get_config_backend, keeping_read_base, read_config_doc_readonly
from hermes_cli.config_env_refs import env_snapshot_current
from hermes_cli.home_layout import HomeLayout
from hermes_constants import assert_named_profile_home_live
from home_retirement import per_home

from .errors import ConfigTransformError
from .root import ConfigTransformPass, _HOOKS, dependency_versions
from .runtime import _bypassed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TransformSnapshot:
    candidate: ConfigTransformPass
    native_version: tuple[Any, ...]
    dependencies: tuple[Any, ...] | None
    backend: ConfigBackend
    view: str
    policy: tuple[Any, ...]
    env_snapshot: dict[str, Any]
    stable_version: tuple[Any, ...]

    @property
    def cacheable(self) -> bool:
        return self.dependencies is not None

    def current(self, config_path: Path, view: str, policy: tuple[Any, ...], *, transaction: bool = False) -> bool:
        from hermes_cli.config import _load_config_cache_sig

        candidate = self.candidate
        if (self.view != view or self.policy != policy or self.backend is not get_config_backend()
                or candidate.bypassed != _bypassed()
                or HomeLayout.for_home(config_path.parent).home_key != HomeLayout.for_home(candidate.home).home_key):
            return False
        if not candidate.bypassed:
            assert_named_profile_home_live(candidate.home)
        version_current = (self.stable_version == _load_config_cache_sig(config_path, always_digest=True)
                           if transaction else self.native_version == _load_config_cache_sig(config_path))
        return (
            version_current
            and env_snapshot_current(self.env_snapshot)
            and (candidate.hooks is None or self.dependencies == dependency_versions(candidate.hooks.watch_files))
        )

    def validate(self, config_path: Path, *, operation: str) -> None:
        if not self.current(config_path, self.view, self.policy, transaction=True):
            raise ConfigTransformError("root config_transforms", operation, "configuration inputs changed during transformation")


def _resolve_empty_mapping_kind(config_path: Path, snapshot: TransformSnapshot, unknown: bool,
                                empty_mapping: bool, root_is_mapping: bool | None) -> tuple[bool, bool | None]:
    if unknown and snapshot.candidate.has_callbacks("load"):
        # Raw caching collapses blank YAML and {}; only cold unknown hook inputs need this check.
        document = keeping_read_base(lambda: read_config_doc_readonly(config_path))
        return isinstance(document, dict) and not document, document is None or isinstance(document, dict)
    return empty_mapping, root_is_mapping


# Provenance only: no expanded config or credential values are retained here.
_LAST_GOOD_EMPTY_MAPPINGS: dict[str, tuple[str, TransformSnapshot]] = per_home({})


def _record_last_good_empty_mapping(config_path: Path, snapshot: TransformSnapshot | None, *,
                                    transformed_empty_mapping: bool, backup: bool = True) -> None:
    if not backup or snapshot is None:
        return
    if transformed_empty_mapping:
        home_key = HomeLayout.for_home(snapshot.candidate.home).home_key
        _LAST_GOOD_EMPTY_MAPPINGS[str(config_path)] = (home_key, snapshot)
    else:
        _LAST_GOOD_EMPTY_MAPPINGS.pop(str(config_path), None)


def _last_good_empty_mapping(config_path: Path) -> TransformSnapshot | None:
    retained = _LAST_GOOD_EMPTY_MAPPINGS.get(str(config_path))
    if retained is None:
        return None
    home_key, snapshot = retained
    candidate = snapshot.candidate
    if (snapshot.backend is not get_config_backend() or candidate.bypassed != _bypassed()
            or HomeLayout.for_home(config_path.parent).home_key != home_key
            or os.path.normcase(str(config_path.parent.resolve(strict=False))) != home_key
            or candidate.hooks is None or _HOOKS.get(home_key) is not candidate.hooks):
        return None
    assert_named_profile_home_live(candidate.home)
    return snapshot


def capture_transform(
    config_path: Path, raw: dict[str, Any], native_version: tuple[Any, ...], *,
    view: str, policy: tuple[Any, ...], operation: str = "load", stable_version: tuple[Any, ...] | None = None,
) -> TransformSnapshot:
    from hermes_cli.config import _env_ref_snapshot
    from hermes_cli.config import _load_config_cache_sig

    # Cache keys deliberately settle after two seconds; a transaction fence must not.
    if stable_version is None:
        stable_version = _load_config_cache_sig(config_path, always_digest=True)
    env_snapshot = _env_ref_snapshot(raw)
    candidate = ConfigTransformPass(config_path.parent, raw)
    candidate.prepare("save" if operation == "save" else "load")
    dependencies = dependency_versions(candidate.hooks.watch_files) if candidate.hooks is not None else ()
    if dependencies is None and candidate.hooks is not None and candidate.hooks.watch_files is not None:
        logger.warning("Root config transforms are uncached: a declared input is not a readable file")
    return TransformSnapshot(candidate, native_version, dependencies, get_config_backend(), view, policy, env_snapshot,
                             stable_version)


def cached_transform_current(payload: tuple[Any, ...], config_path: Path, view: str,
                             policy: tuple[Any, ...]) -> bool:
    """A hit checks the retained known inputs only; it never prepares or imports the hook."""
    snapshot = payload[-1] if payload and isinstance(payload[-1], TransformSnapshot) else None
    return snapshot is not None and snapshot.cacheable and snapshot.current(config_path, view, policy)
