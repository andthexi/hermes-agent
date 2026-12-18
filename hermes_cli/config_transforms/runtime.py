from __future__ import annotations

import copy
import contextvars
import os
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import _validate_transform_result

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


def invoke_transform(callback: Any, config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if not callable(callback):
        raise TypeError("transformer must be callable")
    return _validate_transform_result(callback(config, context=context))
