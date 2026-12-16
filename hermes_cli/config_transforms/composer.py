"""Detached config composition; discovery and callback execution belong to adapters."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Iterable, Mapping
from typing import Any, Literal, Protocol


class ConfigTransformError(RuntimeError):
    def __init__(self, plugin: str, operation: str, reason: str):
        self.plugin = plugin
        self.operation = operation
        super().__init__(f"Plugin '{plugin}' config {operation} transformation failed: {reason}")


class ConfigTransformAdapter(Protocol):
    """One resolved candidate, with eligibility and execution owned by the caller."""

    @property
    def plugin(self) -> str: ...

    def eligible(self, selection: Mapping[str, Any]) -> bool: ...

    def invoke(
        self,
        config: dict[str, Any],
        selection: Mapping[str, Any],
        *,
        context: dict[str, str],
        operation: Literal["load", "save"],
    ) -> tuple[dict[str, Any], bool]:
        """Return the config and whether a callback was present and invoked."""
        ...


def _validate_transform_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("transformer must synchronously return a config dict")
    return result


def compose_config(
    config: dict[str, Any],
    transforms: Iterable[ConfigTransformAdapter],
    *,
    context: Mapping[str, str],
    operation: Literal["load", "save"] = "load",
    selection: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Compose an explicit, already-resolved ordered roster without profile bootstrap.

    The roster is frozen before dispatch; adapters apply identity/disabled/compatibility
    gates to the current selection. Each invoked replacement feeds pending candidates.
    ``selection`` supplies the original raw activation for a native save; loads start
    from ``config``. The bool retains native applied-status handling for missing callbacks.
    """
    candidates = tuple(transforms)
    result = copy.deepcopy(config)
    current_selection = result if selection is None else copy.deepcopy(dict(selection))
    profile_context = dict(context)
    ran = False
    for adapter in candidates:
        if not adapter.eligible(current_selection):
            continue
        try:
            replacement, invoked = adapter.invoke(
                result, current_selection, context=dict(profile_context), operation=operation,
            )
            result = _validate_transform_result(replacement)
            ran = ran or invoked
            if invoked:
                current_selection = result
        except (Exception, SystemExit) as exc:
            if isinstance(exc, ConfigTransformError):
                raise
            raise ConfigTransformError(adapter.plugin, operation, str(exc)) from exc
    # A replacement may be an adapter-owned mapping rather than the detached input.
    return copy.deepcopy(result), ran
