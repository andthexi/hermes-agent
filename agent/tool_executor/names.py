"""Session-scoped tool names and deferred bridge validation."""

from __future__ import annotations

import json
from typing import Optional

from tools.context import current_exact_tool_scope


def _tool_search_scoped_names(agent) -> frozenset:
    """Resolve the deferrable tools visible to the agent's current session."""
    try:
        from tools import schemas as tool_schemas
        from tools import deferral as _ts
    except Exception:
        return frozenset()
    try:
        return _ts.scoped_deferrable_names(tool_schemas.get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or [])
    except Exception:
        return frozenset()


def _unwrap_tool_search_call(
    agent, function_name: str, function_args: dict, *, flatten_probe: bool = False
) -> tuple[str, dict, Optional[str]]:
    """Resolve a deferred bridge call after enforcing the session's tool grants."""
    scope_block: Optional[str] = None
    try:
        from tools import deferral as _ts
        if function_name != _ts.TOOL_CALL_NAME:
            return function_name, function_args, None
        from tools.calls import _resolve_parked_bridge_call
        parked = _resolve_parked_bridge_call(
            _ts, function_args, getattr(agent, "enabled_toolsets", None),
            getattr(agent, "disabled_toolsets", None),
        )
        if parked is not None:
            result, _underlying = parked
            return function_name, function_args, json.loads(result)["error"] if result is not None else None
        underlying, underlying_args, err = _ts.resolve_underlying_call(function_args)
        if err or not underlying:
            return function_name, function_args, err
        if underlying == _ts.CONNECTOR_BATCH_SENTINEL:
            # Connector entries enforce exact grants individually in their dispatcher.
            return function_name, function_args, None
        exact_scope = current_exact_tool_scope()
        if exact_scope is not None and underlying not in exact_scope:
            return function_name, function_args, f"Tool name {underlying!r} is outside this task's exact tool grant."
        if underlying not in _tool_search_scoped_names(agent):
            return function_name, function_args, _ts.scope_block_reason(underlying)
        scope_block = _ts.validate_deferred_call_args(underlying, underlying_args)
        if scope_block is None:
            return underlying, underlying_args, None
        if flatten_probe:
            probe = json.loads(scope_block)
            scope_block = (
                f"{probe.get('error', '')} Parameters schema: "
                f"{json.dumps(probe.get('parameters', {}), ensure_ascii=False)}. "
                f"{probe.get('hint', '')}"
            ).strip()
    except Exception:
        pass
    return function_name, function_args, scope_block
