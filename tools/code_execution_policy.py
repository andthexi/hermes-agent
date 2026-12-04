"""Shared exact-grant policy for helpers exposed to execute_code cells."""

from __future__ import annotations

from tools.context import current_exact_tool_scope

SANDBOX_ALLOWED_TOOLS = frozenset({
    "web_search", "web_extract", "read_file", "write_file", "search_files", "patch", "terminal",
})


def sandbox_tools_for(enabled_tools: list[str] | None) -> frozenset[str]:
    """Select sandbox helpers, preserving ``None`` as the legacy all-tools default."""
    selected = SANDBOX_ALLOWED_TOOLS if enabled_tools is None else set(enabled_tools)
    return intersect_sandbox_helpers(selected)


def intersect_sandbox_helpers(helpers) -> frozenset[str]:
    """Intersect an explicit helper set with the sandbox surface and task grant."""
    selected = set(helpers) & SANDBOX_ALLOWED_TOOLS
    exact_scope = current_exact_tool_scope()
    if exact_scope is not None:
        selected &= exact_scope
    return frozenset(selected)
