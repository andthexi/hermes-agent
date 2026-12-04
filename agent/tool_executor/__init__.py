"""Tool-call execution package.

``execution`` owns sequential, concurrent and segmented dispatch; ``names``
owns session-scoped deferred-tool resolution used by validation and dispatch.
"""

from agent.tool_executor.execution import (
    execute_tool_calls_concurrent,
    execute_tool_calls_segmented,
    execute_tool_calls_sequential,
)

__all__ = [
    "execute_tool_calls_concurrent",
    "execute_tool_calls_segmented",
    "execute_tool_calls_sequential",
]
