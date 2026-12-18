"""Validation and failure attribution for synchronous operator root hooks."""

from __future__ import annotations

import inspect
from typing import Any


class ConfigTransformError(RuntimeError):
    def __init__(self, source: str, operation: str, reason: str):
        self.source = source
        self.operation = operation
        super().__init__(f"{source} config {operation} transformation failed: {reason}")


def _validate_transform_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        if inspect.iscoroutine(result):
            result.close()
        raise TypeError("transformer must synchronously return a config dict")
    return result
