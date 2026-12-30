"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV.

``BaseEnvironment`` and ``environment`` are resolved on first use (PEP 562): config hooks import
``terminal_scope`` while ``tools.results`` is initializing, and importing the environment stack here
would both create a cold import cycle and load execution helpers for light modules."""

import importlib
from typing import TYPE_CHECKING, Any

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

if TYPE_CHECKING:
    from terminal_backends.environment import BaseEnvironment

rebind_loaded_modules(__name__)

__all__ = ["BaseEnvironment"]


def __getattr__(name: str) -> Any:
    if name not in ("BaseEnvironment", "environment"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module("terminal_backends.environment")
    value = module if name == "environment" else module.BaseEnvironment
    globals()[name] = value
    return value
