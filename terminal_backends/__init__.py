"""Hermes execution environment backends: one BaseEnvironment ABC for running shell commands
in a specific context (local, Docker, SSH, Modal direct/Nous-managed, Daytona, Vercel Sandbox;
plugin backends register through ``agent.terminal_env_registry``). ``terminal_tool._create_environment``
selects the backend from TERMINAL_ENV.

BaseEnvironment is lazy: config hooks import terminal_scope while tools.results is initializing;
loading execution/output code here would import its not-yet-defined truncation helpers again.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from hermes_agent.compat.loaded_modules import rebind_loaded_modules

if TYPE_CHECKING:
    from terminal_backends.environment import BaseEnvironment

rebind_loaded_modules(__name__)

__all__ = ["BaseEnvironment"]


def __getattr__(name: str) -> type[BaseEnvironment]:
    if name != "BaseEnvironment":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from terminal_backends.environment import BaseEnvironment  # health: allow PLC0415 -- cold config-hook import cycle

    globals()[name] = BaseEnvironment
    return BaseEnvironment
