"""Config transforms: ``composer`` owns detached composition; ``runtime`` adapts native plugins."""

from .composer import ConfigTransformAdapter, ConfigTransformError, compose_config
from .runtime import ConfigTransformPass

CONFIG_TRANSFORMS_VERSION = 1

__all__ = [
    "CONFIG_TRANSFORMS_VERSION", "ConfigTransformAdapter", "ConfigTransformError",
    "ConfigTransformPass", "compose_config",
]
