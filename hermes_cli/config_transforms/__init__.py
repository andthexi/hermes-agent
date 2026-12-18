"""Root-home hooks: ``root`` loads profile-bound code; ``cache`` retains input descriptors.

``runtime`` owns bootstrap/bypass handling; ``errors`` validates synchronous results.
``dependencies``, ``host`` and ``child`` keep PM execution composition-local.
"""

from .errors import ConfigTransformError
from .root import ConfigTransformPass

# Version 2 replaces plugin callbacks with root-home hooks and raw/preserve save context.
CONFIG_TRANSFORMS_VERSION = 2

__all__ = ["CONFIG_TRANSFORMS_VERSION", "ConfigTransformError", "ConfigTransformPass"]
