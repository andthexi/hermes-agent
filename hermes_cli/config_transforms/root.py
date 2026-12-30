"""The operator's fixed root package, loaded once per owning profile until restart."""

from __future__ import annotations

import copy
import importlib.util
import logging
import stat
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, ContextManager, Literal

from hermes_cli.home_layout import HomeLayout
from hermes_constants import assert_named_profile_home_live
from home_retirement import per_home
from utils import file_cache_version

from .errors import ConfigTransformError
from .runtime import _bypassed, bootstrap_reads, invoke_transform

logger = logging.getLogger(__name__)
_MISSING_CALLBACK = object()


@dataclass
class _RootHooks:
    home: Path
    generation: str = field(default_factory=lambda: uuid.uuid4().hex)
    lock: Any = field(default_factory=threading.RLock)
    prepared: bool = False
    module: ModuleType | None = None
    watch_files: tuple[Path, ...] | None = ()
    error: BaseException | None = None

    def prepare(self, raw: Mapping[str, Any], scope: Callable[[], ContextManager[Any]]) -> None:
        with self.lock:
            if self.prepared:
                return
            self.prepared = True
            try:
                self.module = self._import(raw, scope)
            except (Exception, SystemExit) as exc:
                self.error = exc
                raise

    def _import(self, raw: Mapping[str, Any], scope: Callable[[], ContextManager[Any]]) -> ModuleType | None:
        package = HomeLayout.for_home(self.home).root_home / "config_transforms"
        try:
            package.lstat()
        except FileNotFoundError:
            return None
        # Resolve only at preparation: replacing Python or this link needs a restart.
        directory = package.resolve(strict=True)
        source = directory / "__init__.py"
        code = compile(source.read_bytes(), str(source), "exec")
        name = f"_hermes_root_config_transforms_{self.generation}"
        spec = importlib.util.spec_from_file_location(name, source, submodule_search_locations=[str(directory)])
        if spec is None or spec.loader is None:
            raise ImportError("root config_transforms package has no loader")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            with bootstrap_reads(self.home, raw), scope():
                exec(code, module.__dict__)
                self.watch_files = _watch_files(module)
        except (Exception, SystemExit):
            for key in tuple(sys.modules):
                if key == name or key.startswith(f"{name}."):
                    sys.modules.pop(key, None)
            raise
        return module


_HOOKS_LOCK = threading.Lock()


def _release_hooks(hooks: _RootHooks) -> None:
    """Forget only this retired home's generated package, including its relative imports."""
    with hooks.lock:
        name = f"_hermes_root_config_transforms_{hooks.generation}"
        for key in tuple(sys.modules):
            if key == name or key.startswith(f"{name}."):
                sys.modules.pop(key, None)


_HOOKS: dict[str, _RootHooks] = per_home({}, _HOOKS_LOCK, _release_hooks)


def _hooks(home: Path) -> _RootHooks:
    key = HomeLayout.for_home(home).home_key
    with _HOOKS_LOCK:
        hooks = _HOOKS.get(key)
        if hooks is None:
            hooks = _RootHooks(home)
            _HOOKS[key] = hooks
    return hooks


def _watch_files(module: ModuleType) -> tuple[Path, ...] | None:
    declared = getattr(module, "CONFIG_TRANSFORM_WATCH_FILES", None)
    if not isinstance(declared, list) or not all(isinstance(path, str) and path.strip() for path in declared):
        logger.warning("Root config transforms are uncached: CONFIG_TRANSFORM_WATCH_FILES must be a list of file paths")
        return None
    source = module.__file__
    if source is None:
        logger.warning("Root config transforms are uncached: the loaded package has no source path")
        return None
    directory = Path(source).parent
    paths = []
    try:
        for value in declared:
            path = Path(value).expanduser()
            paths.append(path if path.is_absolute() else directory / path)
    except (OSError, RuntimeError, ValueError):
        logger.warning("Root config transforms are uncached: a declared file path cannot be resolved")
        return None
    return tuple(paths)


def dependency_versions(paths: tuple[Path, ...] | None) -> tuple[Any, ...] | None:
    """Version only explicitly declared files; unavailable inputs cannot yield cache hits."""
    if paths is None:
        return None
    versions = []
    for path in paths:
        try:
            st = path.stat()
            if not stat.S_ISREG(st.st_mode):
                return None
            version = file_cache_version(path, st, always_digest=True)
            if str(version[-1]).startswith("<"):
                return None
            versions.append(version)
        except FileNotFoundError:
            versions.append(None)
        except OSError:
            return None
    return tuple(versions)


class ConfigTransformPass:
    """One selected-profile invocation; no ordinary plugin discovery or host dispatch."""

    def __init__(self, home: Path, raw_config: Mapping[str, Any]):
        self.home = Path(home)
        self.raw_config = copy.deepcopy(dict(raw_config))
        self.bypassed = _bypassed()
        self.hooks: _RootHooks | None = None
        self._callbacks: dict[str, Any] = {}
        if not self.bypassed:
            assert_named_profile_home_live(self.home)
            self.hooks = _hooks(self.home)

    def _scope(self):
        from hermes_cli.config_store import _bind_scope_if_available
        return _bind_scope_if_available(self.home)

    def prepare(self, operation: Literal["load", "save"]) -> None:
        if self.hooks is None:
            return
        try:
            self.hooks.prepare(self.raw_config, self._scope)
        except (Exception, SystemExit) as exc:
            raise ConfigTransformError("root config_transforms", operation, str(exc)) from exc
        if self.hooks.error is not None:
            raise ConfigTransformError("root config_transforms", operation, str(self.hooks.error)) from self.hooks.error

    def _resolve_callback(self, operation: Literal["load", "save"]) -> Any:
        """Resolve once per pass while the caller holds the owning execution boundary."""
        callbacks = self.__dict__.setdefault("_callbacks", {})
        if operation not in callbacks:
            hooks = self.hooks
            assert hooks is not None
            callbacks[operation] = getattr(hooks.module, f"transform_config_{operation}", _MISSING_CALLBACK)
        return callbacks[operation]

    def has_callbacks(self, operation: Literal["load", "save"]) -> bool:
        self.prepare(operation)
        if self.hooks is None or self.hooks.module is None:
            return False
        try:
            with self.hooks.lock, bootstrap_reads(self.home, self.raw_config), self._scope():
                return self._resolve_callback(operation) is not _MISSING_CALLBACK
        except (Exception, SystemExit) as exc:
            raise ConfigTransformError("root config_transforms", operation, str(exc)) from exc

    def _profile(self) -> str:
        layout = HomeLayout.for_home(self.home)
        return ("default" if layout.home_key == HomeLayout.root(home=self.home).home_key
                else layout.profile_name or "default")

    def apply(
        self, config: dict[str, Any], operation: Literal["load", "save"], *,
        preserve_keys: set[tuple[str, ...]] | None = None,
        caller_preserve_keys: set[tuple[str, ...]] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        self.prepare(operation)
        result = copy.deepcopy(config)
        if self.hooks is None or self.hooks.module is None:
            return result, False
        context: dict[str, Any] = {"profile": self._profile()}
        if operation == "save":
            context.update(raw_config=copy.deepcopy(self.raw_config), preserve_keys=set(preserve_keys or ()),
                           caller_preserve_keys=set(caller_preserve_keys or ()))
        try:
            with self.hooks.lock, bootstrap_reads(self.home, self.raw_config), self._scope():
                callback = self._resolve_callback(operation)
                if callback is _MISSING_CALLBACK:
                    return result, False
                result = invoke_transform(callback, result, context)
        except (Exception, SystemExit) as exc:
            raise ConfigTransformError("root config_transforms", operation, str(exc)) from exc
        return copy.deepcopy(result), True
