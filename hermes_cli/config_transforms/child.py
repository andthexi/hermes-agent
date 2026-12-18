"""PM's credential-minimized root-hook child; no ordinary plugin registration or bootstrap."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

from hermes_cli.plugin_host_wire import Channel, PROTOCOL_VERSION, decode, encode
from hermes_scope import BoundSecrets, push_state

from .dependencies import _DependencyTransformPass


def main() -> int:
    reader_fd = os.dup(0)
    reader = open(reader_fd, "rb")
    writer_fd = os.dup(1)
    writer = open(writer_fd, "wb")
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    os.dup2(2, 1)
    sys.stdin = open(os.devnull, encoding="utf-8-sig")
    sys.stdout = sys.stderr
    home = Path(os.environ["HERMES_HOME"])
    stopped = threading.Event()

    def handle(method: str, params: dict[str, Any], _origin: int | None) -> Any:
        if method == "hello":
            return {"protocol": PROTOCOL_VERSION, "pid": os.getpid()}
        if method != "transform_config":
            raise ValueError(f"unknown root hook request {method!r}")
        raw = decode(params["config"], None)
        candidate = _DependencyTransformPass(home, raw, str(params["profile"]))
        try:
            with push_state(home=home, secrets=BoundSecrets({}, str(home))):
                result, invoked = candidate.apply(raw, "load")
            return {"config": encode(result), "invoked": invoked}
        finally:
            candidate.close()

    channel = Channel(reader, writer, handle, name="config-transform-host",
                      on_close=lambda _reason: stopped.set()).start()
    stopped.wait()
    channel.close("configuration-only host shutdown")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    os._exit(code)
