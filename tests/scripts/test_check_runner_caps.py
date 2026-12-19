"""Check runners execute every job without overlapping memory-heavy children."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts import pre_push

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("runner", ["check", "pre-push"])
def test_jobs_are_serial_and_failures_do_not_hide_later_results(runner, tmp_path, monkeypatch, capsys):
    """Hold the first child at the process-launch seam while observing sibling launches."""
    first_started = threading.Event()
    sibling_started = threading.Event()
    release = threading.Event()
    seen: list[str] = []
    lock = threading.Lock()

    def child(label):
        with lock:
            seen.append(label)
        if label == "first":
            first_started.set()
            assert release.wait(10)
        else:
            sibling_started.set()
        return 1 if label == "first" else 0

    if runner == "pre-push":
        push_jobs = [pre_push.CheckJob(label, (), tmp_path) for label in ("first", "second", "third")]
        monkeypatch.setattr(pre_push, "_run_job", lambda job, env=None: (job, child(job.label), "diagnostic", 0.0))
        invoke = lambda: pre_push._execute_jobs(push_jobs)
    else:
        loader = importlib.machinery.SourceFileLoader("_check_serial_jobs", str(REPO / "scripts/check"))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        assert spec is not None
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, loader.name, mod)
        loader.exec_module(mod)
        jobs = {label: mod._Job([label], tmp_path) for label in ("first", "second", "third")}
        monkeypatch.setattr(mod, "_run", lambda job: (child(job.argv[0]), "diagnostic"))
        invoke = lambda: mod._run_jobs(jobs)

    with ThreadPoolExecutor(max_workers=1) as controller:
        future = controller.submit(invoke)
        try:
            assert first_started.wait(10)
            assert not sibling_started.wait(2), "a sibling launched while the first checker was blocked"
        finally:
            release.set()
        result = future.result(timeout=10)
    assert seen == ["first", "second", "third"]
    if runner == "pre-push":
        assert result == 1
        assert "FAILED: first" in capsys.readouterr().out
    else:
        assert result == {"first": (1, "diagnostic"), "second": (0, "diagnostic"), "third": (0, "diagnostic")}
