"""Baseline and candidate scans cannot overlap inside a memory-limited worker."""

import sys
from pathlib import Path

from scripts.ci import lint_baseline
from tests.ci.lint_baseline.helpers import _git, _init_repo, _make_fake_tools


def test_ty_gate_serializes_full_scans_and_keeps_both_diagnostics(tmp_path, monkeypatch):
    repo, base = _init_repo(tmp_path / "source")
    (repo / "pkg/mod.py").write_text("NEW = 1  # PLANTED_TY\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-am", "new diagnostic")
    tools = tmp_path / "tools"
    tools.mkdir()
    _, ty_bin = _make_fake_tools(tools)
    source = tools / "fakebin/fake-ty.py"
    lock, log = tmp_path / "scan.lock", tmp_path / "scans.txt"
    code = source.read_text(encoding="utf-8")
    guard = f'''import os, time
from pathlib import Path
_lock = Path({str(lock)!r})
_fd = os.open(_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
with Path({str(log)!r}).open("a", encoding="utf-8") as _log:
    _log.write(str(Path.cwd()) + "\\n")
time.sleep(0.3)
'''
    source.write_text(code.replace("import json, pathlib, sys\n", "import json, pathlib, sys\n" + guard)
                      + "\nos.close(_fd)\n_lock.unlink()\n", encoding="utf-8")
    real_run_ty = lint_baseline._run_ty
    monkeypatch.setattr(lint_baseline, "_run_ty", lambda cwd, files, _bin, **kwargs:
                        real_run_ty(cwd, files, [sys.executable, str(source)], **kwargs))

    # The subprocess seam supplies deterministic diagnostics. The real gate, Git
    # worktree, full-scan selection, comparison and cleanup all remain exercised.
    assert lint_baseline.main(["--repo", str(repo), "--ty-bin", ty_bin,
                               "ty-gate", "--base", base, "--head", "HEAD"]) == 1
    scans = [Path(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(scans) == 2
    assert repo in scans
    assert any(path != repo for path in scans)
    assert not lock.exists()
