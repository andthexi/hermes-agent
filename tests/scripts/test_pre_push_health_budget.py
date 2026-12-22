"""The slow health ratchet gets its own bounded job without dropping guards."""

import pytest

from scripts import pre_push


@pytest.mark.parametrize("full_shims", [False, True], ids=["scoped-shims", "whole-tree-shims"])
def test_health_and_fast_guards_have_independent_budgets_and_exact_commit(tmp_path, full_shims):
    for name in ("scripts/check", "scripts/code_health/config.py", "scripts/code_health/guard_runner.py",
                 "scripts/move/generate_shims.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    changed = ["scripts/code_health/config.py"]
    if full_shims:
        changed.append(".gitattributes")
    jobs, _ = pre_push.plan_checks(tmp_path, changed, "base", "candidate", ruff_cmd=["ruff"], has_js_tools=False)
    check_jobs = [job for job in jobs if str(tmp_path / "scripts/check") in job.argv]
    scoped_jobs = [job for job in jobs if str(tmp_path / "scripts/code_health/guard_runner.py") in job.argv]
    selectors = [job.argv[job.argv.index("--only") + 1].split(",") for job in check_jobs]
    scoped_selectors = [job.argv[job.argv.index("--only") + 1].split(",") for job in scoped_jobs]
    assert ["health"] in selectors
    assert all(len(names) == 1 for names in selectors if "health" in names)
    names = [name for group in selectors + scoped_selectors for name in group]
    assert len(names) == len(set(names))
    assert "case-collisions" in names and "shims" in names
    if full_shims:
        assert "shims" in [name for group in selectors for name in group]
        assert scoped_jobs == []
    else:
        assert "shims" not in [name for group in selectors for name in group]
        assert len(scoped_jobs) == 1 and scoped_selectors == [["shims"]]
        scoped_argv = scoped_jobs[0].argv
        assert scoped_argv[scoped_argv.index("--root") + 1] == str(tmp_path)
        assert scoped_argv[scoped_argv.index("--") + 1:] == tuple(changed)
    for job in check_jobs:
        assert job.argv[job.argv.index("--commit") + 1] == "candidate"
        assert job.argv[job.argv.index("--base") + 1] == "base"
