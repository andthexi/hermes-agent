"""The slow health ratchet gets its own bounded job without dropping guards."""

from pathlib import Path

from scripts import pre_push


def test_health_and_fast_guards_have_independent_budgets_and_exact_commit(tmp_path):
    for name in ("scripts/check", "scripts/code_health/config.py", "scripts/code_health/guard_runner.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    changed = ["scripts/code_health/config.py"]
    jobs, _ = pre_push.plan_checks(tmp_path, changed, "base", "candidate", ruff_cmd=["ruff"], has_js_tools=False)
    check_jobs = [job for job in jobs if str(tmp_path / "scripts/check") in job.argv]
    selectors = [job.argv[job.argv.index("--only") + 1].split(",") for job in check_jobs]
    assert ["health"] in selectors
    assert all(len(names) == 1 for names in selectors if "health" in names)
    names = [name for group in selectors for name in group]
    assert len(names) == len(set(names))
    assert "case-collisions" in names and "shims" in names
    for job in check_jobs:
        assert job.argv[job.argv.index("--commit") + 1] == "candidate"
        assert job.argv[job.argv.index("--base") + 1] == "base"
