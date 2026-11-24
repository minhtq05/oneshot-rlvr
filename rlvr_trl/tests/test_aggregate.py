"""Report generation: run filtering, tables, training log, figures. Run: python -m pytest rlvr_trl/tests -q"""

import json
import os
import sys

import pytest

from rlvr_trl.eval import aggregate
from rlvr_trl.eval.aggregate import BENCHMARKS, matched_step_pi1, to_wide, collect

EXPECTED_FILES = [
    "summary.md", "main_results.csv", "per_benchmark_best.csv", "matched_step_pi1.csv", "training_summary.csv",
    "results_long.csv", "results_wide.csv", "training_log.csv",
    "results_summary.png", "eval_curves.png", "eval_benchmarks.png", "training_curves.png",
]


def _eval(root, run, step, acc, skip=()):
    for ds in BENCHMARKS:
        if ds in skip:
            continue
        d = root / run / "eval" / f"checkpoint-{step}" / ds
        d.mkdir(parents=True)
        (d / "x_metrics.json").write_text(json.dumps({"acc": acc, "total_acc": acc}))
        (d / "x.jsonl").write_text(json.dumps({"idx": 0, "code": ["\\boxed{1}"]}) + "\n")


def _train_log(root, run, last_step):
    ck = root / run / f"checkpoint-{last_step}"
    ck.mkdir(parents=True, exist_ok=True)
    hist = [{"step": s, "rewards/accuracy_reward/mean": min(1.0, s / 100), "rewards/format_reward/mean": 1.0,
             "entropy": 0.5, "completions/mean_length": 600.0, "kl": 0.001, "completions/clipped_ratio": 0.0,
             "step_time": 60.0} for s in range(1, last_step + 1)]
    hist.append({"train_runtime": 1.0, "step": last_step})  # end-of-training entry must be ignored
    (ck / "trainer_state.json").write_text(json.dumps({"log_history": hist}))


@pytest.fixture
def outputs(tmp_path):
    root = tmp_path / "outputs"
    _eval(root, "base", 0, 17.0)
    for step, acc in [(50, 25.0), (100, 30.0), (150, 28.0)]:
        _eval(root, "pi1_r128", step, acc)
    _eval(root, "dsr_sub", 50, 26.0)
    _eval(root, "dsr_sub", 100, 31.0, skip=("aime25x8",))  # still being evaluated
    _eval(root, "smoke_pi1", 10, 99.0)  # must never appear in the report
    _train_log(root, "pi1_r128", 150)
    return root


def test_default_runs_exclude_smoke(outputs):
    runs = {r["run"] for r in collect(str(outputs), aggregate.EXPERIMENT_RUNS)}
    assert runs == {"base", "pi1_r128", "dsr_sub"}


def test_tables(outputs):
    wide = to_wide(collect(str(outputs), aggregate.EXPERIMENT_RUNS))
    _, rows = aggregate.main_results(wide, aggregate.EXPERIMENT_RUNS)
    by = {(r[0], r[1]): r for r in rows}
    assert by[("E2 1-shot RLVR {π1}", "best-avg")][2] == 100
    assert by[("E2 1-shot RLVR {π1}", "final")][2] == 150
    assert by[("E3 full-set RLVR (DSR-sub)", "best-avg")][2] == 50  # the incomplete step 100 cannot be best
    assert by[("E3 full-set RLVR (DSR-sub)", "final (incomplete)")][2] == 100
    assert by[("E0 base model", "paper (Tab. 8/14)")][2] == "–"

    _, mrows = matched_step_pi1(wide)
    ours_step = {r[0]: r[3] for r in mrows}
    assert ours_step == {0: 0, 20: "–", 60: 50, 500: "–"}  # only checkpoints within 10 steps are matched


def test_end_to_end_report(outputs, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    report = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--outputs", str(outputs), "--report", str(report)])
    aggregate.main()
    for name in EXPECTED_FILES:
        assert (report / name).exists(), name
    summary = (report / "summary.md").read_text()
    assert "smoke" not in summary and "99.0" not in summary
    log_lines = (report / "training_log.csv").read_text().strip().splitlines()
    assert len(log_lines) == 1 + 150  # header + one row per step, end-of-training entry dropped
    assert os.path.getsize(report / "eval_curves.png") > 10_000
