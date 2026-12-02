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
    "post_saturation.csv",
    "results_summary.png", "eval_curves.png", "eval_benchmarks.png", "training_curves.png",
    "post_saturation.png", "reflection_words.png",
]


def _eval(root, run, step, acc, skip=(), code=("\\boxed{1}",)):
    for ds in BENCHMARKS:
        if ds in skip:
            continue
        d = root / run / "eval" / f"checkpoint-{step}" / ds
        d.mkdir(parents=True)
        (d / "x_metrics.json").write_text(json.dumps({"acc": acc, "total_acc": acc}))
        (d / "x.jsonl").write_text(json.dumps({"idx": 0, "code": list(code)}) + "\n")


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
    for step, acc in [(50, 25.0), (100, 30.0)]:
        _eval(root, "pi1_r128", step, acc)
    # 2 responses per benchmark, one with a reflection word (case-insensitive) and no \\boxed{}
    _eval(root, "pi1_r128", 150, 28.0, code=("\\boxed{1}", "Let me ReCheck: 2"))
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


def test_reflection_and_post_saturation(outputs):
    wide = to_wide(collect(str(outputs), aggregate.EXPERIMENT_RUNS))
    assert wide[("pi1_r128", 100)]["reflect_pct"] == 0.0
    assert wide[("pi1_r128", 150)]["reflect_count"] == 6  # one per benchmark
    assert wide[("pi1_r128", 150)]["reflect_pct"] == 50.0
    assert wide[("pi1_r128", 150)]["boxed_avg"] == 50.0
    assert wide[("dsr_sub", 100)]["reflect_pct"] is None  # a benchmark is missing

    from rlvr_trl.eval.training_log import load_training_log
    logs = {"pi1_r128": load_training_log(str(outputs / "pi1_r128"))}
    sat = aggregate.saturation_steps(logs, aggregate.EXPERIMENT_RUNS)
    assert set(sat) == {"pi1_r128"} and 95 <= sat["pi1_r128"] <= 100  # 10-step mean of min(1, s/100)
    _, rows = aggregate.post_saturation(wide, sat)
    (row,) = rows
    assert row[2] == 100 and row[5] == 150 and row[-1] == "-2.0"


def test_spurious_run_in_report(outputs, tmp_path, monkeypatch):
    """The random-reward extension run is reported, summarized on its random reward, and kept out of the
    post-saturation table (it does not optimize accuracy)."""
    pytest.importorskip("matplotlib")
    for step, acc in [(50, 20.0), (100, 21.0)]:
        _eval(outputs, "pi1_spurious_clip", step, acc)
    ck = outputs / "pi1_spurious_clip" / "checkpoint-100"
    ck.mkdir(parents=True)
    # As TRL logs it with 2 optimizer steps per generation: odd steps generate (reward/length metrics, ratio = 1,
    # clip 0); even steps reuse the batch and log only loss-side metrics, where the clip can bind.
    hist = []
    for s in range(1, 101):
        entry = {"step": s, "loss": 0.0, "entropy": 0.6, "kl": 0.001}
        if s % 2:
            entry.update({"rewards/accuracy_reward/mean": 0.1, "rewards/format_reward/mean": 0.8,
                          "rewards/random_reward/mean": 0.5, "completions/mean_length": 700.0,
                          "completions/clipped_ratio": 0.0, "step_time": 90.0, "clip_ratio/region_mean": 0.0})
        else:
            entry.update({"step_time": 30.0, "clip_ratio/region_mean": 0.02, "clip_ratio/low_mean": 0.005,
                          "clip_ratio/high_mean": 0.015})
        hist.append(entry)
    hist.append({"train_runtime": 1.0, "train_loss": 0.0, "step": 100})
    (ck / "trainer_state.json").write_text(json.dumps({"log_history": hist}))

    from rlvr_trl.eval.training_log import load_training_log, summarize_training
    rows = load_training_log(str(outputs / "pi1_spurious_clip"))
    assert len(rows) == 100 and [r["generated"] for r in rows[:2]] == [True, False]  # reused-batch steps kept
    assert rows[1]["clip_high"] == 0.015 and rows[1]["train_random_reward"] is None
    s = summarize_training(rows, "train_random_reward")
    assert s["steps_logged"] == 100
    assert s["train_hours"] == pytest.approx(100 * 60.0 / 3600)  # both steps of each generation are counted
    assert s["clip_ratio_reused"] == pytest.approx(0.02)  # mean over reused-batch steps only
    assert s["reward_first10"] == pytest.approx(0.5)  # 5 rewarded steps in the first 10

    report = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["aggregate", "--outputs", str(outputs), "--report", str(report)])
    aggregate.main()
    summary = (report / "summary.md").read_text()
    assert "X1 {π1}, random reward + clip" in summary
    training = (report / "training_summary.csv").read_text()
    assert "train_random_reward" in training and "0.500" in training
    assert "2.00" in training  # clip rate on reused-batch steps, in %
    assert "– (on-policy)" in training  # pi1_r128 takes one step per generation
    log = (report / "training_log.csv").read_text().strip().splitlines()
    assert log[0].startswith("run,step,generated,") and sum("pi1_spurious_clip" in line for line in log) == 100
    assert "random reward" not in (report / "post_saturation.csv").read_text()
