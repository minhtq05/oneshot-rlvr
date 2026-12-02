"""Build every table and figure for the reproduction report (PLAN.md 4.4 and 7).

    python -m rlvr_trl.eval.aggregate [--outputs outputs] [--report reports] [--runs base,format_dsr_sub,...]

Reads (only the E0-E3 runs by default, so smoke/test runs are left out)
    <outputs>/<run>/eval/checkpoint-<step>/<dataset>/*metrics.json + saved generations (*.jsonl)
    <outputs>/<run>/checkpoint-<latest>/trainer_state.json        (training log; the final ckpt survives pruning)
Writes to <report>/
    summary.md                 all tables below, with notes, ready to paste
    main_results.csv           Tab. 8-style: best-avg + final checkpoint per run, paper rows (+ \\boxed{} ratios)
    per_benchmark_best.csv     best score per benchmark and the step it came from (paper Tab. 9 style)
    matched_step_pi1.csv       1-shot pi1 vs. paper Tab. 15 at the same training steps
    training_summary.csv       reward saturation, entropy, length, seconds/step, GPU hours per run
    post_saturation.csv        test accuracy at train-accuracy saturation vs. final (paper Sec. 3.2.2)
    results_long.csv / results_wide.csv / training_log.csv          raw data behind every figure
    results_summary.png        headline dot plot: ours (final, best-avg) vs. paper
    eval_curves.png            MATH500, 6-benchmark average, MATH500 \\boxed{} ratio vs. step (+ paper Tab. 15)
    eval_benchmarks.png        each of the 6 benchmarks vs. step
    training_curves.png        train accuracy, train \\boxed{} ratio, entropy, length, KL, truncation vs. step
    post_saturation.png        train accuracy vs. test average per outcome-reward run (paper Fig. 2)
    reflection_words.png       % of eval responses with rethink/recheck/recalculate vs. step (paper Fig. 4)
Base-model eval (run_eval_ckpts.sh --base) appears as run "base", step 0. Everything read from outputs/<run>/eval/
is kept by prune.py, so this can be re-run after pruning.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

from rlvr_trl.eval.training_log import TRAIN_METRICS, load_training_log, summarize_training

# dataset dir -> column name, in the paper's Tab. 8 order
BENCHMARKS = {
    "math500": "MATH500",
    "aime24x8": "AIME24",
    "amc23x8": "AMC23",
    "minerva_math": "Minerva",
    "olympiadbench": "Olympiad",
    "aime25x8": "AIME25",
}
COLS = list(BENCHMARKS.values())

# E0, E1, E2, E3, then the spurious-reward extension X1: report order. Missing runs are skipped.
EXPERIMENT_RUNS = ["base", "format_dsr_sub", "pi1_r128", "dsr_sub", "pi1_spurious_clip"]
RUN_LABELS = {
    "base": "E0 base model",
    "format_dsr_sub": "E1 format reward (DSR-sub)",
    "pi1_r128": "E2 1-shot RLVR {π1}",
    "dsr_sub": "E3 full-set RLVR (DSR-sub)",
    "pi1_spurious_clip": "X1 {π1}, random reward + clip",
}
# The reward each run optimizes (for the saturation statistic; only train_accuracy runs enter post-saturation).
OPTIMIZED_REWARD = {"format_dsr_sub": "train_boxed_ratio", "pi1_r128": "train_accuracy", "dsr_sub": "train_accuracy",
                    "pi1_spurious_clip": "train_random_reward"}

# Paper Tab. 8 / Tab. 14 (Qwen2.5-Math-1.5B, best-avg checkpoint of 2000 steps x 128 prompts): accuracy per
# benchmark in COLS order, then Avg.
PAPER = {
    "base": [36.0, 6.7, 28.1, 8.1, 22.2, 4.6, 17.6],
    "format_dsr_sub": [65.0, 8.3, 45.9, 17.6, 29.9, 5.4, 28.7],
    "pi1_r128": [72.8, 15.4, 51.6, 29.8, 33.5, 7.1, 35.0],
    "dsr_sub": [73.6, 17.1, 50.6, 32.4, 33.6, 8.3, 35.9],
}
# Paper Tab. 14: % of evaluation responses containing \boxed{}, same layout.
PAPER_BOXED = {
    "base": [60, 75, 83, 59, 76, 81, 72],
    "format_dsr_sub": [94, 83, 94, 89, 92, 90, 91],
    "pi1_r128": [97, 92, 97, 92, 88, 93, 93],
    "dsr_sub": [100, 99, 100, 99, 99, 100, 99],
}
# Paper Tab. 15: 1-shot pi1, MATH500 accuracy (Qwen-Eval) and \boxed{} ratio at intermediate steps.
PAPER_PI1_BY_STEP = {0: (36.0, 59.6), 20: (53.8, 83.6), 60: (69.8, 97.4), 500: (70.4, 96.6)}


# ----------------------------------------------------------------------------------------------- collection
def _read_metrics(dataset_dir: str) -> float | None:
    files = glob.glob(os.path.join(dataset_dir, "*metrics.json"))
    if not files:
        return None
    with open(sorted(files)[-1]) as f:
        m = json.load(f)
    return float(m.get("total_acc", m["acc"]))


REFLECTION_WORDS = ("rethink", "recheck", "recalculate")  # paper Sec. 3.2.2 / Fig. 4 (right)


def _response_stats(dataset_dir: str) -> dict:
    """From the saved generations: % with a \\boxed{} (paper Tab. 14/15), and how many responses contain a
    reflection word (paper Fig. 4, case-insensitive)."""
    n = boxed = reflect = 0
    for path in glob.glob(os.path.join(dataset_dir, "*.jsonl")):
        with open(path) as f:
            for line in f:
                for out in json.loads(line).get("code", []):
                    n += 1
                    boxed += "\\boxed" in out
                    low = out.lower()
                    reflect += any(w in low for w in REFLECTION_WORDS)
    return {"boxed_ratio": 100.0 * boxed / n if n else None, "reflect_count": reflect if n else None,
            "n_responses": n or None}


def collect(outputs_dir: str, runs: list[str] | None = None) -> list[dict]:
    rows = []
    run_dirs = [os.path.join(outputs_dir, r) for r in runs] if runs else sorted(glob.glob(os.path.join(outputs_dir, "*")))
    for run_dir in run_dirs:
        rows.extend(collect_run(run_dir))
    return rows


def collect_run(run_dir: str) -> list[dict]:
    """Rows for one run, from <run_dir>/eval/checkpoint-<step>/<dataset>/."""
    rows = []
    run = os.path.basename(os.path.normpath(run_dir))
    for ckpt_dir in sorted(glob.glob(os.path.join(run_dir, "eval", "checkpoint-*"))):
        m = re.search(r"checkpoint-(\d+)$", ckpt_dir)
        if not m:
            continue
        step = int(m.group(1))
        for ds, name in BENCHMARKS.items():
            d = os.path.join(ckpt_dir, ds)
            acc = _read_metrics(d)
            if acc is None:
                continue
            rows.append({"run": run, "step": step, "benchmark": name, "acc": acc, **_response_stats(d)})
    return rows


def to_wide(rows: list[dict]) -> dict[tuple[str, int], dict]:
    wide: dict[tuple[str, int], dict] = defaultdict(dict)
    for r in rows:
        wide[(r["run"], r["step"])][r["benchmark"]] = r["acc"]
        wide[(r["run"], r["step"])][f"boxed_{r['benchmark']}"] = r["boxed_ratio"]
        wide[(r["run"], r["step"])][f"_reflect_{r['benchmark']}"] = (r.get("reflect_count"), r.get("n_responses"))
    for rec in wide.values():
        accs = [rec.get(c) for c in COLS]
        rec["Avg"] = sum(accs) / len(accs) if all(a is not None for a in accs) else None
        boxed = [rec.get(f"boxed_{c}") for c in COLS]
        rec["boxed_avg"] = sum(boxed) / len(boxed) if all(b is not None for b in boxed) else None
        # Reflection words: pooled over all responses of the 6 benchmarks (AIME/AMC count all 8 samples).
        pairs = [rec.pop(f"_reflect_{c}", (None, None)) for c in COLS]
        if all(c is not None and n for c, n in pairs):
            rec["reflect_count"] = sum(c for c, _ in pairs)
            rec["reflect_pct"] = 100.0 * rec["reflect_count"] / sum(n for _, n in pairs)
        else:
            rec["reflect_count"] = rec["reflect_pct"] = None
    return dict(wide)


# --------------------------------------------------------------------------------------------------- tables
def _fmt(x, digits=1):
    return "–" if x is None else f"{x:.{digits}f}"


def _md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _write_csv(path: str, headers: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def pick_checkpoints(wide: dict, run: str) -> dict:
    """{'best': step, 'final': step} for a run (best = highest complete 6-benchmark average)."""
    steps = sorted(s for r, s in wide if r == run)
    complete = [s for s in steps if wide[(run, s)]["Avg"] is not None]
    out = {}
    if complete:
        out["best"] = max(complete, key=lambda s: wide[(run, s)]["Avg"])
    if steps:
        out["final"] = steps[-1]
    return out


def main_results(wide: dict, runs: list[str]) -> tuple[list[str], list[list]]:
    headers = ["Run", "Checkpoint", "Step", *COLS, "Avg", "\\boxed{} % MATH500", "\\boxed{} % avg"]
    rows = []
    for run in runs:
        label = RUN_LABELS.get(run, run)
        picks = pick_checkpoints(wide, run)
        kinds = [("base model", picks.get("final"))] if run == "base" else [
            ("best-avg", picks.get("best")), ("final", picks.get("final"))]
        for kind, step in kinds:
            if step is None:
                continue
            rec = wide[(run, step)]
            incomplete = " (incomplete)" if rec["Avg"] is None else ""
            rows.append([label, kind + incomplete, step, *[_fmt(rec.get(c)) for c in COLS], _fmt(rec["Avg"]),
                         _fmt(rec.get("boxed_MATH500")), _fmt(rec["boxed_avg"])])
        if run in PAPER:
            p, b = PAPER[run], PAPER_BOXED[run]
            rows.append([label, "paper (Tab. 8/14)", "–" if run == "base" else "best of 2000",
                         *[f"{v:.1f}" for v in p[:-1]], f"{p[-1]:.1f}",
                         f"{b[0]}", f"{b[-1]}"])
    return headers, rows


def per_benchmark_best(wide: dict, runs: list[str]) -> tuple[list[str], list[list]]:
    headers = ["Run", *COLS, "Avg"]
    rows = []
    for run in runs:
        if run == "base":
            continue
        steps = [s for r, s in wide if r == run]
        if not steps:
            continue
        cells = []
        for col in [*COLS, "Avg"]:
            cand = [(wide[(run, s)][col], s) for s in steps if wide[(run, s)].get(col) is not None]
            cells.append(f"{max(cand)[0]:.1f} (step {max(cand)[1]})" if cand else "–")
        rows.append([RUN_LABELS.get(run, run), *cells])
    return headers, rows


def matched_step_pi1(wide: dict) -> tuple[list[str], list[list]]:
    """Our pi1 run at the paper's Tab. 15 steps (step 0 = base model eval)."""
    headers = ["Paper step", "Paper MATH500", "Paper \\boxed{} %", "Our step", "Our MATH500", "Our \\boxed{} %"]
    ours = {s: wide[(r, s)] for r, s in wide if r == "pi1_r128"}
    if ("base", 0) in wide:
        ours.setdefault(0, wide[("base", 0)])
    if len(ours) <= 1:
        return headers, []
    rows = []
    for step, (acc, boxed) in sorted(PAPER_PI1_BY_STEP.items()):
        # Checkpoints are save_steps apart; only accept one within 10 steps of the paper's step.
        candidates = [s for s in ours if ours[s].get("MATH500") is not None and abs(s - step) <= 10]
        nearest = min(candidates, key=lambda s: (abs(s - step), s)) if candidates else None
        rec = ours.get(nearest, {})
        rows.append([step, f"{acc:.1f}", f"{boxed:.1f}", "–" if nearest is None else nearest,
                     _fmt(rec.get("MATH500")), _fmt(rec.get("boxed_MATH500"))])
    return headers, rows


def training_summary(logs: dict, runs: list[str]) -> tuple[list[str], list[list]]:
    headers = ["Run", "Steps", "Optimized reward", "Reward (first 10 steps)", "Reward (last 10 steps)",
               "First step with 10-step mean ≥ 0.95", "Entropy first→last", "Response length first→last",
               "Seconds/step", "GPU hours", "PPO clip binds, reused-batch steps (% tokens)"]
    rows = []
    for run in runs:
        if run not in OPTIMIZED_REWARD or not logs.get(run):
            continue
        s = summarize_training(logs[run], OPTIMIZED_REWARD[run])
        clip = s["clip_ratio_reused"]
        rows.append([
            RUN_LABELS.get(run, run), s["steps_logged"], OPTIMIZED_REWARD[run], _fmt(s["reward_first10"], 3),
            _fmt(s["reward_last10"], 3), s["first_step_reward_ge_0.95"] if s["first_step_reward_ge_0.95"] else "never",
            f"{_fmt(s['entropy_first10'], 3)} → {_fmt(s['entropy_last10'], 3)}",
            f"{_fmt(s['length_first10'], 0)} → {_fmt(s['length_last10'], 0)}",
            _fmt(s["mean_step_time_s"], 0), _fmt(s["train_hours"], 1),
            "– (on-policy)" if clip is None else _fmt(100 * clip, 2),
        ])
    return headers, rows


def saturation_steps(logs: dict, runs: list[str]) -> dict[str, int | None]:
    """First step where the 10-step mean train accuracy reaches 0.95, for the outcome-reward runs."""
    out = {}
    for run in runs:
        if OPTIMIZED_REWARD.get(run) == "train_accuracy" and logs.get(run):
            out[run] = summarize_training(logs[run], "train_accuracy")["first_step_reward_ge_0.95"]
    return out


def post_saturation(wide: dict, sat: dict[str, int | None]) -> tuple[list[str], list[list]]:
    """Paper Sec. 3.2.2: test accuracy at the first checkpoint after train accuracy saturates vs. the final one."""
    headers = ["Run", "Train acc ≥ 95% at step", "Checkpoint after saturation", "MATH500 there", "Avg there",
               "Final step", "MATH500 final", "Avg final", "Avg gain after saturation"]
    rows = []
    for run, s in sat.items():
        steps = sorted(st for r, st in wide if r == run and wide[(r, st)]["Avg"] is not None)
        if not steps:
            continue
        fin = wide[(run, steps[-1])]
        after = [st for st in steps if s is not None and st >= s]
        if after:
            at = wide[(run, after[0])]
            rows.append([RUN_LABELS.get(run, run), s, after[0], _fmt(at["MATH500"]), _fmt(at["Avg"]), steps[-1],
                         _fmt(fin["MATH500"]), _fmt(fin["Avg"]), f"{fin['Avg'] - at['Avg']:+.1f}"])
        else:
            rows.append([RUN_LABELS.get(run, run), "never", "–", "–", "–", steps[-1], _fmt(fin["MATH500"]),
                         _fmt(fin["Avg"]), "–"])
    return headers, rows


NOTES = """\
**Notes**
- *Best-avg* picks the checkpoint by its score on the test benchmarks themselves (the paper's protocol), so it is
  optimistic; the *final* checkpoint is the unbiased number.
- Paper rows are the best-avg checkpoint of a 2000-step run with 128 prompts × 8 samples per step; ours use
  fewer steps with 32 prompts × 8 samples per step. Compare at matched steps (the π1 table, from paper Tab. 15);
  for π1 every prompt in a batch is the same example, so the step count is the natural axis.
- 6-benchmark average = MATH500, AIME24, AMC23, Minerva, OlympiadBench, AIME25 (AIME/AMC: avg@8 at T=0.6; others
  greedy). All models are evaluated in bf16; the paper evaluated fp32 checkpoints (≈ +2 avg in its Tab. 7).
- \\boxed{} % = share of evaluation responses that contain a `\\boxed{}` answer. It separates format fixing from
  reasoning gains (paper Tab. 14/15).
- Noise: one binomial standard error is ≈ 2 points on MATH500, ≈ 4–8 on AIME24/AIME25/AMC23 (30–40 problems)
  and ≈ 1.8 on the 6-benchmark average, so single-checkpoint gaps below ~2 avg points are within noise; trends
  across several checkpoints are more reliable.
- Single seed (seed 0), as in the paper. Full list of deviations: `rlvr_trl/README.md` § 3.
"""


# ------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--report", default="reports")
    ap.add_argument("--runs", default=",".join(EXPERIMENT_RUNS),
                    help="comma-separated run directories under --outputs (default: E0-E3 only)")
    args = ap.parse_args()
    runs = [r for r in args.runs.split(",") if r]

    rows = collect(args.outputs, runs)
    if not rows:
        raise SystemExit(f"No metrics found for runs {runs} under {args.outputs}/<run>/eval/checkpoint-*/")
    os.makedirs(args.report, exist_ok=True)
    out = lambda name: os.path.join(args.report, name)  # noqa: E731

    # Raw eval data
    long_fields = ["acc", "boxed_ratio", "reflect_count", "n_responses"]
    _write_csv(out("results_long.csv"), ["run", "step", "benchmark", *long_fields],
               [[r["run"], r["step"], r["benchmark"], *[r.get(k) for k in long_fields]]
                for r in sorted(rows, key=lambda r: (runs.index(r["run"]), r["step"], COLS.index(r["benchmark"])))])
    wide = to_wide(rows)
    fields = [*COLS, "Avg", *[f"boxed_{c}" for c in COLS], "boxed_avg", "reflect_count", "reflect_pct"]
    _write_csv(out("results_wide.csv"), ["run", "step", *fields],
               [[run, step, *[wide[(run, step)].get(k) for k in fields]]
                for run, step in sorted(wide, key=lambda k: (runs.index(k[0]), k[1]))])

    # Training logs
    logs = {run: load_training_log(os.path.join(args.outputs, run)) for run in runs if run != "base"}
    names = list(TRAIN_METRICS.values())
    _write_csv(out("training_log.csv"), ["run", "step", "generated", *names],
               [[run, r["step"], int(r["generated"]), *[r[n] for n in names]]
                for run in runs for r in logs.get(run, [])])

    # Tables
    sat = saturation_steps(logs, runs)
    sections = ["# 1-shot RLVR reproduction: results (Qwen2.5-Math-1.5B)\n"]
    tables = [
        ("Main results (paper Tab. 8 format)", "main_results.csv", main_results(wide, runs)),
        ("Best score per benchmark (ours, paper Tab. 9 style)", "per_benchmark_best.csv",
         per_benchmark_best(wide, runs)),
        ("1-shot π1 at matched training steps vs. paper Tab. 15 (MATH500)", "matched_step_pi1.csv",
         matched_step_pi1(wide)),
        ("Training dynamics", "training_summary.csv", training_summary(logs, runs)),
        ("Post-saturation generalization (paper Sec. 3.2.2 / Fig. 2)", "post_saturation.csv",
         post_saturation(wide, sat)),
    ]
    for title, csv_name, (headers, trows) in tables:
        if not trows:
            continue
        _write_csv(out(csv_name), headers, trows)
        sections.append(f"## {title}\n\n{_md_table(headers, trows)}\n")
    sections.append(NOTES)
    summary = "\n".join(sections)
    with open(out("summary.md"), "w") as f:
        f.write(summary)
    print(summary)

    # Figures
    from rlvr_trl.eval import plots

    dot_rows = []
    for run in runs:
        picks = pick_checkpoints(wide, run)
        if not picks:
            continue
        final = wide[(run, picks["final"])]
        best = wide[(run, picks["best"])] if "best" in picks and run != "base" else {}
        paper = dict(zip([*COLS, "Avg"], PAPER[run], strict=True)) if run in PAPER else {}
        dot_rows.append({"run": run, "label": RUN_LABELS.get(run, run), "final": final, "best": best, "paper": paper})
    figures = {
        "results_summary.png": plots.plot_results_summary(dot_rows, out("results_summary.png")),
        "eval_curves.png": plots.plot_eval_curves(wide, out("eval_curves.png")),
        "eval_benchmarks.png": plots.plot_eval_benchmarks(wide, COLS, out("eval_benchmarks.png")),
        "training_curves.png": plots.plot_training_curves(logs, out("training_curves.png")),
        "post_saturation.png": plots.plot_post_saturation(wide, logs, out("post_saturation.png"), sat),
        "reflection_words.png": plots.plot_reflection_words(wide, out("reflection_words.png")),
    }
    for name, ok in figures.items():
        print(f"{'wrote' if ok else 'skipped (no data yet)'} {out(name)}")


if __name__ == "__main__":
    main()
