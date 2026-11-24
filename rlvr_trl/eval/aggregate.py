"""Aggregate Qwen2.5-Eval outputs into the report table, curves and boxed ratios (PLAN.md 4.4).

    python -m rlvr_trl.eval.aggregate [--outputs outputs] [--report reports]

Reads   <outputs>/<run>/eval/checkpoint-<step>/<dataset>/*metrics.json  (and the saved *.jsonl generations)
Writes  <report>/results_long.csv     run, step, benchmark, acc, boxed_ratio
        <report>/results_wide.csv     one row per (run, step) with the 6 benchmarks + avg
        <report>/summary.md           Tab. 8-style table: best-avg and final checkpoint per run, paper numbers
        <report>/curves.png           MATH500 and 6-benchmark average vs. step (needs matplotlib)
Base-model eval (run_eval_ckpts.sh --base) appears as run "base", step 0.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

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

RUN_LABELS = {
    "base": "E0 base",
    "format_dsr_sub": "E1 format (DSR-sub)",
    "pi1_r128": "E2 1-shot {pi1}",
    "dsr_sub": "E3 full DSR-sub",
}

# Paper Tab. 8, best-avg checkpoint (Qwen2.5-Math-1.5B, 2000-step schedule, batch 128).
PAPER = {
    "base": [36.0, 6.7, 28.1, 8.1, 22.2, 4.6, 17.6],
    "format_dsr_sub": [65.0, 8.3, 45.9, 17.6, 29.9, 5.4, 28.7],
    "pi1_r128": [72.8, 15.4, 51.6, 29.8, 33.5, 7.1, 35.0],
    "dsr_sub": [73.6, 17.1, 50.6, 32.4, 33.6, 8.3, 35.9],
}


def _read_metrics(dataset_dir: str) -> float | None:
    files = glob.glob(os.path.join(dataset_dir, "*metrics.json"))
    if not files:
        return None
    with open(sorted(files)[-1]) as f:
        m = json.load(f)
    return float(m.get("total_acc", m["acc"]))


def _boxed_ratio(dataset_dir: str) -> float | None:
    """Fraction of generations that contain a \\boxed{} (paper Tab. 14)."""
    files = [f for f in glob.glob(os.path.join(dataset_dir, "*.jsonl"))]
    n = boxed = 0
    for path in files:
        with open(path) as f:
            for line in f:
                sample = json.loads(line)
                for out in sample.get("code", []):
                    n += 1
                    boxed += "\\boxed" in out
    return 100.0 * boxed / n if n else None


def collect(outputs_dir: str) -> list[dict]:
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(outputs_dir, "*"))):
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
            rows.append({"run": run, "step": step, "benchmark": name, "acc": acc, "boxed_ratio": _boxed_ratio(d)})
    return rows


def to_wide(rows: list[dict]) -> dict[tuple[str, int], dict]:
    wide: dict[tuple[str, int], dict] = defaultdict(dict)
    for r in rows:
        wide[(r["run"], r["step"])][r["benchmark"]] = r["acc"]
        wide[(r["run"], r["step"])][f"boxed_{r['benchmark']}"] = r["boxed_ratio"]
    for rec in wide.values():
        accs = [rec.get(c) for c in COLS]
        rec["Avg"] = sum(accs) / len(accs) if all(a is not None for a in accs) else None
        boxed = [rec.get(f"boxed_{c}") for c in COLS]
        rec["boxed_avg"] = sum(boxed) / len(boxed) if all(b is not None for b in boxed) else None
    return dict(wide)


def _fmt(x):
    return "–" if x is None else f"{x:.1f}"


def summarize(wide: dict) -> str:
    runs = sorted({run for run, _ in wide}, key=lambda r: list(RUN_LABELS).index(r) if r in RUN_LABELS else 99)
    header = "| Run | Ckpt | Step | " + " | ".join(COLS) + " | **Avg** | Boxed % (MATH500 / avg) |"
    lines = [header, "|" + "---|" * (len(COLS) + 5)]
    for run in runs:
        steps = sorted(s for r, s in wide if r == run)
        complete = [s for s in steps if wide[(run, s)]["Avg"] is not None]
        picks = []
        if complete:
            best = max(complete, key=lambda s: wide[(run, s)]["Avg"])
            picks.append(("best-avg", best))
            if run != "base":
                picks.append(("final", steps[-1]))
        else:
            picks.append(("final (incomplete)", steps[-1]))
        label = RUN_LABELS.get(run, run)
        for kind, s in picks:
            rec = wide[(run, s)]
            lines.append(
                f"| {label} | {kind} | {s} | "
                + " | ".join(_fmt(rec.get(c)) for c in COLS)
                + f" | **{_fmt(rec['Avg'])}** | {_fmt(rec.get('boxed_MATH500'))} / {_fmt(rec['boxed_avg'])} |"
            )
        if run in PAPER:
            p = PAPER[run]
            lines.append(
                f"| {label} | paper (Tab. 8) | – | " + " | ".join(f"{v:.1f}" for v in p[:-1]) + f" | **{p[-1]:.1f}** | |"
            )
    note = (
        "\n\nBest-avg selects the checkpoint on the test benchmarks themselves (the paper's protocol), so it is "
        "optimistic; the final checkpoint is the honest number. Paper rows use 2000 steps x 128 prompts; ours use "
        "fewer steps x 32 prompts (see README).\n"
    )
    return "\n".join(lines) + note


def plot(wide: dict, path: str) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    base = wide.get(("base", 0))
    for ax, metric in zip(axes, ["MATH500", "Avg"]):
        for run in ["format_dsr_sub", "pi1_r128", "dsr_sub"]:
            steps = sorted(s for r, s in wide if r == run and wide[(r, s)].get(metric) is not None)
            if not steps:
                continue
            xs, ys = steps, [wide[(run, s)][metric] for s in steps]
            if base and base.get(metric) is not None:
                xs, ys = [0] + xs, [base[metric]] + ys
            ax.plot(xs, ys, marker="o", label=RUN_LABELS[run])
        if base and base.get(metric) is not None:
            ax.axhline(base[metric], color="gray", ls=":", label="E0 base")
        ax.set_title(metric if metric != "Avg" else "6-benchmark average")
        ax.set_xlabel("training step")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--report", default="reports")
    args = ap.parse_args()

    rows = collect(args.outputs)
    if not rows:
        raise SystemExit(f"No metrics found under {args.outputs}/*/eval/checkpoint-*/")
    os.makedirs(args.report, exist_ok=True)

    with open(os.path.join(args.report, "results_long.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "step", "benchmark", "acc", "boxed_ratio"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["run"], r["step"], COLS.index(r["benchmark"]))))

    wide = to_wide(rows)
    fields = ["run", "step", *COLS, "Avg", *[f"boxed_{c}" for c in COLS], "boxed_avg"]
    with open(os.path.join(args.report, "results_wide.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for (run, step), rec in sorted(wide.items()):
            w.writerow({"run": run, "step": step, **{k: rec.get(k) for k in fields[2:]}})

    summary = summarize(wide)
    with open(os.path.join(args.report, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)
    if plot(wide, os.path.join(args.report, "curves.png")):
        print(f"wrote {args.report}/curves.png")
    else:
        print("matplotlib not installed; skipped curves.png")


if __name__ == "__main__":
    main()
