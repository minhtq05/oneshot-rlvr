"""Presentation figures for the reproduction (static PNGs on a light surface, 200 dpi).

Color follows the run, in a fixed categorical order (validated with the dataviz palette checker, all pairs,
light mode): E2 pi1 = slot 1 blue, E3 DSR-sub = slot 2 orange, E1 format = slot 3 aqua. The base model is a
neutral gray reference line. Aqua sits below 3:1 contrast on the surface, so every multi-series panel carries
direct end-of-line labels in addition to the legend, and every figure has a table counterpart in reports/.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from rlvr_trl.eval.training_log import rolling_mean  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e7e6e2"
AXIS = "#b9b8b2"
BASE_GRAY = "#8a8984"

# Fixed run -> color mapping (never re-ordered by which runs are present).
RUN_STYLE = {
    "pi1_r128": {"color": "#2a78d6", "short": "1-shot π1", "label": "E2 1-shot {π1}"},
    "dsr_sub": {"color": "#eb6834", "short": "DSR-sub", "label": "E3 full DSR-sub"},
    "format_dsr_sub": {"color": "#1baf7a", "short": "format", "label": "E1 format reward"},
}
RL_RUNS = ["pi1_r128", "dsr_sub", "format_dsr_sub"]

# Paper Tab. 15: 1-shot RLVR with pi1 on Qwen2.5-Math-1.5B, MATH500 (Qwen-Eval) accuracy and \boxed{} ratio by step.
PAPER_PI1_BY_STEP = {0: (36.0, 59.6), 20: (53.8, 83.6), 60: (69.8, 97.4), 500: (70.4, 96.6)}


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 13, "axes.titleweight": "normal", "axes.labelsize": 11,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 10, "font.size": 11,
        "lines.linewidth": 1.8, "lines.markersize": 5,
    })


def _direct_labels(ax, items, min_gap_frac=0.07):
    """items: [(x, y, text)]. Label each line end on its right, nudged apart vertically, in secondary ink."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda t: t[1])
    # Bottom-up pass spreads labels apart; top-down pass pulls them back under the axis top if they overflowed.
    ys = []
    for _, y, _ in items:
        ys.append(y if not ys or y - ys[-1] >= gap else ys[-1] + gap)
    ceiling = hi - gap / 2
    for i in range(len(ys) - 1, -1, -1):
        limit = ceiling if i == len(ys) - 1 else ys[i + 1] - gap
        ys[i] = min(ys[i], limit)
    # 10 pt clears the line-end marker and an overlaid paper marker at the same step.
    trans = offset_copy(ax.transData, fig=ax.figure, x=10, y=0, units="points")
    for (x, _, text), y_lab in zip(items, ys, strict=True):
        ax.text(x, y_lab, text, transform=trans, va="center", fontsize=9, color=TEXT_2, clip_on=False)


def _finish_labels(axes_ends, xmax):
    """Set every panel's x-range once (0 .. xmax + 14% room for labels), then place the direct labels.

    Done after all panels are drawn: with sharex, a per-panel widening would compound across panels.
    """
    for ax, _ in axes_ends:
        ax.set_xlim(0, xmax * 1.14 if xmax > 0 else 1)
    for ax, ends in axes_ends:
        _direct_labels(ax, ends)


def _series(wide, run, metric, base):
    steps = sorted(s for r, s in wide if r == run and wide[(r, s)].get(metric) is not None)
    xs, ys = list(steps), [wide[(run, s)][metric] for s in steps]
    if xs and base is not None and base.get(metric) is not None and xs[0] != 0:
        xs, ys = [0] + xs, [base[metric]] + ys  # every run starts from the base model
    return xs, ys


def _legend_handles(runs, extra=()):
    handles = [Line2D([], [], color=RUN_STYLE[r]["color"], marker="o", label=RUN_STYLE[r]["label"]) for r in runs]
    return handles + list(extra)


def plot_eval_curves(wide, path) -> bool:
    """MATH500, 6-benchmark average and MATH500 \\boxed{} ratio vs. training step (our Fig. 1 + Tab. 15)."""
    runs = [r for r in RL_RUNS if any(k[0] == r for k in wide)]
    if not runs:
        return False
    _style()
    base = wide.get(("base", 0))
    panels = [("MATH500", "MATH500 accuracy (%)", 0), ("Avg", "6-benchmark average (%)", None),
              ("boxed_MATH500", "MATH500 responses with \\boxed{} (%)", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes_ends, xmax = [], 0
    for ax, (metric, title, paper_idx) in zip(axes, panels, strict=True):
        ends = []
        for run in runs:
            xs, ys = _series(wide, run, metric, base)
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", color=RUN_STYLE[run]["color"])
            ends.append((xs[-1], ys[-1], RUN_STYLE[run]["short"]))
            xmax = max(xmax, xs[-1])
        if base is not None and base.get(metric) is not None:
            ax.axhline(base[metric], color=BASE_GRAY, ls="--", lw=1.2)
        if paper_idx is not None and "pi1_r128" in runs:
            px = sorted(PAPER_PI1_BY_STEP)
            ax.plot(px, [PAPER_PI1_BY_STEP[s][paper_idx] for s in px], ls="none", marker="D", ms=7,
                    mfc=SURFACE, mec=RUN_STYLE["pi1_r128"]["color"], mew=1.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("training step")
        axes_ends.append((ax, ends))
    _finish_labels(axes_ends, xmax)
    extra = [Line2D([], [], color=BASE_GRAY, ls="--", label="E0 base model")]
    if "pi1_r128" in runs:
        extra.append(Line2D([], [], ls="none", marker="D", ms=7, mfc=SURFACE, mec=RUN_STYLE["pi1_r128"]["color"],
                            mew=1.8, label="paper 1-shot π1 (Tab. 15)"))
    fig.legend(handles=_legend_handles(runs, extra), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_eval_benchmarks(wide, cols, path) -> bool:
    """Small multiples: each of the 6 benchmarks vs. training step."""
    runs = [r for r in RL_RUNS if any(k[0] == r for k in wide)]
    if not runs:
        return False
    _style()
    base = wide.get(("base", 0))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    axes_ends, xmax = [], 0
    for ax, col in zip(axes.flat, cols, strict=True):
        ends = []
        for run in runs:
            xs, ys = _series(wide, run, col, base)
            if xs:
                ax.plot(xs, ys, marker="o", color=RUN_STYLE[run]["color"])
                ends.append((xs[-1], ys[-1], RUN_STYLE[run]["short"]))
                xmax = max(xmax, xs[-1])
        if base is not None and base.get(col) is not None:
            ax.axhline(base[col], color=BASE_GRAY, ls="--", lw=1.2)
        ax.set_title(f"{col} (%)", loc="left")
        axes_ends.append((ax, ends))
    _finish_labels(axes_ends, xmax)
    for ax in axes[1]:
        ax.set_xlabel("training step")
    extra = [Line2D([], [], color=BASE_GRAY, ls="--", label="E0 base model")]
    fig.legend(handles=_legend_handles(runs, extra), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_training_curves(logs: dict[str, list[dict]], path, window: int = 10) -> bool:
    """Training dynamics from trainer_state.json: raw per-step values (faint) and a rolling mean."""
    runs = [r for r in RL_RUNS if logs.get(r)]
    if not runs:
        return False
    _style()
    panels = [
        ("train_accuracy", "Train accuracy (outcome reward)"),
        ("train_boxed_ratio", "Train \\boxed{} ratio (format reward)"),
        ("entropy", "Policy entropy (per token)"),
        ("response_length", "Mean response length (tokens)"),
        ("kl", "KL to reference model"),
        ("clipped_ratio", "Truncated at 3072 tokens (fraction)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    axes_ends, xmax = [], 0
    for ax, (key, title) in zip(axes.flat, panels, strict=True):
        ends = []
        for run in runs:
            rows = logs[run]
            xs = [r["step"] for r in rows if r[key] is not None]
            ys = [r[key] for r in rows if r[key] is not None]
            if not xs:
                continue
            color = RUN_STYLE[run]["color"]
            ax.plot(xs, ys, color=color, lw=0.8, alpha=0.25)
            smooth = rolling_mean(ys, window)
            ax.plot(xs, smooth, color=color, lw=1.8)
            ends.append((xs[-1], smooth[-1], RUN_STYLE[run]["short"]))
            xmax = max(xmax, xs[-1])
        ax.set_title(title, loc="left")
        axes_ends.append((ax, ends))
    _finish_labels(axes_ends, xmax)
    for ax in axes[1]:
        ax.set_xlabel("training step")
    extra = [Line2D([], [], color=TEXT_2, lw=0.8, alpha=0.4, label="per step"),
             Line2D([], [], color=TEXT_2, lw=1.8, label=f"{window}-step rolling mean")]
    handles = [Line2D([], [], color=RUN_STYLE[r]["color"], lw=1.8, label=RUN_STYLE[r]["label"]) for r in runs]
    fig.legend(handles=handles + extra, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_results_summary(rows: list[dict], path) -> bool:
    """Dot plot of the headline numbers: ours (final, best-avg) vs. paper, for MATH500 and the 6-benchmark avg.

    rows: [{run, label, final: {MATH500, Avg}, best: {...}, paper: {...}}], in display order (top to bottom).
    """
    if not rows:
        return False
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.8 + 0.75 * len(rows)), sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, metric, title in zip(axes, ["MATH500", "Avg"], ["MATH500 (%)", "6-benchmark average (%)"], strict=True):
        for y, row in zip(ys, rows, strict=True):
            color = RUN_STYLE.get(row["run"], {}).get("color", BASE_GRAY)
            vals = [v for v in (row["final"].get(metric), row["best"].get(metric), row["paper"].get(metric))
                    if v is not None]
            if len(vals) > 1:
                ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            if row["paper"].get(metric) is not None:
                ax.plot(row["paper"][metric], y, marker="o", ms=10, mfc=SURFACE, mec=color, mew=2, zorder=3)
            if row["best"].get(metric) is not None:
                ax.plot(row["best"][metric], y, marker="D", ms=8, color=color, zorder=4, mec=SURFACE, mew=1.5)
            if row["final"].get(metric) is not None:
                ax.plot(row["final"][metric], y, marker="o", ms=9, color=color, zorder=5, mec=SURFACE, mew=1.5)
                ax.annotate(f"{row['final'][metric]:.1f}", (row["final"][metric], y), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=9, color=TEXT_2)
        ax.set_title(title, loc="left", pad=12)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(rows) - 0.3)  # headroom so the top row's value label clears the title
    axes[0].set_yticks(ys, [r["label"] for r in rows])
    axes[0].tick_params(axis="y", length=0, labelsize=11, labelcolor=TEXT)
    legend = [
        Line2D([], [], ls="none", marker="o", ms=9, color=TEXT_2, label="ours, final checkpoint"),
        Line2D([], [], ls="none", marker="D", ms=8, color=TEXT_2, label="ours, best-avg checkpoint"),
        Line2D([], [], ls="none", marker="o", ms=10, mfc=SURFACE, mec=TEXT_2, mew=2,
               label="paper (Tab. 8, best-avg, 2000 steps)"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True
