"""Per-step training metrics from the Trainer's own log (no MLflow needed).

Every checkpoint's trainer_state.json holds `log_history`: every logged step up to that checkpoint. We read it
from the latest checkpoint in the run directory; pruning keeps the final checkpoint, so this still works after
`prune.py`. aggregate.py also copies the rows to reports/training_log.csv so the data outlives the checkpoints.
"""

from __future__ import annotations

import glob
import json
import os
import re

# log_history key -> short name used in CSVs and figures
TRAIN_METRICS = {
    "rewards/accuracy_reward/mean": "train_accuracy",  # outcome correctness, logged for every run (weight 0 in E1)
    "rewards/format_reward/mean": "train_boxed_ratio",  # format reward = non-empty \boxed{} answer
    "rewards/random_reward/mean": "train_random_reward",  # spurious-reward extension only (Bernoulli(0.5))
    "entropy": "entropy",
    "completions/mean_length": "response_length",
    "kl": "kl",
    "completions/clipped_ratio": "clipped_ratio",
    "step_time": "step_time_s",
    "clip_ratio/region_mean": "clip_ratio",  # fraction of tokens where the PPO clip binds (0 when fully on-policy)
    "clip_ratio/low_mean": "clip_low",  # ratio < 1 - eps with negative advantage
    "clip_ratio/high_mean": "clip_high",  # ratio > 1 + eps with positive advantage (Shao et al.'s clipping bias)
}

# Logged only on steps that ran a fresh generation. With steps_per_generation > gradient_accumulation_steps (the
# X1 extension: 2 optimizer steps per generation), TRL logs the reward/completion metrics on the first step of
# each generation batch only. The later steps that reuse the batch log only the loss-side metrics (kl, entropy,
# clip_ratio/*, step_time), and those are the only steps where the clip can bind.
GENERATION_METRICS = ("rewards/accuracy_reward/mean", "completions/mean_length")


def latest_trainer_state(run_dir: str) -> str | None:
    best_step, best_path = -1, None
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json")):
        m = re.search(r"checkpoint-(\d+)", path)
        if m and int(m.group(1)) > best_step:
            best_step, best_path = int(m.group(1)), path
    return best_path


def load_training_log(run_dir: str) -> list[dict]:
    """Rows {step, generated, train_accuracy, train_boxed_ratio, entropy, ...}, one per logged training step.

    Every optimizer step is kept, including steps that reuse an earlier generation batch (those have the
    reward/length columns set to None and `generated` False)."""
    path = latest_trainer_state(run_dir)
    if path is None:
        return []
    with open(path) as f:
        history = json.load(f).get("log_history", [])
    rows = []
    for entry in history:
        # Skip the end-of-training summary entry and anything that is not a per-step training log.
        if "train_runtime" in entry or not any(key in entry for key in TRAIN_METRICS):
            continue
        row = {"step": int(entry["step"]), "generated": any(key in entry for key in GENERATION_METRICS)}
        for key, name in TRAIN_METRICS.items():
            value = entry.get(key)
            row[name] = float(value) if isinstance(value, (int, float)) else None
        rows.append(row)
    rows.sort(key=lambda r: r["step"])
    return rows


def rolling_mean(values: list[float | None], window: int) -> list[float | None]:
    """Trailing mean over the last `window` non-missing values (shorter at the start)."""
    out, buf = [], []
    for v in values:
        if v is not None:
            buf.append(v)
            if len(buf) > window:
                buf.pop(0)
        out.append(sum(buf) / len(buf) if buf else None)
    return out


def summarize_training(rows: list[dict], reward_key: str, window: int = 10, threshold: float = 0.95) -> dict:
    """Headline training numbers for one run. `reward_key` is the metric the run optimizes.

    The first/last windows cover the first and last `window` training *steps* (not log rows), so runs that log
    rewards only every other step are summarized over the same span as the others. The saturation check uses a
    rolling mean over the steps that logged the reward. `clip_ratio_reused` is the mean clip rate over steps that
    reused a generation batch (None if the run has none: fully on-policy, so the clip cannot bind)."""
    if not rows:
        return {}
    last_step = max(r["step"] for r in rows)
    rewarded = [r for r in rows if r[reward_key] is not None]
    reward = rolling_mean([r[reward_key] for r in rewarded], window)
    first_hit = next((r["step"] for r, v in zip(rewarded, reward, strict=True) if v >= threshold), None)
    step_times = [r["step_time_s"] for r in rows if r["step_time_s"] is not None]

    def mean_of(key, subset):
        vals = [r[key] for r in subset if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    first = [r for r in rows if r["step"] <= window]
    last = [r for r in rows if r["step"] > last_step - window]
    reused = [r for r in rows if not r.get("generated", True)]
    return {
        "steps_logged": last_step,
        "reward_metric": reward_key,
        "reward_first10": mean_of(reward_key, first),
        "reward_last10": mean_of(reward_key, last),
        f"first_step_reward_ge_{threshold}": first_hit,
        "entropy_first10": mean_of("entropy", first),
        "entropy_last10": mean_of("entropy", last),
        "length_first10": mean_of("response_length", first),
        "length_last10": mean_of("response_length", last),
        "mean_step_time_s": sum(step_times) / len(step_times) if step_times else None,
        "train_hours": sum(step_times) / 3600 if step_times else None,
        "clip_ratio_reused": mean_of("clip_ratio", reused) if reused else None,
    }
