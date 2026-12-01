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
}


def latest_trainer_state(run_dir: str) -> str | None:
    best_step, best_path = -1, None
    for path in glob.glob(os.path.join(run_dir, "checkpoint-*", "trainer_state.json")):
        m = re.search(r"checkpoint-(\d+)", path)
        if m and int(m.group(1)) > best_step:
            best_step, best_path = int(m.group(1)), path
    return best_path


def load_training_log(run_dir: str) -> list[dict]:
    """Rows {step, train_accuracy, train_boxed_ratio, entropy, ...}, one per logged training step."""
    path = latest_trainer_state(run_dir)
    if path is None:
        return []
    with open(path) as f:
        history = json.load(f).get("log_history", [])
    rows = []
    for entry in history:
        if "rewards/accuracy_reward/mean" not in entry:  # skips the end-of-training summary entry
            continue
        row = {"step": int(entry["step"])}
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
    """Headline training numbers for one run. `reward_key` is the metric the run optimizes."""
    if not rows:
        return {}
    steps = [r["step"] for r in rows]
    reward = rolling_mean([r[reward_key] for r in rows], window)
    first_hit = next((s for s, v in zip(steps, reward, strict=True) if v is not None and v >= threshold), None)
    step_times = [r["step_time_s"] for r in rows if r["step_time_s"] is not None]

    def mean_of(key, sl):
        vals = [r[key] for r in rows[sl] if r[key] is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "steps_logged": steps[-1],
        "reward_metric": reward_key,
        "reward_first10": mean_of(reward_key, slice(0, window)),
        "reward_last10": mean_of(reward_key, slice(-window, None)),
        f"first_step_reward_ge_{threshold}": first_hit,
        "entropy_first10": mean_of("entropy", slice(0, window)),
        "entropy_last10": mean_of("entropy", slice(-window, None)),
        "length_first10": mean_of("response_length", slice(0, window)),
        "length_last10": mean_of("response_length", slice(-window, None)),
        "mean_step_time_s": sum(step_times) / len(step_times) if step_times else None,
        "train_hours": sum(step_times) / 3600 if step_times else None,
    }
