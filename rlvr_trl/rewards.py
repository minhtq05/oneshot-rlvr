"""Reward functions with TRL's reward-function signature.

`accuracy_reward` reproduces `verl/utils/reward_score/deepscaler.compute_score(use_think=False)`, which
`verl/trainer/main_ppo.py` selects for Qwen models. The one difference: verl scores `decode(prompt + response)`,
we score the completion alone. The prompt's only `\\boxed{}` is empty, so for the outcome reward the two agree
(a response without a box parses to "" in verl, which never matches; here it parses to None -> 0).

`format_reward` is the paper's format baseline (App. C.2.3): 1 if the verifier can parse a final answer from the
model output. It is not in the released code; we apply it to the completion only (see PLAN.md 1.3).

Both functions are passed to every run and selected with `reward_weights`, so each run logs both curves.
"""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager

from rlvr_trl.math_grader import extract_answer, grade_answer_mathd, grade_answer_sympy

# sympy.simplify can, rarely, hang. verl has no guard; one hang would stall a multi-hour run, so we cap each
# grading call. A timeout scores 0, which is what an unparseable answer would get.
GRADE_TIMEOUT_S = 10


class _GradeTimeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: int):
    # SIGALRM only works on the main thread of a Unix process. Elsewhere, run without a limit.
    if seconds <= 0 or threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(signum, frame):
        raise _GradeTimeout()

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _to_text(completion) -> str:
    """TRL passes conversational completions as [{"role": "assistant", "content": ...}], plain ones as str."""
    if isinstance(completion, str):
        return completion
    return "".join(m["content"] for m in completion if isinstance(m.get("content"), str))


def compute_score(solution_str: str, ground_truth) -> float:
    """deepscaler.compute_score with use_think=False, minus the unused data_source / extra_info arguments."""
    model_answer = extract_answer(solution_str)
    if model_answer is None:
        return 0.0

    ground_truths = [ground_truth] if isinstance(ground_truth, (str, float, int)) else list(ground_truth)

    processed_ground_truths = []
    for truth in ground_truths:
        truth = str(truth)
        if "\\boxed" in truth:
            processed_truth = extract_answer(truth)
            if processed_truth is not None:
                processed_ground_truths.append(processed_truth)
        else:
            processed_ground_truths.append(truth)

    if not processed_ground_truths:
        return 0.0

    for truth in processed_ground_truths:
        try:
            with _time_limit(GRADE_TIMEOUT_S):
                is_correct = grade_answer_mathd(model_answer, truth) or grade_answer_sympy(model_answer, truth)
        except _GradeTimeout:
            is_correct = False
        if is_correct:
            return 1.0
    return 0.0


def accuracy_reward(completions, ground_truth, **kwargs) -> list[float]:
    """Outcome reward: 1 if the last \\boxed{} answer in the completion matches the ground truth, else 0."""
    return [compute_score(_to_text(c), gt) for c, gt in zip(completions, ground_truth, strict=True)]


def format_reward(completions, **kwargs) -> list[float]:
    """Format reward: 1 if a non-empty final answer can be parsed from a \\boxed{} in the completion, else 0."""
    rewards = []
    for c in completions:
        ans = extract_answer(_to_text(c))
        rewards.append(1.0 if ans is not None and ans.strip() != "" else 0.0)
    return rewards
