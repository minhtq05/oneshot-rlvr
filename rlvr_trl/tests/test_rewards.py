"""Reward unit tests (PLAN.md 2.3). Run from the repo root: python -m pytest rlvr_trl/tests -q"""

import importlib.util
from pathlib import Path

import pytest

from rlvr_trl.rewards import RandomReward, accuracy_reward, compute_score, format_reward

ROOT = Path(__file__).resolve().parents[2]


def conv(text):
    """Wrap text the way TRL passes conversational completions."""
    return [{"role": "assistant", "content": text}]


@pytest.mark.parametrize(
    "text,gt,expected",
    [
        ("so V = 12.8. \\boxed{12.8}", "12.8", 1.0),
        ("\\boxed{12.80}", "12.8", 1.0),
        ("\\boxed{\\frac{64}{5}}", "12.8", 1.0),
        ("\\boxed{12.7}", "12.8", 0.0),
        ("The answer is 12.8", "12.8", 0.0),  # no box
        ("\\boxed{12.7} wait, actually \\boxed{12.8}", "12.8", 1.0),  # last box wins
        ("\\boxed{12.8} no, \\boxed{12.7}", "12.8", 0.0),
        ("\\boxed{}", "12.8", 0.0),
        # DSR-sub style LaTeX ground truths
        ("\\boxed{\\frac{3}{7}}", "\\frac{3}{7}", 1.0),
        ("\\boxed{\\dfrac{3}{7}}", "\\frac{3}{7}", 1.0),
        ("\\boxed{3/7}", "\\frac{3}{7}", 1.0),
        ("\\boxed{\\frac{6}{14}}", "\\frac{3}{7}", 0.0),  # unreduced fraction is rejected
        ("\\boxed{\\frac{5}{8}}", "\\dfrac{5}{8}", 1.0),
        ("\\boxed{\\frac{3\\sqrt{2}}{2}}", "\\frac{3\\sqrt{2}}{2}", 1.0),
        ("\\boxed{-\\frac{1}{2}}", "-\\frac{1}{2}", 1.0),
        ("\\boxed{\\frac{40}{9}}", "$\\frac{40}{9}$", 1.0),
        ("\\boxed{4-\\sqrt{3}}", "4- \\sqrt {3}", 1.0),
        ("\\boxed{4+\\sqrt{3}}", "4- \\sqrt {3}", 0.0),
        ("\\boxed{2013}", "2013", 1.0),
        ("\\boxed{2,013}", "2013", 1.0),
    ],
)
def test_accuracy(text, gt, expected):
    assert compute_score(text, gt) == expected
    assert accuracy_reward([conv(text)], [gt]) == [expected]
    assert accuracy_reward([text], [gt]) == [expected]  # plain-text completions too


@pytest.mark.parametrize(
    "text,expected",
    [
        ("\\boxed{12.8}", 1.0),
        ("\\boxed{12.7}", 1.0),  # format reward ignores correctness
        ("\\boxed{x^2 + 1}", 1.0),
        ("The answer is 12.8", 0.0),
        ("\\boxed{}", 0.0),
        ("\\boxed{ }", 0.0),
        ("\\boxed{12.8", 0.0),  # unbalanced braces: verifier cannot parse
    ],
)
def test_format(text, expected):
    assert format_reward([conv(text)]) == [expected]


def test_batch_alignment():
    texts = ["\\boxed{1}", "\\boxed{2}", "no box"]
    assert accuracy_reward([conv(t) for t in texts], ["1", "1", "1"]) == [1.0, 0.0, 0.0]
    assert format_reward([conv(t) for t in texts]) == [1.0, 1.0, 0.0]


def _load_verl_compute_score():
    """Import the paper's deepscaler.compute_score without importing the verl package (which needs ray etc.)."""
    import sys
    import types

    grader_path = ROOT / "verl/verl/utils/reward_score/utils/utils.py"
    ds_path = ROOT / "verl/verl/utils/reward_score/deepscaler.py"
    if not ds_path.exists():
        pytest.skip("verl/ not present")
    spec = importlib.util.spec_from_file_location("verl.utils.reward_score.utils.utils", grader_path)
    grader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grader)
    stubs = {}
    for name in ["verl", "verl.utils", "verl.utils.reward_score", "verl.utils.reward_score.utils"]:
        stubs[name] = sys.modules.get(name)
        sys.modules[name] = types.ModuleType(name)
    sys.modules["verl.utils.reward_score.utils.utils"] = grader
    try:
        spec = importlib.util.spec_from_file_location("deepscaler_ref", ds_path)
        ds = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ds)
    finally:
        for name, mod in stubs.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
        sys.modules.pop("verl.utils.reward_score.utils.utils", None)
    return ds.compute_score


def test_matches_verl_on_prompt_plus_response():
    """Our completion-only score equals verl's score on decode(prompt + response) for the outcome reward."""
    verl_score = _load_verl_compute_score()
    prompt = (
        "<|im_start|>user\nFind V. Let's think step by step and output the final answer within \\boxed{}."
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    cases = [
        ("\\boxed{12.8}", "12.8"),
        ("\\boxed{12.7}", "12.8"),
        ("no box at all", "12.8"),
        ("\\boxed{\\frac{3}{7}}", "\\frac{3}{7}"),
        ("\\boxed{0.5}", "\\frac{1}{2}"),
    ]
    for resp, gt in cases:
        assert compute_score(resp, gt) == verl_score("deepscaler", prompt + resp + "<|im_end|>", gt), resp


# ------------------------------------------------------------------ spurious (random) reward, extension X1
def test_random_reward_ignores_content_and_is_reproducible():
    texts = [conv("\\boxed{12.8}"), conv("garbage"), "plain \\boxed{1}", conv("")] * 64  # 256 completions
    a = RandomReward(prob=0.5, seed=0)(completions=texts, ground_truth=["12.8"] * len(texts))
    b = RandomReward(prob=0.5, seed=0)(completions=list(reversed(texts)))
    assert a == b  # same seed -> same draws, whatever the completions say
    assert set(a) <= {0.0, 1.0} and len(a) == 256
    assert 0.4 < sum(a) / len(a) < 0.6
    assert RandomReward(prob=0.5, seed=1)(completions=texts) != a


def test_random_reward_stream_advances_and_respects_prob():
    r = RandomReward(prob=0.5, seed=0)
    first, second = r(completions=["x"] * 256), r(completions=["x"] * 256)
    assert first != second  # a fresh draw at every training step
    assert RandomReward(prob=0.0)(completions=["x"] * 50) == [0.0] * 50
    assert RandomReward(prob=1.0)(completions=["x"] * 50) == [1.0] * 50
    with pytest.raises(ValueError):
        RandomReward(prob=1.5)


def test_random_reward_name_for_trl_logging():
    import functools

    def get_callable_name(func):  # trl.trainer.utils.get_callable_name (TRL 1.18.2), copied to avoid importing trl
        while isinstance(func, functools.partial):
            func = func.func
        return getattr(func, "__name__", type(func).__name__)

    assert get_callable_name(RandomReward()) == "random_reward"  # -> rewards/random_reward/mean
