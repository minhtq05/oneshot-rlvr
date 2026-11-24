"""Reward unit tests (PLAN.md 2.3). Run from the repo root: python -m pytest rlvr_trl/tests -q"""

import importlib.util
from pathlib import Path

import pytest

from rlvr_trl.rewards import accuracy_reward, compute_score, format_reward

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
