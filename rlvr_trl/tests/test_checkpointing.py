"""bf16 checkpoint conversion and post-eval pruning. Run: python -m pytest rlvr_trl/tests -q"""

import json
import os

import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from rlvr_trl.checkpoint_utils import BASE_METADATA_FILES, fetch_base_metadata, prepare_checkpoint
from rlvr_trl.eval.aggregate import BENCHMARKS
from rlvr_trl.eval.prune import main as prune_main
from rlvr_trl.eval.prune import plan_prune


def _tiny_fp32_checkpoint(path):
    cfg = Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    model.save_pretrained(path)
    return model


def test_bf16_conversion_matches_cast(tmp_path):
    ckpt = tmp_path / "checkpoint-50"
    model = _tiny_fp32_checkpoint(ckpt)
    size_before = os.path.getsize(ckpt / "model.safetensors")

    saved = prepare_checkpoint(str(ckpt), base_files=None, bf16=True)

    assert saved > 0
    assert os.path.getsize(ckpt / "model.safetensors") < 0.6 * size_before
    assert json.load(open(ckpt / "config.json"))["dtype"] == "bfloat16"
    reloaded = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto")
    assert reloaded.dtype == torch.bfloat16
    ref = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
    for k, v in reloaded.state_dict().items():
        assert torch.equal(v, ref[k]), k  # bit-identical to casting the fp32 weights
    assert prepare_checkpoint(str(ckpt), base_files=None, bf16=True) == 0  # idempotent


def test_restore_base_metadata(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    for name in BASE_METADATA_FILES:
        (base / name).write_text(f"base {name}")
    ckpt = tmp_path / "checkpoint-50"
    _tiny_fp32_checkpoint(ckpt)
    (ckpt / "chat_template.jinja").write_text("v5 extra")
    weights_before = (ckpt / "model.safetensors").stat().st_size

    prepare_checkpoint(str(ckpt), base_files=fetch_base_metadata(str(base)), bf16=True)

    for name in BASE_METADATA_FILES:
        assert (ckpt / name).read_text() == f"base {name}"
    assert not (ckpt / "chat_template.jinja").exists()
    assert (ckpt / "model.safetensors").stat().st_size < 0.6 * weights_before  # weights converted, not replaced
    assert not list(ckpt.glob("*.tmp"))


def test_fetch_base_metadata_requires_all_files(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        fetch_base_metadata(str(tmp_path))


def _fake_run(root, ckpt_steps, eval_avgs, incomplete=()):
    run = root / "pi1_r128"
    for s in ckpt_steps:
        (run / f"checkpoint-{s}").mkdir(parents=True)
        (run / f"checkpoint-{s}" / "model.safetensors").write_bytes(b"x")
    for s, avg in eval_avgs.items():
        for ds in BENCHMARKS:
            if s in incomplete and ds == "aime25x8":
                continue
            d = run / "eval" / f"checkpoint-{s}" / ds
            d.mkdir(parents=True)
            (d / "test_x_metrics.json").write_text(json.dumps({"acc": avg, "total_acc": avg}))
    return run


def test_prune_keeps_best_and_final(tmp_path, monkeypatch):
    run = _fake_run(tmp_path, [50, 100, 150, 200], {50: 20.0, 100: 30.0, 150: 25.0, 200: 28.0})
    delete, missing, best, final = plan_prune(str(run))
    assert (best, final, missing, delete) == (100, 200, [], [50, 150])

    monkeypatch.setattr("sys.argv", ["prune", str(run)])
    prune_main()
    assert sorted(p.name for p in run.glob("checkpoint-*")) == ["checkpoint-100", "checkpoint-200"]
    assert len(list((run / "eval").glob("checkpoint-*"))) == 4  # eval results untouched
    prune_main()  # re-running is a no-op
    assert sorted(p.name for p in run.glob("checkpoint-*")) == ["checkpoint-100", "checkpoint-200"]


def test_prune_refuses_when_eval_incomplete(tmp_path, monkeypatch):
    run = _fake_run(tmp_path, [50, 100, 150], {50: 20.0, 100: 30.0, 150: 25.0}, incomplete=(150,))
    monkeypatch.setattr("sys.argv", ["prune", str(run)])
    with pytest.raises(SystemExit):
        prune_main()
    assert len(list(run.glob("checkpoint-*"))) == 3  # nothing deleted


def test_prune_refuses_when_checkpoint_unevaluated(tmp_path, monkeypatch):
    run = _fake_run(tmp_path, [50, 100, 150], {50: 20.0, 100: 30.0})
    monkeypatch.setattr("sys.argv", ["prune", str(run)])
    with pytest.raises(SystemExit):
        prune_main()
    assert len(list(run.glob("checkpoint-*"))) == 3


def test_prune_dry_run(tmp_path, monkeypatch):
    run = _fake_run(tmp_path, [50, 100, 150], {50: 20.0, 100: 30.0, 150: 25.0})
    monkeypatch.setattr("sys.argv", ["prune", str(run), "--dry-run"])
    prune_main()
    assert len(list(run.glob("checkpoint-*"))) == 3
