#!/bin/bash
# Evaluate checkpoints with the paper's protocol (sh/eval_all_math.sh: aime24/25 & amc23 avg@8 at T=0.6,
# math500/minerva/olympiad greedy; qwen25-math-cot prompt; 3072 max tokens; seed 0).
#
#   bash rlvr_trl/eval/run_eval_ckpts.sh outputs/pi1_r128            # every checkpoint-* in the run, in step order
#   bash rlvr_trl/eval/run_eval_ckpts.sh outputs/pi1_r128 100 200    # only these steps
#   bash rlvr_trl/eval/run_eval_ckpts.sh --base                      # E0: Qwen/Qwen2.5-Math-1.5B -> outputs/base
#   bash rlvr_trl/eval/run_eval_ckpts.sh --prune outputs/pi1_r128    # evaluate all, then delete checkpoint weights
#                                                                    # except best-avg + final (rlvr_trl/eval/prune.py)
#
# Results go to <run_dir>/eval/checkpoint-<step>/<dataset>/. eval_all_math.sh skips datasets that already have a
# metrics.json, so an interrupted sweep can simply be re-run.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EVAL_DIR="$ROOT/rlvr_trl/eval/qwen_eval"
PROMPT_TYPE="qwen25-math-cot"
MAX_TOKENS=3072
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [ ! -d "$EVAL_DIR" ]; then
    echo "Missing $EVAL_DIR. Run: bash rlvr_trl/eval/setup_eval.sh" >&2
    exit 1
fi

eval_one() {  # <model path or HF id> <absolute output dir>
    echo "======== Evaluating $1 -> $2 ========"
    mkdir -p "$2"
    (cd "$EVAL_DIR" && bash sh/eval_all_math.sh "$PROMPT_TYPE" "$1" "$MAX_TOKENS" "$2")
}

if [ "${1:-}" = "--base" ]; then
    MODEL="${BASE_MODEL:-Qwen/Qwen2.5-Math-1.5B}"
    eval_one "$MODEL" "$ROOT/outputs/base/eval/checkpoint-0"
    exit 0
fi

PRUNE=false
if [ "${1:-}" = "--prune" ]; then
    PRUNE=true
    shift
fi

RUN_DIR="$(cd "$1" && pwd)"
shift
if [ $# -gt 0 ]; then
    STEPS=("$@")
else
    STEPS=($(ls -d "$RUN_DIR"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n))
fi
if [ ${#STEPS[@]} -eq 0 ]; then
    echo "No checkpoints found in $RUN_DIR" >&2
    exit 1
fi

for STEP in "${STEPS[@]}"; do
    CKPT="$RUN_DIR/checkpoint-$STEP"
    if [ ! -f "$CKPT/config.json" ]; then
        echo "Skipping $CKPT (no config.json)" >&2
        continue
    fi
    # transformers-5 configs store rope_theta under rope_parameters; transformers 4.45 (eval env) would silently
    # fall back to its default. Checkpoints must carry the base model's config (rlvr_trl/checkpoint_utils.py).
    if ! grep -q '"rope_theta"' "$CKPT/config.json" || grep -q '"rope_parameters"' "$CKPT/config.json"; then
        echo "$CKPT has a transformers-5 config.json. Fix it first (from the repo root, train venv):" >&2
        echo "  python -m rlvr_trl.checkpoint_utils $RUN_DIR" >&2
        exit 1
    fi
    eval_one "$CKPT" "$RUN_DIR/eval/checkpoint-$STEP"
done

if [ "$PRUNE" = true ]; then
    # prune.py refuses (exit 1) if any checkpoint in the run still lacks a complete eval.
    (cd "$ROOT" && PYTHONPATH="$ROOT" python -m rlvr_trl.eval.prune "$RUN_DIR")
fi
