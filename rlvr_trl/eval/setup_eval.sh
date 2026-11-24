#!/bin/bash
# Make a patched copy of the paper's Qwen2.5-Eval harness at rlvr_trl/eval/qwen_eval (One-Shot-RLVR/ stays untouched).
# Run from the repo root inside the *eval* venv:  bash rlvr_trl/eval/setup_eval.sh [--install]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/One-Shot-RLVR/Qwen2.5-Eval/evaluation"
DST="$ROOT/rlvr_trl/eval/qwen_eval"

if [ -d "$DST" ]; then
    echo "$DST already exists; delete it to re-create." >&2
else
    cp -R "$SRC" "$DST"
    (cd "$DST" && patch -p1 < "$ROOT/rlvr_trl/eval/math_eval.patch")
    echo "Patched copy created at $DST"
fi

if [ "${1:-}" = "--install" ]; then
    # Separate venv from training (Python 3.12): Qwen2.5-Eval pins sympy==1.12 / antlr4 4.11.1. With that pin the
    # resolver picks vllm 0.6.3.post1 + torch 2.4.0 (torch >= 2.5 needs sympy >= 1.13); both support Python 3.12.
    python -c 'import sys; v = sys.version_info[:2]; print(f"[setup_eval] python {v[0]}.{v[1]}"); sys.exit(0 if v == (3, 12) else 1)' \
        || echo "[setup_eval] warning: the eval venv is meant to be Python 3.12" >&2
    # Skip flash_attn: vLLM ships its own attention kernels, and pip would try to compile flash-attn from source.
    REQS="$(mktemp)"
    grep -viE '^[[:space:]]*flash[-_]attn' "$DST/requirements.txt" > "$REQS"
    pip install -r "$REQS"
    rm -f "$REQS"
    pip install -e "$DST/latex2sympy"
fi
