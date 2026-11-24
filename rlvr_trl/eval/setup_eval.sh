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
    # Separate venv from training: Qwen2.5-Eval pins sympy==1.12 / antlr4 4.11.1.
    pip install -r "$DST/requirements.txt"
    pip install -e "$DST/latex2sympy"
fi
