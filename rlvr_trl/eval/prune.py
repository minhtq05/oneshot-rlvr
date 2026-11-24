"""Delete evaluated checkpoint weights of a run, keeping the best-avg and the final checkpoint.

    python -m rlvr_trl.eval.prune outputs/pi1_r128 [--dry-run]

Only <run_dir>/checkpoint-<step>/ directories are deleted. Eval results (<run_dir>/eval/, incl. the saved
generations used for the boxed ratio) are never touched, so aggregate.py output is unchanged by pruning.

Refuses to delete anything unless every checkpoint in the run has all 6 benchmark metrics: best-avg is only
well-defined once the whole run is evaluated, and an unevaluated checkpoint would be lost for good.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import shutil

from rlvr_trl.eval.aggregate import COLS, collect_run, to_wide


def plan_prune(run_dir: str) -> tuple[list[int], list[int], int, int]:
    """Returns (steps to delete, steps not fully evaluated, best-avg step, final step)."""
    ckpt_steps = sorted(
        int(m.group(1))
        for d in glob.glob(os.path.join(run_dir, "checkpoint-*"))
        if (m := re.search(r"checkpoint-(\d+)$", d)) and os.path.isdir(d)
    )
    wide = to_wide(collect_run(run_dir))
    evaluated = {step: rec for (_, step), rec in wide.items() if rec["Avg"] is not None}
    missing = [s for s in ckpt_steps if s not in evaluated]
    if not evaluated:
        return [], missing, -1, -1
    best = max(evaluated, key=lambda s: evaluated[s]["Avg"])
    # "final" is the last training step, whether or not its weights are still on disk.
    final = max(set(ckpt_steps) | set(evaluated))
    delete = [s for s in ckpt_steps if s not in (best, final)]
    return delete, missing, best, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    delete, missing, best, final = plan_prune(args.run_dir)
    if missing:
        raise SystemExit(
            f"[prune] refusing: checkpoints {missing} lack a complete eval ({', '.join(COLS)}). "
            f"Run: bash rlvr_trl/eval/run_eval_ckpts.sh {args.run_dir}"
        )
    if best < 0:
        raise SystemExit(f"[prune] nothing evaluated in {args.run_dir}")

    print(f"[prune] {args.run_dir}: keep best-avg checkpoint-{best} and final checkpoint-{final}")
    for step in delete:
        path = os.path.join(args.run_dir, f"checkpoint-{step}")
        if args.dry_run:
            print(f"[prune] would delete {path}")
        else:
            shutil.rmtree(path)
            print(f"[prune] deleted {path}")
    if not delete:
        print("[prune] nothing to delete")


if __name__ == "__main__":
    main()
