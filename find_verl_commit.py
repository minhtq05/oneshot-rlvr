#!/usr/bin/env python3
"""Find the verl commit that One-Shot-RLVR's vendored copy of verl was taken from.

The One-Shot-RLVR authors copied verl into their repo in their first commit
("init", fa06774) and fixed a missing verl/models/ folder in the next one
("fix models bug", 2dca1fa; a .gitignore rule `models` had excluded it).
Their verl/version/version says 0.2.

Two independent methods, both using git blob hashes (hash of file content,
so equal hash == byte-identical file):

1. Per-file exact-match window (primary, decisive).
   Walk verl's main history (first-parent, oldest -> newest). For every file in
   the snapshot, find the range of commits in which verl had *exactly* that
   content at that path. Files the authors edited match nothing and are listed
   separately; every untouched file constrains the base commit to a window.
   Intersecting all windows gives the base commit (ideally a single commit).

2. Similarity ranking (sanity check).
   For every verl commit on any ref before the cutoff, count snapshot files that
   are byte-identical, then re-rank the top-K by total changed lines. Only paths
   present in the snapshot are scored, so files the authors dropped or never
   vendored don't penalise the true base.

Usage:
    python find_verl_commit.py [--oneshot One-Shot-RLVR] [--verl verl]
                               [--oneshot-rev REV ...] [--top 10]
"""
import argparse
import difflib
import os
import subprocess

# Paths in One-Shot-RLVR that come from verl. The authors' own additions
# (Qwen2.5-Eval/, data/, scripts/, patches/, rlvr.slurm, ...) are excluded.
VERL_PATHS = ("verl/", "tests/", "examples/", "docs/", "docker/", ".github/",
              "setup.py", "pyproject.toml", "requirements.txt", "LICENSE",
              "Notice.txt", ".style.yapf", ".readthedocs.yaml")


def git(repo, *args, text=True):
    return subprocess.run(["git", "-C", repo, *args], check=True,
                          capture_output=True, text=text).stdout


def tree_blobs(repo, rev):
    """Map path -> blob sha for every file in rev under VERL_PATHS."""
    blobs = {}
    for entry in git(repo, "ls-tree", "-r", "-z", rev).split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        _mode, typ, sha = meta.split()
        if typ == "blob" and path.startswith(VERL_PATHS):
            blobs[path] = sha
    return blobs


def describe(repo, commit):
    return git(repo, "show", "-s", "--format=%h  %cI  %s", commit).strip()


def changed_lines(o_repo, a_sha, v_repo, b_sha):
    a = git(o_repo, "cat-file", "-p", a_sha, text=False).decode("utf-8", "replace").splitlines()
    b = git(v_repo, "cat-file", "-p", b_sha, text=False).decode("utf-8", "replace").splitlines() if b_sha else []
    return sum(1 for l in difflib.unified_diff(a, b, lineterm="", n=0)
               if l[:1] in "+-" and not l.startswith(("+++", "---")))


def window_method(snapshot, verl, cutoff):
    commits = git(verl, "rev-list", "--reverse", "--first-parent",
                  f"--before={cutoff}", "origin/main").split()
    trees = [tree_blobs(verl, c) for c in commits]
    lo, hi, lo_why, hi_why = 0, len(commits) - 1, None, None
    unmatched = []
    for path, sha in sorted(snapshot.items()):
        hits = [i for i, t in enumerate(trees) if t.get(path) == sha]
        if not hits:
            unmatched.append(path)
            continue
        if hits[0] > lo:
            lo, lo_why = hits[0], path
        if hits[-1] < hi:
            hi, hi_why = hits[-1], path
    return commits, lo, hi, lo_why, hi_why, unmatched


def ranking_method(snapshot, oneshot, verl, cutoff, top):
    commits = git(verl, "log", "--all", f"--before={cutoff}", "--format=%H").split()
    coarse = []
    for c in commits:
        t = tree_blobs(verl, c)
        same = sum(1 for p, s in snapshot.items() if t.get(p) == s)
        coarse.append((same, c, t))
    coarse.sort(key=lambda x: x[0], reverse=True)
    ranked = []
    for same, c, t in coarse[:top]:
        diff_paths = [p for p, s in snapshot.items() if t.get(p) != s]
        lines = sum(changed_lines(oneshot, snapshot[p], verl, t.get(p)) for p in diff_paths)
        ranked.append((lines, -same, c, same, len(diff_paths)))
    ranked.sort()
    return len(commits), ranked


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oneshot", default=os.path.join(here, "One-Shot-RLVR"))
    ap.add_argument("--verl", default=os.path.join(here, "verl"))
    ap.add_argument("--oneshot-rev", nargs="+", default=["fa06774", "2dca1fa"],
                    help="One-Shot-RLVR commits whose verl files are overlaid "
                         "(later ones win) to form the snapshot")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    snapshot = {}
    for rev in args.oneshot_rev:
        snapshot.update(tree_blobs(args.oneshot, rev))
    last = args.oneshot_rev[-1]
    cutoff = git(args.oneshot, "show", "-s", "--format=%cI", last).strip()
    print(f"Snapshot: One-Shot-RLVR {' + '.join(args.oneshot_rev)}  "
          f"({len(snapshot)} verl files), cutoff {cutoff}\n")

    # ---- Method 1 -------------------------------------------------------
    commits, lo, hi, lo_why, hi_why, unmatched = window_method(snapshot, args.verl, cutoff)
    print(f"[1] Per-file exact-match window over {len(commits)} verl main commits")
    print(f"    earliest possible: #{lo} {describe(args.verl, commits[lo])}")
    print(f"        (first commit with identical {lo_why})")
    print(f"    latest possible:   #{hi} {describe(args.verl, commits[hi])}")
    print(f"        (last commit with identical {hi_why})")
    if lo > hi:
        print("    !! windows do not intersect - snapshot is a mix of commits")
    print(f"    files matching no verl commit (author-modified/added): {len(unmatched)}")
    for p in unmatched:
        print(f"      {p}")

    # ---- Method 2 -------------------------------------------------------
    n, ranked = ranking_method(snapshot, args.oneshot, args.verl, cutoff, args.top)
    print(f"\n[2] Similarity ranking over {n} verl commits (all refs)")
    print(f"    {'rank':>4}  {'identical':>9}  {'files≠':>6}  {'lines≠':>6}  commit")
    for i, (lines, _, c, same, nd) in enumerate(ranked, 1):
        print(f"    {i:>4}  {same:>9}  {nd:>6}  {lines:>6}  {describe(args.verl, c)}")

    best = commits[lo] if lo == hi else ranked[0][2]
    full = git(args.verl, "rev-parse", best).strip()
    print(f"\nBEST MATCH: {full}")
    print(f"  {describe(args.verl, best)}")
    print(f"  git describe: {git(args.verl, 'describe', '--tags', best).strip()}")
    agree = "yes" if ranked[0][2] == full else "NO"
    print(f"  methods agree: {agree}")


if __name__ == "__main__":
    main()
