"""Local driver for the Claude Code CLI BixBench harness (claude_harness.py).

Runs one or more capsules on THIS machine using the local `claude` CLI in headless print
mode, billed against the Claude Code SUBSCRIPTION (not the Anthropic API — no key is set).
Writes gradable trajectories to study_runs/<run_id>/sample-claude-haiku/, then prints a
price + subscription-usage summary.

Usage:
  uv run python modal_app/run_claude_local.py --question_ids bix-1-q1 --run_id claude-smoke
  uv run python modal_app/run_claude_local.py --question_ids bix-1-q1 bix-2-q1 --run_id claude-haiku-k1

Grade with:
  uv run python scratch_results/grade_study.py study_runs/<run_id>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from claude_harness import run_capsule_claude, DEFAULT_MODEL  # noqa: E402
from claude_usage import summarize_run  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question_ids", nargs="+", required=True)
    p.add_argument("--run_id", default="claude-local-smoke")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="claude CLI model alias (haiku/sonnet/opus) or full id")
    p.add_argument("--max_timeout", type=float, default=1800.0)
    p.add_argument("--no_data", action="store_true",
                   help="closed-book baseline: stage no data, answer from knowledge only")
    p.add_argument("--work_root", type=Path,
                   default=Path.home() / ".bixbench" / "claude-scratch",
                   help="solver workdir root. Defaults OUTSIDE the repo on purpose: the "
                        "solver's bash tools are unsandboxed under --dangerously-skip-"
                        "permissions, so keeping the workdir away from the repo removes the "
                        "nearby answer key (study_runs/*/grades.csv) and other runs' data.")
    p.add_argument("--plan", default=None,
                   help="subscription plan for the usage-% estimate: pro | max5 | max20 "
                        "(default: read from BIXBENCH_CLAUDE_PLAN env, else max20)")
    args = p.parse_args()

    run_name = "sample-claude-haiku"
    out_dir = REPO / "study_runs" / args.run_id / run_name
    for qid in args.question_ids:
        print(f"=== {qid} [claude:{args.model}] ===", flush=True)
        path = run_capsule_claude(
            qid, out_dir=out_dir, data_root=REPO / "data" / "capsules",
            work_root=args.work_root, run_name=run_name, model=args.model,
            max_timeout=args.max_timeout, no_data=args.no_data,
        )
        print(f"  wrote {path}", flush=True)

    print()
    summarize_run(out_dir, plan=args.plan)
    print(f"\ngrade with: uv run python scratch_results/grade_study.py study_runs/{args.run_id}")


if __name__ == "__main__":
    main()
