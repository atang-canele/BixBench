"""Local smoke-test driver for the OpenCode BixBench harness (no Modal).

Runs one or more capsules on THIS machine using the local opencode CLI + Colima notebook
env, writing gradable trajectories to study_runs/<run_id>/sample-opencode-deepseek-v4-flash/.
Then grade with: uv run python scratch_results/grade_study.py study_runs/<run_id>

Usage:
  set -a && source .env && set +a
  uv run python modal_app/run_local.py --question_ids bix-1-q1 --run_id local-smoke
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from harness import run_capsule, MODEL  # noqa: E402
from topologies import run_topology  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question_ids", nargs="+", required=True)
    p.add_argument("--run_id", default="local-smoke")
    p.add_argument("--max_timeout", type=float, default=1800.0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--work_root", type=Path,
                   default=Path.home() / ".bixbench" / "local-scratch",
                   help="solver workdir root. Defaults OUTSIDE the repo on purpose: the "
                        "solver's bash/read tools have no sandbox, so a work_root inside "
                        "the repo puts every historical study_runs/*/grades.csv (plaintext "
                        "ideal_answer for every question ever graded here) and every other "
                        "model's data/workspace/ notebooks one `ls ..` away. This does not "
                        "stop a determined escape — only real OS-level sandboxing does that "
                        "— it just removes the nearby answer key.")
    p.add_argument("--no_data", action="store_true",
                   help="closed-book baseline: stage no data, answer from knowledge only")
    p.add_argument("--topology", default="single",
                   help="single/t0, chain/t1, loop/t1c, parallel/t2, star/t3, moa/t5, "
                        "debate/t6, delm/t7")
    p.add_argument("--protocol", default=None,
                   help="protocol column: p0|p1|p2|p3raw|p3v (default: the topology's "
                        "native protocol; invalid pairs are rejected)")
    p.add_argument("--chain_n", type=int, default=3, help="T1 chain length")
    p.add_argument("--loop_r", type=int, default=2, help="T1c max critic<->revise rounds")
    p.add_argument("--parallel_k", type=int, default=3, help="T2 ensemble size")
    p.add_argument("--parallel_workers", type=int, default=1,
                   help="threads for concurrent solves within this process (T2/T3/T5/T6/T7)")
    p.add_argument("--star_k", type=int, default=3, help="T3 max subtasks/workers")
    p.add_argument("--moa_n", type=int, default=3, help="T5 proposers per layer")
    p.add_argument("--moa_layers", type=int, default=2, help="T5 number of layers")
    p.add_argument("--debate_m", type=int, default=3, help="T6 debate agents")
    p.add_argument("--debate_r", type=int, default=2, help="T6 max revision rounds")
    p.add_argument("--delm_k", type=int, default=3, help="T7 peers")
    p.add_argument("--delm_max_turns", type=int, default=6, help="T7 max supervisor turns")
    p.add_argument("--aggregate", action="store_true",
                   help="route the final answer through the fixed aggregator")
    args = p.parse_args()

    run_name = "sample-opencode-deepseek-v4-flash"
    out_dir = REPO / "study_runs" / args.run_id / run_name
    for qid in args.question_ids:
        print(f"=== {qid} [{args.topology}] ===", flush=True)
        if args.topology.strip().lower() in ("single", "t0") and not args.aggregate:
            path = run_capsule(
                qid, out_dir=out_dir, data_root=REPO / "data" / "capsules",
                work_root=args.work_root, run_name=run_name,
                model=args.model, max_timeout=args.max_timeout, no_data=args.no_data,
            )
        else:
            path = run_topology(
                args.topology, qid, out_dir=out_dir,
                data_root=REPO / "data" / "capsules", work_root=args.work_root,
                run_name=run_name, model=args.model, no_data=args.no_data,
                chain_n=args.chain_n, loop_r=args.loop_r, parallel_k=args.parallel_k,
                parallel_workers=args.parallel_workers, aggregate=args.aggregate,
                protocol=args.protocol, star_k=args.star_k, moa_n=args.moa_n,
                moa_layers=args.moa_layers, debate_m=args.debate_m, debate_r=args.debate_r,
                delm_k=args.delm_k, delm_max_turns=args.delm_max_turns,
                max_timeout=args.max_timeout,
            )
        print(f"  wrote {path}", flush=True)
    print(f"\ngrade with: uv run python scratch_results/grade_study.py study_runs/{args.run_id}")


if __name__ == "__main__":
    main()
