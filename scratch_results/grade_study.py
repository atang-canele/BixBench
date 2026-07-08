"""Grade a study run's trajectories using BixBench's own verifiers.

Reads study_runs/<run_id>/<run_name>/*.json (each has problem_id, agent_answer,
ideal_answer), joins each question to its dataset eval_mode + question text, and
grades with bixbench.graders.OpenEndedGrader (str/range/llm verifier). Writes:
    grades.csv       one row per question: eval_mode, correct, agent vs ideal
and merges accuracy (overall + by verifier type) into summary.json.

Usage:
  uv run python scratch_results/grade_study.py --run_id qwen3-235b_subset24
Judge model defaults to the run's own model; override with --judge_model.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import re  # noqa: E402

import datasets  # noqa: E402
from lmi import LiteLLMModel  # noqa: E402
from bixbench.graders import OpenEndedGrader  # noqa: E402


def _extract_answer(raw) -> str:
    """Pull the content out of <answer>...</answer>; else return the trimmed string."""
    if raw is None:
        return ""
    s = str(raw)
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", s, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else s).strip()


def _judge(model_name: str, provider: str | None) -> LiteLLMModel:
    litellm_params = {"model": model_name}
    if provider:
        litellm_params["extra_body"] = {
            "provider": {"order": [provider], "allow_fallbacks": False}
        }
    return LiteLLMModel(
        name=model_name,
        config={"model_list": [{"model_name": model_name, "litellm_params": litellm_params}]},
    )


async def _amain(args):
    run_dir = REPO / "study_runs" / args.run_id
    traj_files = sorted(run_dir.glob("*/*.json"))
    if not traj_files:
        sys.exit(f"no trajectory json under {run_dir}")

    # dataset: question_id -> (eval_mode, question text)
    ds = datasets.load_dataset("futurehouse/bixbench", split="train").to_list()
    meta = {q["question_id"]: q for q in ds}

    judge = _judge(args.judge_model, args.judge_provider)
    # Grade questions concurrently (bounded) instead of one-at-a-time: the GLM judge is a slow
    # reasoning model, so ~200 sequential awaits per cell dominates wall-clock (and would be hours
    # at k=3). Per-question logic is unchanged — same grader/judge/correctness — only the awaits
    # overlap; gather preserves traj_files order so grades.csv is byte-identical to the serial run.
    sem = asyncio.Semaphore(args.concurrency)

    async def _grade_one(tf):
        d = json.loads(tf.read_text())
        qid = d["problem_id"]
        q = meta.get(qid, {})
        eval_mode = q.get("eval_mode") or "llm_verifier"
        agent = _extract_answer(d.get("agent_answer"))
        ideal = _extract_answer(d.get("ideal_answer"))
        if not agent:
            return {"qid": qid, "eval_mode": eval_mode, "correct": False,
                    "agent_answer": agent, "ideal_answer": ideal, "note": "no_answer"}
        grader = OpenEndedGrader(evaluation_mode=eval_mode, llm_client=judge)
        async with sem:
            try:
                res = await grader.grade(question=q.get("question", ""), target=ideal, predicted=agent)
                correct, note = bool(res.correct), ""
            except Exception as e:  # noqa: BLE001
                correct, note = False, f"grade_error:{type(e).__name__}"
        return {"qid": qid, "eval_mode": eval_mode, "correct": correct,
                "agent_answer": agent, "ideal_answer": ideal, "note": note}

    rows = list(await asyncio.gather(*[_grade_one(tf) for tf in traj_files]))

    # write grades.csv
    with open(run_dir / "grades.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "eval_mode", "correct",
                                          "agent_answer", "ideal_answer", "note"])
        w.writeheader()
        w.writerows(rows)

    # accuracy overall + by verifier type
    def acc(subset):
        return round(sum(r["correct"] for r in subset) / len(subset), 4) if subset else None
    by_mode = {}
    for m in ("str_verifier", "range_verifier", "llm_verifier"):
        s = [r for r in rows if r["eval_mode"] == m]
        if s:
            by_mode[m] = {"n": len(s), "correct": sum(r["correct"] for r in s), "accuracy": acc(s)}
    grading = {"judge_model": args.judge_model, "n": len(rows),
               "correct": sum(r["correct"] for r in rows), "accuracy": acc(rows),
               "by_verifier": by_mode}

    # merge into summary.json
    sp = run_dir / "summary.json"
    summ = json.loads(sp.read_text()) if sp.exists() else {}
    summ["grading"] = grading
    sp.write_text(json.dumps(summ, indent=2))

    print(json.dumps(grading, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_id", required=True)
    # GLM 5.2 is the locked judge. 4-judge panel on the stock run (2026-07-06): the three
    # "serious" judges (Haiku 4.5, Sonnet 5, GLM 5.2) agree 97.1% and cluster at 30-32%;
    # Qwen3-235B was the lone lenient outlier (35.1%). GLM is empirically indistinguishable
    # from Sonnet (97.1% agreement, identical 65/205) at ~9x lower cost ($0.11 vs ~$1/run).
    # Multi-judge aggregation was checked and does NOT move the number (majority vote 29.8-33.2%),
    # so a single fixed judge is used. Solver=DeepSeek, judge=GLM -> no self-bias.
    p.add_argument("--judge_model", default="openrouter/z-ai/glm-5.2")
    p.add_argument("--judge_provider", default=None,
                   help="OpenRouter provider pin for the judge (default none; Claude isn't on Together)")
    p.add_argument("--concurrency", type=int, default=20,
                   help="max concurrent judge calls (grading is I/O-bound on the slow GLM judge)")
    args = p.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
