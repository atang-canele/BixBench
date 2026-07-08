"""Study-grade BixBench run driver for the agent-topology study.

Wraps the resilient few-question generator with:
  * per-call / per-question token+cost+latency metrics (study_metrics)
  * a self-contained study_runs/<run_id>/ output dir:
        manifest.json   run params, git SHA, dataset, OpenRouter cost delta
        config.yaml     frozen copy of the exact config used
        <run_name>/*.jsonl,*.json   full agent trajectories
        metrics.jsonl   one row per LLM call (tokens/cost/latency)
        summary.json    per-question + overall aggregates (written at end)

Usage:
  uv run python scratch_results/run_study.py \
      --config_file bixbench/run_configuration/sample_qwen.yaml \
      --run_id qwen3-235b_subset24 \
      --subset scratch_results/study_subset_24.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scratch_results"))

import study_metrics as sm  # noqa: E402
from run_few import FewQuestionGenerator  # noqa: E402
from ldp.data_structures import Trajectory, Transition  # noqa: E402
import fhda.notebook_env as _ne  # noqa: E402

logger = logging.getLogger("run_study")
logging.basicConfig(level=logging.INFO)

# A single agent step (LLM reasoning + tool-call + notebook cell execution) must
# not stall the whole batch. fhda's per-cell EXEC_TIMEOUT defaults to 1200s and a
# hang once blocked a batch for 34 min. Lower the cell timeout AND bound the whole
# step: on timeout the resilient loop saves the partial trajectory and moves on.
_ne.NBEnvironment.EXEC_TIMEOUT = 300.0   # max 5 min per notebook cell
STEP_TIMEOUT = 420.0                     # max 7 min per agent step (LLM + cell)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _or_usage() -> float | None:
    """Account-wide total_usage from OpenRouter /credits (ground-truth cost delta)."""
    key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_KEY")
    if not key:
        return None
    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/credits",
            headers={"Authorization": f"Bearer {key}"},
        )
        d = json.load(urllib.request.urlopen(req, timeout=30))["data"]
        return float(d["total_usage"])
    except Exception:
        return None


class StudyGenerator(FewQuestionGenerator):
    def __init__(self, config_file, run_id, provider_override=None, max_steps_override=None, **kw):
        super().__init__(config_file, **kw)
        self.study_dir = REPO / "study_runs" / run_id
        self.study_dir.mkdir(parents=True, exist_ok=True)
        # optional provider override for the pin bake-off
        if provider_override:
            llm = self.config.agent.agent_kwargs["llm_model"]
            llm.setdefault("extra_body", {})["provider"] = {
                "order": [provider_override], "allow_fallbacks": False,
            }
        if max_steps_override:
            self.config.rollout.max_steps = max_steps_override
        # route trajectories into the study dir (local_trajectories_dir = trajectories_dir / run_name)
        # NOTE: base __init__ already mkdir'd the OLD path, so create the new one now.
        self.config.paths.trajectories_dir = str(self.study_dir)
        self.config.local_trajectories_dir.mkdir(parents=True, exist_ok=True)
        sm.install(self.study_dir / "metrics.jsonl")

    async def vanilla_rollout(self, agent, environment):
        """Resilient rollout (mirrors run_few) + per-step metrics tagging."""
        qid = environment.problem_id
        sm.set_context(qid=qid, step=-1)

        obs, tools = await environment.reset()
        agent_state = await agent.init_state(tools)
        trajectory = Trajectory()

        for timestep in range(self.config.rollout.max_steps):
            sm.set_context(qid=qid, step=timestep)
            try:
                action, next_agent_state, value = await asyncio.wait_for(
                    agent.get_asv(agent_state, obs), timeout=STEP_TIMEOUT)
                next_obs, reward, done, trunc = await asyncio.wait_for(
                    environment.step(action.value), timeout=STEP_TIMEOUT)
            except Exception as e:  # noqa: BLE001  (incl. asyncio.TimeoutError)
                logger.warning(
                    "q=%s step=%d failed (%s: %s) — saving partial %d-step trajectory.",
                    qid, timestep, type(e).__name__, str(e)[:200], len(trajectory.steps),
                )
                break
            trajectory.steps = [
                *trajectory.steps,
                Transition(
                    timestep=timestep,
                    agent_state=agent_state,
                    next_agent_state=next_agent_state,
                    observation=obs,
                    next_observation=next_obs,
                    action=action,
                    reward=reward,
                    done=done,
                    truncated=trunc,
                    value=value,
                ),
            ]
            if done or trunc:
                break
            agent_state = next_agent_state
            obs = next_obs
        return trajectory, environment


async def _amain(args):
    gen = StudyGenerator(
        args.config_file,
        run_id=args.run_id,
        provider_override=args.provider,
        max_steps_override=args.max_steps,
        num_questions=args.num_questions,
        question_ids=args.question_ids,
    )

    # freeze the exact config
    shutil.copy(args.config_file, gen.study_dir / "config.yaml")

    llm = gen.config.agent.agent_kwargs["llm_model"]
    manifest = {
        "run_id": args.run_id,
        "git_sha": _git_sha(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config_file": args.config_file,
        "agent_type": gen.config.agent.agent_type,
        "model": llm.get("name"),
        "temperature": llm.get("temperature"),
        "max_steps": gen.config.rollout.max_steps,
        "provider_pin": llm.get("extra_body", {}).get("provider"),
        "dataset_split": gen.config.dataset_split,
        "question_ids": sorted(gen.question_ids) if gen.question_ids else None,
    }

    usage_before = _or_usage()
    t0 = time.time()
    await gen.run()
    wall = time.time() - t0
    usage_after = _or_usage()

    agg = sm.aggregate()
    sm.close()
    manifest.update({
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "wall_seconds": round(wall, 1),
        "openrouter_cost_delta_usd": (
            round(usage_after - usage_before, 6)
            if usage_before is not None and usage_after is not None else None
        ),
    })
    (gen.study_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (gen.study_dir / "summary.json").write_text(json.dumps(agg, indent=2))

    logger.info("=== study run complete: %s ===", gen.study_dir)
    logger.info("questions=%s llm_calls=%s tokens(in/out)=%s/%s est_cost=$%.4f",
                agg["total"]["questions"], agg["total"]["llm_calls"],
                agg["total"]["prompt_tokens"], agg["total"]["completion_tokens"],
                agg["total"]["cost_usd"])
    logger.info("OpenRouter ground-truth cost delta: $%s | wall %.0fs",
                manifest["openrouter_cost_delta_usd"], wall)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config_file", required=True)
    p.add_argument("--run_id", required=True)
    p.add_argument("--subset", help="JSON file with {'question_ids': [...]}")
    p.add_argument("--question_ids", nargs="*", default=None)
    p.add_argument("--num_questions", type=int, default=2)
    p.add_argument("--provider", default=None, help="Override the pinned OpenRouter provider")
    p.add_argument("--max_steps", type=int, default=None, help="Override rollout max_steps")
    args = p.parse_args()
    if args.subset:
        args.question_ids = json.loads(Path(args.subset).read_text())["question_ids"]
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
