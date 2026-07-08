"""Run BixBench agentic trajectories on just a FEW questions (so we don't
download all 60 capsules or run all 205 questions).

Usage:
  uv run python scratch_results/run_few.py --config_file bixbench/run_configuration/sample_deepseek.yaml --num_questions 2
"""
import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Make the repo root importable regardless of where this script lives.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import datasets

import bixbench.generate_trajectories as gt
from bixbench.generate_trajectories import TrajectoryGenerator

logger = logging.getLogger(__name__)


# --- Python 3.12 compat shim -------------------------------------------------
# The repo's as_completed_with_concurrency uses `async for ... in
# asyncio.as_completed(...)`, which only works on Python 3.13+. On 3.12,
# as_completed yields awaitables you must `await`. Patch in a compatible version.
async def _as_completed_compat(coros, max_concurrent=5, timeout=600.0):
    sem = (
        asyncio.Semaphore(max_concurrent)
        if isinstance(max_concurrent, int)
        else max_concurrent
    )

    async def sem_coro(coro):
        async with sem:
            return await coro

    tasks = [asyncio.ensure_future(sem_coro(c)) for c in coros]
    for fut in asyncio.as_completed(tasks, timeout=timeout):
        yield await fut


gt.as_completed_with_concurrency = _as_completed_compat
# -----------------------------------------------------------------------------


class FewQuestionGenerator(TrajectoryGenerator):
    def __init__(self, *a, num_questions=2, question_ids=None, **kw):
        super().__init__(*a, **kw)
        self.num_questions = num_questions
        self.question_ids = set(question_ids) if question_ids else None

    async def vanilla_rollout(self, agent, environment):
        """Resilient rollout: if a step raises (network blip, LLM timeout, etc.),
        stop and return the trajectory built so far instead of losing everything.
        The repo's version only saves at the very end, so any late failure discards
        the whole trajectory."""
        from ldp.data_structures import Trajectory, Transition

        obs, tools = await environment.reset()
        agent_state = await agent.init_state(tools)
        trajectory = Trajectory()

        for timestep in range(self.config.rollout.max_steps):
            try:
                action, next_agent_state, value = await agent.get_asv(agent_state, obs)
                next_obs, reward, done, trunc = await environment.step(action.value)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "Step %d failed (%s: %s) — saving partial trajectory of %d steps.",
                    timestep, type(e).__name__, str(e)[:200], len(trajectory.steps),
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

    async def load_bixbench(self):
        """Like the parent, but slice to a few questions BEFORE downloading capsules."""
        bixbench = datasets.load_dataset(
            self.config.paths.hf_repo_id, split=self.config.dataset_split
        ).to_list()

        if self.question_ids:
            bixbench = [q for q in bixbench if q["question_id"] in self.question_ids]
        else:
            bixbench = bixbench[: self.num_questions]

        logger.info(
            "Running %d question(s): %s",
            len(bixbench),
            [q["question_id"] for q in bixbench],
        )

        # Only download the capsules these questions need.
        zip_filenames = {q["data_folder"] for q in bixbench}
        await asyncio.gather(*(self.process_capsule_data(z) for z in zip_filenames))
        await asyncio.gather(*(self.process_question(q) for q in bixbench))
        return bixbench


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config_file", required=True)
    p.add_argument("--num_questions", type=int, default=2)
    p.add_argument(
        "--question_ids",
        nargs="*",
        default=None,
        help="Specific question_ids to run (overrides --num_questions)",
    )
    p.add_argument("--replica_id", type=int, default=None)
    args = p.parse_args()

    gen = FewQuestionGenerator(
        args.config_file,
        replica_id=args.replica_id,
        num_questions=args.num_questions,
        question_ids=args.question_ids,
    )
    asyncio.run(gen.run())


if __name__ == "__main__":
    main()
