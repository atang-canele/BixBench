"""Topology × Protocol orchestration for the OpenCode BixBench rig.

Each function here realizes ONE cell of the topology × context-protocol grid by
composing multiple `opencode run` calls over a shared workspace, then emits the SAME
gradable trajectory `.json` every other run emits (protects the grading seam — the
grader only ever reads problem_id / agent_answer / ideal_answer / question_format).

Implemented cells:

    T0  single           single agent (== the locked baseline solver)          [P-single]
    T1  chain            N sequential refiners, compact <handoff> + shared nb   [P1 structured-summary, notebook-ON]
    T1c feedback loop    generator -> provenance critic -> revise, R rounds     [P1 gen<->eval]
    T2  parallel         k independent solvers -> fixed aggregator (ensemble)   [P0 | P2 | P3raw | P3v]
    T3  star             orchestrator decomposes -> k isolated workers -> agg   [P0 | P1 | P2 | P3raw | P3v]
    T5  layered (MoA)    n proposers x L layers, each layer sees prior layer    [P2 | P3raw | P3v]
    T6  mesh (debate)    m agents, R all-to-all revision rounds                 [P2 iterated]
    T7  peer (DeLM)      task queue + verified board, no orchestrator mid-run   [P3v + queue]

The protocol axis (DECISIONS.md §9 resolution) is delivered WITHOUT an MCP server:
what crosses an edge is text the supervisor here extracts from one call's stdout
(<handoff>/<gist>/<answer> blocks) and pastes into a later call's prompt; the P2/P3
shared store is a plain directory (board.py) the supervisor writes and digests.
Sharing happens at round barriers — T7's async is scheduler-simulated (the supervisor
claims queue tasks and dispatches concurrent short runs per turn), not free-running.

GLOBAL INVARIANTS honored (implementation-reference doc):
- ONE fixed aggregator (opencode_multiagent.json `aggregator`), same prompt everywhere,
  run in a CLEAN workdir so capsule context can't contaminate it. Mandatory for
  multi-candidate cells (T2/T5/T6); optional finalizer elsewhere via aggregate=True.
- ONE fixed provenance critic (`critic`), the SAME component in T1c and (later) T7.
- The communication unit is a COMPACT structured summary (<handoff>), capped, so a chain
  stays P1-structured-summary and does not silently become a full-transcript handoff.
- Rounds/length are explicit knobs (chain_n, loop_r, parallel_k), never floating.
- Total token usage per stage is recorded in metadata so compute can be matched/reported
  (a hard per-capsule budget cap is future work — see DECISIONS.md §8).
"""
from __future__ import annotations

import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harness import (
    ANSI_RE,
    ANSWER_RE,
    MODEL,
    _SESSION_ID_RE,
    _all_sessions_usage,
    _load_dataset,
    _parse_usage,
    _read_notebook,
    _run_opencode,
    _stage_workdir,
    resolve_capsule,
)
from prompts import (
    GIST_INSTRUCTION,
    build_aggregator_task,
    build_board_section,
    build_candidate_block,
    build_chain_worker_prompt,
    build_coop_refine_prompt,
    build_critic_task,
    build_debate_revise_prompt,
    build_decompose_task,
    build_delm_peer_prompt,
    build_moa_layer_prompt,
    build_revise_prompt,
    build_star_worker_prompt,
    build_system_prompt,
    build_task_prompt,
)
from board import Board
from emit_trajectory import build_trajectory, write_trajectory

DEFAULT_CONFIG = str(Path(__file__).parent / "opencode_multiagent.json")

HANDOFF_RE = re.compile(r"<handoff>\s*(.*?)\s*</handoff>", re.DOTALL)
CRITIQUE_RE = re.compile(r"<critique>\s*(.*?)\s*</critique>", re.DOTALL)
GIST_RE = re.compile(r"<gist>\s*(.*?)\s*</gist>", re.DOTALL)
# require `>` or an attribute right after "subtask" so this can't also match the
# <subtasks> wrapper (which is "<subtask" + "s>") and swallow the whole block.
SUBTASK_RE = re.compile(r"<subtask(?:\s[^>]*)?>\s*(.*?)\s*</subtask>", re.DOTALL)
NEW_TASK_RE = re.compile(r"<new_task>\s*(.*?)\s*</new_task>", re.DOTALL)

# Which protocol columns are non-degenerate on which topology (the doc's validity
# map). T0/T1/T1c keep their single implicit protocol; the concurrent rows carry the
# axis. run_topology() rejects invalid pairs so a typo can't silently run the wrong cell.
PROTOCOL_VALIDITY: dict[str, set[str]] = {
    "t0": {"single"},
    "t1": {"p1"},
    "t1c": {"p1"},
    "t2": {"p0", "p2", "p3raw", "p3v"},
    "t3": {"p0", "p1", "p2", "p3raw", "p3v"},
    "t5": {"p2", "p3raw", "p3v"},   # p0 would degenerate to T2; native = p2 (MoA)
    "t6": {"p2"},                    # debate IS T6 x P2 iterated
    "t7": {"p3v"},                   # DeLM IS P3-verified + task queue
}
# Each topology's native protocol, used when the caller passes protocol=None.
PROTOCOL_DEFAULT = {"t0": "single", "t1": "p1", "t1c": "p1", "t2": "p0",
                    "t3": "p1", "t5": "p2", "t6": "p2", "t7": "p3v"}
BOARD_PROTOCOLS = {"p2", "p3raw", "p3v"}

# Cap the communication unit so a chain stays "structured-summary", not "full-transcript"
# (the protocol shape is a load-bearing knob; see the implementation-reference doc, T1).
CU_MAX_CHARS = 4000

# Usage keys summed across the multiple opencode calls that make up one cell.
_USAGE_KEYS = ("cost_usd", "input_tokens", "output_tokens", "reasoning_tokens",
               "cache_read_tokens", "cache_write_tokens", "total_tokens", "llm_steps")


def _extract_last(regex: re.Pattern, text: str) -> str:
    m = regex.findall(text)
    return m[-1].strip() if m else ""


def _sum_usage(usages: list[dict[str, Any]]) -> dict[str, Any]:
    tot = {k: 0 for k in _USAGE_KEYS}
    for u in usages:
        for k in _USAGE_KEYS:
            tot[k] += u.get(k, 0) or 0
    tot["cost_usd"] = round(float(tot["cost_usd"]), 6)
    return tot


def _solve(work_dir: Path, task: str, model: str, config: str, *,
           agent: str | None = None, stall_timeout: float = 600.0,
           max_timeout: float = 2700.0) -> dict[str, Any]:
    """Run one opencode call and return a structured result (answer/handoff/critique/usage)."""
    out, num_actions, timed_out, reason, peak_rss = _run_opencode(
        work_dir, task, model, opencode_config=config, agent=agent,
        stall_timeout=stall_timeout, max_timeout=max_timeout)
    out = ANSI_RE.sub("", out)
    usage = _parse_usage(out)
    # Track EVERY session this call touched. `_parse_usage` reads the PRIMARY session's
    # `--format json` stream only; a child (subagent) session's tokens are NOT in it. Subagents
    # are OFF in the grid config, so n_sessions should always be 1 — but if a child ever appears
    # (n_sessions>1) the primary count undercounts, so re-account across ALL sessions via export
    # so no tokens/cost are ever silently dropped now that per-run cost is higher.
    n_sessions = len(set(_SESSION_ID_RE.findall(out)))
    usage["n_sessions"] = n_sessions
    if n_sessions > 1:
        allu = _all_sessions_usage(out, work_dir, config)
        if allu.get("n_sessions", 0) > 1:  # export succeeded -> use the complete totals
            usage.update(cost_usd=allu["all_sessions_cost_usd"],
                         input_tokens=allu["all_sessions_input_tokens"],
                         output_tokens=allu["all_sessions_output_tokens"],
                         total_tokens=allu["all_sessions_total_tokens"])
            usage["subagent_reaccounted"] = True
    return {
        "stdout": out,
        "answer": _extract_last(ANSWER_RE, out),
        "handoff": _extract_last(HANDOFF_RE, out),
        "critique": _extract_last(CRITIQUE_RE, out),
        "gist": _extract_last(GIST_RE, out),
        "num_actions": num_actions,
        "timed_out": timed_out,
        "reason": reason,
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 1),
        "usage": usage,
    }


def _solve_round(work_dirs: list[Path], tasks: list[str], model: str, config: str, *,
                 agent: str | None = None, parallel_workers: int = 1,
                 stall_timeout: float = 600.0, max_timeout: float = 2700.0
                 ) -> list[dict[str, Any]]:
    """One barrier-synchronized round: solve tasks[i] in work_dirs[i], threaded when
    parallel_workers > 1 (the intra-container concurrency T2 pioneered — every workdir
    already has an isolated XDG_DATA_HOME, so concurrent opencode runs don't race)."""
    def _one(i: int) -> dict[str, Any]:
        return _solve(work_dirs[i], tasks[i], model, config, agent=agent,
                      stall_timeout=stall_timeout, max_timeout=max_timeout)

    if parallel_workers > 1 and len(work_dirs) > 1:
        with ThreadPoolExecutor(max_workers=parallel_workers) as ex:
            return list(ex.map(_one, range(len(work_dirs))))
    return [_one(i) for i in range(len(work_dirs))]


def _parse_subtasks(text: str, max_k: int) -> list[str]:
    """Extract the orchestrator's <subtask> items, clamped to max_k. Returns [] when
    the block is missing/mangled — callers degrade explicitly (and record it) rather
    than silently running a different cell."""
    subs = [s.strip() for s in SUBTASK_RE.findall(text) if s.strip()]
    return subs[:max_k]


def _board_for(work_root: Path, run_name: str, question_id: str, protocol: str) -> Board:
    """The capsule's board dir — a sibling of the qid workdir tree (same reasoning as
    _agg_dir: nothing capsule-specific on its ancestor path)."""
    return Board((work_root / run_name / f"{question_id}__board").absolute(), protocol)


def _run_gate(board: Board, question: str, peer_dirs: dict[str, Path], model: str,
              config: str, *, stages: list[dict[str, Any]], usages: list[dict[str, Any]],
              logs: list[str]) -> None:
    """The P3-verified admission gate: provenance-check each pending gist with the SAME
    fixed `critic` used by T1c, run in the POSTING peer's workdir so the claim is checked
    against the notebook it supposedly rests on. all_clear -> verified/, else rejected/ +
    a dead-end constraint so other agents don't re-explore the unsupported path. Runs
    between rounds (not per write) — bounds critic cost, matches the T1c precedent."""
    for g in board.pending():
        wd = peer_dirs.get(g.peer)
        if wd is None:  # can't check a claim without its author's notebook
            board.reject(g)
            continue
        crit = _solve(wd, build_critic_task(question, g.text), model, config,
                      agent="critic", stall_timeout=300.0, max_timeout=900.0)
        stages.append({"role": f"gate[{g.path.stem}]", "peak_rss_mb": crit["peak_rss_mb"], **crit["usage"]})
        usages.append(crit["usage"])
        logs.append(f"===== gate {g.path.stem} =====\n{crit['stdout']}")
        critique = crit["critique"] or crit["stdout"][-CU_MAX_CHARS:]
        if "all_clear:yes" in critique.lower().replace(" ", ""):
            board.promote(g)
        else:
            board.reject(g)
            board.post_constraint(g.peer, f"UNSUPPORTED (failed provenance check):\n{g.text}")


def _clean_container_root(work_root: Path, cap: dict[str, Any]) -> None:
    """Defense-in-depth for the 2026-07-08 isolation leak (audited in
    scratch_results/audit_isolation.py): a solver that `cd /tmp`s or otherwise touches an
    absolute path instead of trusting its assigned relative cwd can strand its notebook or
    the capsule's data files at a shared scratch root. On Modal `work_root` IS `/tmp/work/...`
    so its parent already covers this; run_local.py instead sets `work_root` under the repo
    (`data/workspace`), which shares nothing with where a model's hardcoded `cd /tmp`
    actually lands — so ALSO always clean the real OS temp dir (`tempfile.gettempdir()`),
    since "/tmp" is the absolute path a model reaches for regardless of what work_root the
    harness configured. Nothing legitimate ever lives loose at either root, only nested
    under `work_root` itself — so a LATER call sharing that root (sequential replicas/workers
    under parallel_workers=1, or just the next capsule on a warm container/long-lived local
    process) can silently find and adopt an earlier call's leftovers there instead of solving
    independently. Only remove names that could plausibly BE that leak (the notebook + this
    capsule's own data filenames); never a blanket wipe, since these roots can also host
    JVM/opencode runtime files that aren't ours to touch.
    """
    stray_names = {"notebook.ipynb"}
    local_dir = cap.get("local_dir")
    if local_dir is not None and Path(local_dir).is_dir():
        stray_names |= {p.name for p in Path(local_dir).iterdir()}
    for root in {work_root.parent, Path(tempfile.gettempdir())}:
        if not root.is_dir():
            continue
        for name in stray_names:
            stray = root / name
            if stray.is_file():
                stray.unlink()
            elif stray.is_dir():
                shutil.rmtree(stray, ignore_errors=True)


def _prepare(question_id: str, *, data_root: Path, work_root: Path, run_name: str,
             no_data: bool, language: str, avoid_images: bool,
             subdir: str | None = None) -> tuple[dict[str, Any], str, Path]:
    """Resolve the capsule + stage a workdir (data files + AGENTS.md system prompt).

    subdir lets one capsule have several independent workdirs (e.g. T2 replicas), each
    with its own copy of the data so parallel solvers don't clobber one shared notebook.
    """
    system_prompt = build_system_prompt(language=language, avoid_images=avoid_images, no_data=no_data)
    cap = _load_dataset()[question_id] if no_data else resolve_capsule(question_id, data_root)
    if not no_data:
        _clean_container_root(work_root, cap)
    task = build_task_prompt(question=cap["question"], language=language, no_data=no_data)
    work_dir = (work_root / run_name / (subdir or question_id)).absolute()
    if no_data:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "AGENTS.md").write_text(system_prompt)
    else:
        _stage_workdir(work_dir, cap["local_dir"], system_prompt)
    return cap, task, work_dir


def _agg_dir(capsule_work_dir: Path) -> Path:
    """A clean aggregator workdir that is a SIBLING of the capsule workdir, never a child.

    The capsule workdir holds a staged AGENTS.md (the capsule system prompt); OpenCode
    discovers AGENTS.md by walking UP the directory tree, so an aggregator dir nested under
    the capsule dir would inherit that capsule-specific prompt and the "fixed aggregator"
    would no longer be fixed. A sibling's ancestors carry no capsule AGENTS.md.
    """
    p = Path(capsule_work_dir)
    return p.parent / f"{p.name}__agg"


def _aggregate(agg_dir: Path, question: str, candidates: list[str], model: str, config: str,
               *, stages: list[dict[str, Any]], usages: list[dict[str, Any]],
               logs: list[str], stall_timeout: float = 300.0, max_timeout: float = 900.0
               ) -> tuple[str, bool]:
    """Run the fixed `aggregator` agent in a CLEAN workdir over the candidate answers,
    recording its stage/usage/trace into the passed accumulators (so every cell captures
    the aggregator step in stages[] and the .opencode.log identically).

    Clean dir = no capsule data and a neutral (empty) AGENTS.md, so the aggregator's
    behavior is fixed by its config prompt alone and identical across every cell (aggregator
    quality is the dominant confound; Self-MoA).

    Returns (answer, fell_back). fell_back=True means the aggregator emitted no <answer> of
    its own and we used the first raw candidate — the per-cell answer-recovery signal we
    track uniformly. Empty candidates -> ("", False) with no aggregator call.
    """
    if not candidates:
        return "", False
    agg_dir = Path(agg_dir)
    agg_dir.mkdir(parents=True, exist_ok=True)
    (agg_dir / "AGENTS.md").write_text("")  # neutral: no capsule instructions reach the aggregator
    r = _solve(agg_dir, build_aggregator_task(question, candidates), model, config,
               agent="aggregator", stall_timeout=stall_timeout, max_timeout=max_timeout)
    stages.append({"role": "aggregator", "peak_rss_mb": r["peak_rss_mb"], **r["usage"]})
    usages.append(r["usage"])
    logs.append(f"===== aggregator =====\n{r['stdout']}")
    return (r["answer"] or candidates[0]), (not r["answer"])


def _peak(stages: list[dict[str, Any]]) -> float:
    """Peak RSS (MB) across a cell's stages — the per-capsule memory footprint, fed to the
    heavy-tier routing census and reported per cell. Max across stages ≈ true container peak
    for the sequential default (parallel_workers=1); an underestimate if solves run threaded."""
    return round(max((s.get("peak_rss_mb", 0) or 0 for s in stages), default=0.0), 1)


def _emit(question_id: str, out_dir: Path, *, answer: str, cap: dict[str, Any], task: str,
          nb: dict[str, Any], model: str, run_name: str, topology: str, protocol: str,
          stages: list[dict[str, Any]], usages: list[dict[str, Any]],
          extra: dict[str, Any]) -> Path:
    """Write the gradable trajectory json (same schema as every other run)."""
    agent_answer = f"<answer>{answer}</answer>" if answer else ""
    out_dir.mkdir(parents=True, exist_ok=True)
    traj = build_trajectory(
        problem_id=question_id,
        agent_answer=agent_answer,
        ideal_answer=cap.get("ideal", ""),
        problem=task,
        nb=nb,
        question_format="open",
        model=model,
        run_name=run_name,
        metadata={
            "topology": topology,
            "protocol": protocol,
            "capsule_uuid": cap.get("capsule_uuid"),
            "n_llm_calls": len(stages),
            # every session touched across all stages; subagents_detected flags any stage that
            # spawned a child session (should be False grid-wide since the task tool is off).
            "sessions_total": sum(s.get("n_sessions", 1) for s in stages),
            "subagents_detected": any(s.get("n_sessions", 1) > 1 for s in stages),
            "stages": stages,
            **extra,
            **_sum_usage(usages),
        },
    )
    return write_trajectory(traj, out_dir)


def _richest_notebook(work_dirs: list[Path]) -> dict[str, Any]:
    """Pick the notebook with the most cells across a set of workdirs (T2 replicas)."""
    best, best_n = None, -1
    for wd in work_dirs:
        nb = _read_notebook(wd)
        n = len(nb.get("cells", []))
        if n > best_n:
            best, best_n = nb, n
    return best if best is not None else {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


# ============================================================================
# T0 — Single agent (baseline / matched-compute anchor)
# ============================================================================
def t0_single(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
              run_name: str, model: str, config: str, no_data: bool = False,
              language: str = "python", avoid_images: bool = True, aggregate: bool = False,
              stall_timeout: float = 600.0, max_timeout: float = 2700.0, **_: Any) -> Path:
    """One agent, one loop. aggregate=True routes its answer through the fixed aggregator
    (the strict-invariant / matched-compute anchor variant); default off reproduces the
    locked single-agent baseline behavior exactly."""
    cap, task, work_dir = _prepare(question_id, data_root=data_root, work_root=work_root,
                                   run_name=run_name, no_data=no_data, language=language,
                                   avoid_images=avoid_images)
    r = _solve(work_dir, task, model, config, stall_timeout=stall_timeout, max_timeout=max_timeout)
    answer = r["answer"]
    stages = [{"role": "solver", "peak_rss_mb": r["peak_rss_mb"], **r["usage"]}]
    usages = [r["usage"]]
    logs = [f"===== solver =====\n{r['stdout']}"]
    agg_fell_back = False
    if aggregate and answer:
        answer, agg_fell_back = _aggregate(_agg_dir(work_dir), cap["question"], [answer], model,
                                           config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=task,
        nb=_read_notebook(work_dir), model=model, run_name=run_name,
        topology="T0", protocol="single",
        stages=stages, usages=usages,
        extra={"protocol_axis": "single", "num_actions": r["num_actions"],
               "timed_out": r["timed_out"], "timeout_reason": r["reason"], "no_data": no_data,
               "avoid_images": avoid_images, "peak_rss_mb": _peak(stages),
               "aggregated": bool(aggregate), "aggregator_fell_back": agg_fell_back,
               "answer_recovered": agg_fell_back},
    )


# ============================================================================
# T1 — Chain (= Chain-of-Agents): N refiners, compact handoff, shared notebook
# ============================================================================
def t1_chain(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
             run_name: str, model: str, config: str, chain_n: int = 3, no_data: bool = False,
             language: str = "python", avoid_images: bool = True, aggregate: bool = False,
             stall_timeout: float = 600.0, max_timeout: float = 2700.0, **_: Any) -> Path:
    """N workers in sequence over ONE shared workdir/notebook. Each sees only the prior
    worker's compact <handoff> (the communication unit) + the notebook on disk, in a fresh
    session — so the protocol stays P1 structured-summary + notebook-ON. The last worker
    emits the answer; aggregate=True additionally routes it through the fixed aggregator."""
    cap, _task, work_dir = _prepare(question_id, data_root=data_root, work_root=work_root,
                                    run_name=run_name, no_data=no_data, language=language,
                                    avoid_images=avoid_images)
    cu = ""
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    answer = ""
    logs: list[str] = []
    any_timeout = False
    last_worker_answer = ""
    for i in range(1, chain_n + 1):
        wtask = build_chain_worker_prompt(question=cap["question"], i=i, n=chain_n, cu=cu,
                                          language=language, no_data=no_data)
        r = _solve(work_dir, wtask, model, config, stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.append({"role": f"worker{i}", "num_actions": r["num_actions"],
                       "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]})
        usages.append(r["usage"])
        logs.append(f"===== worker {i}/{chain_n} =====\n{r['stdout']}")
        any_timeout = any_timeout or r["timed_out"]
        # communication unit for the next worker: the compact <handoff>, capped. Fall back to
        # a truncated stdout tail if the worker forgot the block (keeps the relay from stalling).
        cu = (r["handoff"] or r["stdout"][-CU_MAX_CHARS:])[:CU_MAX_CHARS]
        # Capture: the last worker's answer is the definitive one, but carry forward the last
        # non-empty across ALL workers so a dropped final tag falls back to an earlier worker's
        # answer (every worker emits a current-best <answer>) instead of grading no_answer.
        last_worker_answer = r["answer"]
        answer = r["answer"] or answer
    answer_recovered = bool(answer) and not last_worker_answer

    agg_fell_back = False
    if aggregate and answer:
        answer, agg_fell_back = _aggregate(_agg_dir(work_dir), cap["question"], [answer], model,
                                           config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=_task,
        nb=_read_notebook(work_dir), model=model, run_name=run_name,
        topology="T1", protocol="P1-structured-summary+notebook-ON",
        stages=stages, usages=usages,
        extra={"protocol_axis": "p1", "chain_n": chain_n, "timed_out": any_timeout, "no_data": no_data,
               "avoid_images": avoid_images, "aggregated": bool(aggregate),
               "answer_recovered": answer_recovered or agg_fell_back,
               "aggregator_fell_back": agg_fell_back, "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages)},
    )


# ============================================================================
# T1c — Feedback loop (= Self-Refine): generator -> provenance critic -> revise
# ============================================================================
def t1c_loop(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
             run_name: str, model: str, config: str, loop_r: int = 2, no_data: bool = False,
             language: str = "python", avoid_images: bool = True, aggregate: bool = False,
             stall_timeout: float = 600.0, max_timeout: float = 2700.0, **_: Any) -> Path:
    """Generate a draft, then up to loop_r rounds of (provenance-critic -> revise). The
    critic is the FIXED `critic` agent (read-only, checks claim->executed-cell entailment);
    it is the SAME component reused later in T7 P3-verified. Stops early when the critic
    reports all_clear. On BixBench there is no hard verifier, so this is a provenance
    signal, not a correctness oracle (stated limitation)."""
    cap, task, work_dir = _prepare(question_id, data_root=data_root, work_root=work_root,
                                   run_name=run_name, no_data=no_data, language=language,
                                   avoid_images=avoid_images)
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    logs: list[str] = []

    d = _solve(work_dir, task, model, config, stall_timeout=stall_timeout, max_timeout=max_timeout)
    stages.append({"role": "generator", "num_actions": d["num_actions"],
                   "peak_rss_mb": d["peak_rss_mb"], **d["usage"]})
    usages.append(d["usage"])
    logs.append(f"===== generator (draft) =====\n{d['stdout']}")
    answer = d["answer"]
    generator_empty = not answer
    rounds_used = 0

    for r_i in range(1, loop_r + 1):
        crit = _solve(work_dir, build_critic_task(cap["question"], answer), model, config,
                      agent="critic", stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.append({"role": f"critic{r_i}", "peak_rss_mb": crit["peak_rss_mb"], **crit["usage"]})
        usages.append(crit["usage"])
        logs.append(f"===== critic round {r_i} =====\n{crit['stdout']}")
        critique = crit["critique"] or crit["stdout"][-CU_MAX_CHARS:]
        rounds_used = r_i
        # Only stop once we actually HAVE an answer to keep: if the generator emitted no
        # <answer>, an immediate all_clear would otherwise leave the cell empty — force at
        # least one revise (which is prompted to produce <answer>) to recover it.
        if answer and "all_clear:yes" in critique.lower().replace(" ", ""):
            break  # provenance clean and we have an answer -> no revision needed
        rev = _solve(work_dir, build_revise_prompt(cap["question"], critique, language=language),
                     model, config, stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.append({"role": f"revise{r_i}", "num_actions": rev["num_actions"],
                       "peak_rss_mb": rev["peak_rss_mb"], **rev["usage"]})
        usages.append(rev["usage"])
        logs.append(f"===== revise round {r_i} =====\n{rev['stdout']}")
        answer = rev["answer"] or answer

    agg_fell_back = False
    if aggregate and answer:
        answer, agg_fell_back = _aggregate(_agg_dir(work_dir), cap["question"], [answer], model,
                                           config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=task,
        nb=_read_notebook(work_dir), model=model, run_name=run_name,
        topology="T1c", protocol="P1-loop(provenance-critic)",
        stages=stages, usages=usages,
        extra={"protocol_axis": "p1", "loop_r_max": loop_r, "loop_r_used": rounds_used, "no_data": no_data,
               "avoid_images": avoid_images, "aggregated": bool(aggregate),
               "answer_recovered": (bool(answer) and generator_empty) or agg_fell_back,
               "aggregator_fell_back": agg_fell_back, "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages)},
    )


# ============================================================================
# T2 — Parallel (= Self-Consistency ensemble): k isolated solvers -> aggregator
# ============================================================================
_T2_PROTOCOL_LABEL = {
    "p0": "P0-isolated(ensemble)",
    "p2": "P2-broadcast(coop-k)",
    "p3raw": "P3raw-sharedboard(coop-k)",
    "p3v": "P3verified-sharedboard(coop-k)",
}


def t2_parallel(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
                run_name: str, model: str, config: str, parallel_k: int = 3, no_data: bool = False,
                language: str = "python", avoid_images: bool = True, aggregate: bool = True,
                parallel_workers: int = 1, protocol: str = "p0", stall_timeout: float = 600.0,
                max_timeout: float = 2700.0, **_: Any) -> Path:
    """k parallel solvers, each in its own workdir, then the fixed aggregator.

    protocol=p0 (default): NO communication during solving — bit-for-bit the original
    ensemble / cooperative-k isolated endpoint.

    protocol=p2/p3raw/p3v (the cooperative-k columns): a single-pass ensemble has no
    moment at which sharing could happen, so these columns are deliberately TWO-PASS —
    one synchronized share point: pass 1 = the same k isolated solves, each also emitting
    a <gist>; the gists are posted to the board (p3v: gated by the fixed critic first);
    pass 2 = the same k workdirs/notebooks refine their answer given the injected board
    digest. Distinct from T6 debate, which exchanges full peer ANSWERS and iterates."""
    # resolve once so every replica shares the extracted capsule (staging still copies per replica)
    cap = _load_dataset()[question_id] if no_data else resolve_capsule(question_id, data_root)
    question = cap["question"]
    board = _board_for(work_root, run_name, question_id, protocol) if protocol in BOARD_PROTOCOLS else None
    logs: list[str] = []

    def _one(j: int) -> tuple[dict[str, Any], Path]:
        _cap, task, wd = _prepare(question_id, data_root=data_root, work_root=work_root,
                                  run_name=run_name, no_data=no_data, language=language,
                                  avoid_images=avoid_images, subdir=f"{question_id}/rep{j}")
        if board is not None:
            task = task + "\n\n" + GIST_INSTRUCTION.strip()
        return _solve(wd, task, model, config, stall_timeout=stall_timeout,
                      max_timeout=max_timeout), wd

    if parallel_workers > 1:
        with ThreadPoolExecutor(max_workers=parallel_workers) as ex:
            pairs = list(ex.map(_one, range(parallel_k)))
    else:
        pairs = [_one(j) for j in range(parallel_k)]

    results = [p for p, _ in pairs]
    rep_dirs = [wd for _, wd in pairs]
    stages = [{"role": f"solver{j}", "num_actions": r["num_actions"], "timed_out": r["timed_out"],
               "peak_rss_mb": r["peak_rss_mb"], **r["usage"]} for j, r in enumerate(results)]
    usages = [r["usage"] for r in results]
    logs.extend(f"===== replica {j} (pass 1) =====\n{r['stdout']}" for j, r in enumerate(results))
    candidates = [r["answer"] for r in results if r["answer"]]
    relay_passes = 1

    if board is not None:
        # share point: post each replica's finding (fall back to its answer so the cell
        # doesn't silently degrade to p0 when a solver forgot the <gist> block)
        for j, r in enumerate(results):
            board.post(f"rep{j}", r["gist"] or r["answer"])
        if protocol == "p3v":
            _run_gate(board, question, {f"rep{j}": wd for j, wd in enumerate(rep_dirs)},
                      model, config, stages=stages, usages=usages, logs=logs)
        section = build_board_section(board.digest(), board_dir=str(board.root),
                                      verified=(protocol == "p3v"))
        refine = build_coop_refine_prompt(question, section, language=language)
        results2 = _solve_round(rep_dirs, [refine] * len(rep_dirs), model, config,
                                parallel_workers=parallel_workers,
                                stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.extend({"role": f"solver{j}-refine", "num_actions": r["num_actions"],
                       "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]}
                      for j, r in enumerate(results2))
        usages.extend(r["usage"] for r in results2)
        logs.extend(f"===== replica {j} (pass 2) =====\n{r['stdout']}" for j, r in enumerate(results2))
        # a replica's refined answer supersedes its pass-1 answer; keep pass 1 as fallback
        candidates = [r2["answer"] or r1["answer"] for r1, r2 in zip(results, results2)]
        candidates = [c for c in candidates if c]
        results = results + results2  # for the timed_out flag below
        relay_passes = 2

    answer, agg_fell_back = _aggregate(_agg_dir(work_root / run_name / question_id), question,
                                       candidates, model, config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=build_task_prompt(question, language, no_data),
        nb=_richest_notebook(rep_dirs), model=model, run_name=run_name,
        topology="T2", protocol=_T2_PROTOCOL_LABEL[protocol],
        stages=stages, usages=usages,
        extra={"protocol_axis": protocol, "parallel_k": parallel_k,
               "n_candidates": len(candidates), "relay_passes": relay_passes,
               "timed_out": any(r["timed_out"] for r in results), "no_data": no_data,
               "avoid_images": avoid_images, "aggregated": True,
               "aggregator_fell_back": agg_fell_back, "answer_recovered": agg_fell_back,
               "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages),
               **(board.counters() if board is not None else {})},
    )


# ============================================================================
# T3 — Star (= Orchestrator-Workers): decompose -> isolated workers -> aggregator
# ============================================================================
_T3_PROTOCOL_LABEL = {
    "p0": "P0-subtask-only(star)",
    "p1": "P1-orchestrator-briefing(star)",
    "p2": "P2-hub-relay(star)",
    "p3raw": "P3raw-sharedboard(star)",
    "p3v": "P3verified-sharedboard(star)",
}


def t3_star(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
            run_name: str, model: str, config: str, star_k: int = 3, protocol: str = "p1",
            no_data: bool = False, language: str = "python", avoid_images: bool = True,
            parallel_workers: int = 1, stall_timeout: float = 600.0,
            max_timeout: float = 2700.0, **_: Any) -> Path:
    """The fixed read-only `orchestrator` inspects the capsule and decomposes the question
    into <= star_k independent subtasks; workers solve them in ISOLATED capsule copies (no
    lateral edges, like T2 reps); the fixed aggregator synthesizes the final answer (NOT a
    bespoke orchestrator-synthesis call — one-aggregator invariant).

    Decomposition policy is identical across all protocol columns; only what crosses the
    worker edges varies: p0 = question + own subtask only; p1 (native orchestrator-workers)
    adds the coordinator's plan (the full subtask list); p2/p3raw/p3v additionally run a
    second RELAY pass in which each worker sees the (p3v: critic-gated) digest of its
    siblings' findings — on a star that broadcast is hub-relayed by construction."""
    cap, _task, orch_dir = _prepare(question_id, data_root=data_root, work_root=work_root,
                                    run_name=run_name, no_data=no_data, language=language,
                                    avoid_images=avoid_images, subdir=f"{question_id}/orch")
    question = cap["question"]
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    logs: list[str] = []

    o = _solve(orch_dir, build_decompose_task(question, star_k, language), model, config,
               agent="orchestrator", stall_timeout=300.0, max_timeout=900.0)
    stages.append({"role": "orchestrator", "num_actions": o["num_actions"],
                   "peak_rss_mb": o["peak_rss_mb"], **o["usage"]})
    usages.append(o["usage"])
    logs.append(f"===== orchestrator (decompose) =====\n{o['stdout']}")

    subtasks = _parse_subtasks(o["stdout"], star_k)
    decompose_fallback = not subtasks
    if decompose_fallback:  # degrade explicitly (and visibly in metadata), don't crash the cell
        subtasks = [question] * star_k
    briefing = "" if protocol == "p0" else "\n".join(f"{j}. {s}" for j, s in enumerate(subtasks, 1))
    board = _board_for(work_root, run_name, question_id, protocol) if protocol in BOARD_PROTOCOLS else None

    worker_dirs: list[Path] = []
    wtasks: list[str] = []
    for j, sub in enumerate(subtasks):
        _c, _t, wd = _prepare(question_id, data_root=data_root, work_root=work_root,
                              run_name=run_name, no_data=no_data, language=language,
                              avoid_images=avoid_images, subdir=f"{question_id}/w{j}")
        worker_dirs.append(wd)
        wtasks.append(build_star_worker_prompt(question, sub, j + 1, len(subtasks),
                                               briefing=briefing, want_gist=board is not None,
                                               language=language))
    results = _solve_round(worker_dirs, wtasks, model, config, parallel_workers=parallel_workers,
                           stall_timeout=stall_timeout, max_timeout=max_timeout)
    stages.extend({"role": f"worker{j}", "num_actions": r["num_actions"], "timed_out": r["timed_out"],
                   "peak_rss_mb": r["peak_rss_mb"], **r["usage"]} for j, r in enumerate(results))
    usages.extend(r["usage"] for r in results)
    logs.extend(f"===== worker {j} (pass 1) =====\n{r['stdout']}" for j, r in enumerate(results))
    answers = [r["answer"] for r in results]
    relay_passes = 1

    if board is not None:
        for j, r in enumerate(results):
            board.post(f"w{j}", r["gist"] or r["answer"])
        if protocol == "p3v":
            _run_gate(board, question, {f"w{j}": wd for j, wd in enumerate(worker_dirs)},
                      model, config, stages=stages, usages=usages, logs=logs)
        section = build_board_section(board.digest(), board_dir=str(board.root),
                                      verified=(protocol == "p3v"))
        wtasks2 = [build_star_worker_prompt(question, sub, j + 1, len(subtasks),
                                            briefing=briefing, board_section=section,
                                            language=language)
                   for j, sub in enumerate(subtasks)]
        results2 = _solve_round(worker_dirs, wtasks2, model, config,
                                parallel_workers=parallel_workers,
                                stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.extend({"role": f"worker{j}-relay", "num_actions": r["num_actions"],
                       "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]}
                      for j, r in enumerate(results2))
        usages.extend(r["usage"] for r in results2)
        logs.extend(f"===== worker {j} (relay pass) =====\n{r['stdout']}" for j, r in enumerate(results2))
        answers = [r2["answer"] or a1 for a1, r2 in zip(answers, results2)]
        results = results + results2
        relay_passes = 2

    # candidates carry their subtask so the fixed aggregator can combine partial reports
    candidates = [f"[subtask {j + 1}: {sub}]\n{a}"
                  for j, (sub, a) in enumerate(zip(subtasks, answers)) if a]
    answer, agg_fell_back = _aggregate(_agg_dir(work_root / run_name / question_id), question,
                                       candidates, model, config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap,
        task=build_task_prompt(question, language, no_data),
        nb=_richest_notebook(worker_dirs), model=model, run_name=run_name,
        topology="T3", protocol=_T3_PROTOCOL_LABEL[protocol],
        stages=stages, usages=usages,
        extra={"protocol_axis": protocol, "star_k": star_k, "n_subtasks": len(subtasks),
               "decompose_fallback": decompose_fallback, "relay_passes": relay_passes,
               "n_candidates": len(candidates), "timed_out": any(r["timed_out"] for r in results),
               "no_data": no_data, "avoid_images": avoid_images, "aggregated": True,
               "aggregator_fell_back": agg_fell_back, "answer_recovered": agg_fell_back,
               "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages),
               **(board.counters() if board is not None else {})},
    )


# ============================================================================
# T5 — Layered (= Mixture-of-Agents, homogeneous/Self-MoA): n proposers x L layers
# ============================================================================
_T5_PROTOCOL_LABEL = {
    "p2": "P2-broadcast(MoA)",
    "p3raw": "P3raw-sharedboard(MoA)",
    "p3v": "P3verified-sharedboard(MoA)",
}


def t5_moa(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
           run_name: str, model: str, config: str, moa_n: int = 3, moa_layers: int = 2,
           protocol: str = "p2", no_data: bool = False, language: str = "python",
           avoid_images: bool = True, parallel_workers: int = 1,
           stall_timeout: float = 600.0, max_timeout: float = 2700.0, **_: Any) -> Path:
    """n proposers x moa_layers layers; each layer >= 2 sees the prior layer's outputs and
    aggregate-and-synthesizes (critique, correct, extend — don't copy). Homogeneous
    proposers (one model at temperature) == a Self-MoA test of propose-then-aggregate,
    NOT diverse-model aggregation (scoped limitation, stated in the study docs).

    Each proposer KEEPS its own workdir/notebook across layers: cross-proposer flow
    happens only through the injected context, so persistent notebooks add depth without
    collapsing the layered shape into a chain. p2 (native MoA) injects full prior-layer
    answers; p3raw/p3v inject the (gated) board digest of compact gists instead."""
    prop_dirs: list[Path] = []
    cap: dict[str, Any] = {}
    base_task = ""
    for j in range(moa_n):
        c, t, wd = _prepare(question_id, data_root=data_root, work_root=work_root,
                            run_name=run_name, no_data=no_data, language=language,
                            avoid_images=avoid_images, subdir=f"{question_id}/prop{j}")
        cap, base_task = c, t
        prop_dirs.append(wd)
    question = cap["question"]
    board = _board_for(work_root, run_name, question_id, protocol) if protocol in ("p3raw", "p3v") else None
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    logs: list[str] = []

    # layer 1 == a T2 solver pass (plus a gist when a board carries the inter-layer flow)
    t1 = base_task + ("\n\n" + GIST_INSTRUCTION.strip() if board is not None and moa_layers > 1 else "")
    results = _solve_round(prop_dirs, [t1] * moa_n, model, config, parallel_workers=parallel_workers,
                           stall_timeout=stall_timeout, max_timeout=max_timeout)
    stages.extend({"role": f"prop{j}-L1", "num_actions": r["num_actions"], "timed_out": r["timed_out"],
                   "peak_rss_mb": r["peak_rss_mb"], **r["usage"]} for j, r in enumerate(results))
    usages.extend(r["usage"] for r in results)
    logs.extend(f"===== proposer {j} layer 1 =====\n{r['stdout']}" for j, r in enumerate(results))
    answers = [r["answer"] for r in results]
    any_timeout = any(r["timed_out"] for r in results)

    for layer in range(2, moa_layers + 1):
        if board is not None:
            for j, r in enumerate(results):
                board.post(f"prop{j}", r["gist"] or r["answer"])
            if protocol == "p3v":
                _run_gate(board, question, {f"prop{j}": wd for j, wd in enumerate(prop_dirs)},
                          model, config, stages=stages, usages=usages, logs=logs)
            block = build_board_section(board.digest(), board_dir=str(board.root),
                                        verified=(protocol == "p3v"))
            board_mode = True
        else:
            block = build_candidate_block(answers, tag="candidate")
            board_mode = False
        wants_gist = board is not None and layer < moa_layers
        task = build_moa_layer_prompt(question, block, layer, moa_layers,
                                      board_mode=board_mode, want_gist=wants_gist,
                                      language=language)
        results = _solve_round(prop_dirs, [task] * moa_n, model, config,
                               parallel_workers=parallel_workers,
                               stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.extend({"role": f"prop{j}-L{layer}", "num_actions": r["num_actions"],
                       "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]}
                      for j, r in enumerate(results))
        usages.extend(r["usage"] for r in results)
        logs.extend(f"===== proposer {j} layer {layer} =====\n{r['stdout']}" for j, r in enumerate(results))
        answers = [r["answer"] or a for a, r in zip(answers, results)]
        any_timeout = any_timeout or any(r["timed_out"] for r in results)

    candidates = [a for a in answers if a]
    answer, agg_fell_back = _aggregate(_agg_dir(work_root / run_name / question_id), question,
                                       candidates, model, config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=base_task,
        nb=_richest_notebook(prop_dirs), model=model, run_name=run_name,
        topology="T5", protocol=_T5_PROTOCOL_LABEL[protocol],
        stages=stages, usages=usages,
        extra={"protocol_axis": protocol, "moa_n": moa_n, "moa_layers": moa_layers,
               "n_candidates": len(candidates), "timed_out": any_timeout,
               "no_data": no_data, "avoid_images": avoid_images, "aggregated": True,
               "aggregator_fell_back": agg_fell_back, "answer_recovered": agg_fell_back,
               "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages),
               **(board.counters() if board is not None else {})},
    )


# ============================================================================
# T6 — Mesh (= Multi-Agent Debate, defensive homogeneous variant): m agents, R rounds
# ============================================================================
def t6_debate(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
              run_name: str, model: str, config: str, debate_m: int = 3, debate_r: int = 2,
              no_data: bool = False, language: str = "python", avoid_images: bool = True,
              parallel_workers: int = 1, stall_timeout: float = 600.0,
              max_timeout: float = 2700.0, **_: Any) -> Path:
    """Round 0 = m independent solves (== T2 P0); rounds 1..R = every agent revises its
    answer given all peers' latest answers (P2 broadcast, iterated — the combo IS debate).
    Defensive against single-model conformity (Wu et al. 2025): only final ANSWERS are
    exchanged (never reasoning transcripts or confidence), attribution is anonymous, and
    the revise prompt states that agreement is not evidence. Each agent keeps its own
    workdir/notebook across rounds. Stops early on unanimity (nothing left to exchange)."""
    agent_dirs: list[Path] = []
    cap: dict[str, Any] = {}
    base_task = ""
    for j in range(debate_m):
        c, t, wd = _prepare(question_id, data_root=data_root, work_root=work_root,
                            run_name=run_name, no_data=no_data, language=language,
                            avoid_images=avoid_images, subdir=f"{question_id}/dbt{j}")
        cap, base_task = c, t
        agent_dirs.append(wd)
    question = cap["question"]
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    logs: list[str] = []

    results = _solve_round(agent_dirs, [base_task] * debate_m, model, config,
                           parallel_workers=parallel_workers,
                           stall_timeout=stall_timeout, max_timeout=max_timeout)
    stages.extend({"role": f"agent{j}-r0", "num_actions": r["num_actions"], "timed_out": r["timed_out"],
                   "peak_rss_mb": r["peak_rss_mb"], **r["usage"]} for j, r in enumerate(results))
    usages.extend(r["usage"] for r in results)
    logs.extend(f"===== agent {j} round 0 =====\n{r['stdout']}" for j, r in enumerate(results))
    answers = [r["answer"] for r in results]
    any_timeout = any(r["timed_out"] for r in results)
    rounds_used = 0

    for r_i in range(1, debate_r + 1):
        live = [a for a in answers if a]
        if len(set(live)) <= 1 and len(live) == debate_m:
            break  # unanimous — no information left to exchange
        tasks = [build_debate_revise_prompt(
                     question, build_candidate_block([a for i, a in enumerate(answers) if i != j],
                                                     tag="peer"),
                     r_i, debate_r, language=language)
                 for j in range(debate_m)]
        results = _solve_round(agent_dirs, tasks, model, config,
                               parallel_workers=parallel_workers,
                               stall_timeout=stall_timeout, max_timeout=max_timeout)
        stages.extend({"role": f"agent{j}-r{r_i}", "num_actions": r["num_actions"],
                       "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]}
                      for j, r in enumerate(results))
        usages.extend(r["usage"] for r in results)
        logs.extend(f"===== agent {j} round {r_i} =====\n{r['stdout']}" for j, r in enumerate(results))
        answers = [r["answer"] or a for a, r in zip(answers, results)]
        any_timeout = any_timeout or any(r["timed_out"] for r in results)
        rounds_used = r_i

    candidates = [a for a in answers if a]
    answer, agg_fell_back = _aggregate(_agg_dir(work_root / run_name / question_id), question,
                                       candidates, model, config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap, task=base_task,
        nb=_richest_notebook(agent_dirs), model=model, run_name=run_name,
        topology="T6", protocol="P2-broadcast-iterated(debate)",
        stages=stages, usages=usages,
        extra={"protocol_axis": "p2", "debate_m": debate_m, "debate_r_max": debate_r,
               "debate_r_used": rounds_used, "n_candidates": len(candidates),
               "timed_out": any_timeout, "no_data": no_data, "avoid_images": avoid_images,
               "aggregated": True, "aggregator_fell_back": agg_fell_back,
               "answer_recovered": agg_fell_back, "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages)},
    )


# ============================================================================
# T7 — Peer (= DeLM): task queue + verified shared board, no mid-run orchestrator
# ============================================================================
# Total wall budget for the T7 turn loop, independent of per-call timeouts: many
# sequential turns must still fit a Modal function's lifetime (run_one_topo: 7200s)
# with room for the gate + aggregator after the loop.
T7_WALL_BUDGET_S = 5400.0


def t7_delm(question_id: str, out_dir: Path, *, data_root: Path, work_root: Path,
            run_name: str, model: str, config: str, delm_k: int = 3, delm_max_turns: int = 6,
            no_data: bool = False, language: str = "python", avoid_images: bool = True,
            parallel_workers: int = 1, stall_timeout: float = 600.0,
            max_timeout: float = 2700.0, **_: Any) -> Path:
    """DeLM = T7 x P3-verified + a task queue (the queue + claim protocol is exactly what
    distinguishes this from T2 x P3v). The fixed orchestrator seeds the queue ONCE (its
    decomposition policy is the same one T3 uses); after that there is no coordinator:
    each turn, the supervisor atomically claims up to k open tasks (rename — never done
    by an agent), dispatches k concurrent short peer runs, files each returned <gist> to
    pending, and the fixed critic gates it onto the verified board; rejected findings
    become dead-end constraints later peers see and don't re-explore. Async is therefore
    scheduler-simulated, not free-running — stated in DECISIONS.md. Peers keep their own
    workdir/notebook across turns and may propose follow-up tasks (<new_task>, capped).
    Final answer = the fixed aggregator over the VERIFIED board."""
    import time

    cap, _task, orch_dir = _prepare(question_id, data_root=data_root, work_root=work_root,
                                    run_name=run_name, no_data=no_data, language=language,
                                    avoid_images=avoid_images, subdir=f"{question_id}/orch")
    question = cap["question"]
    stages: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    logs: list[str] = []

    o = _solve(orch_dir, build_decompose_task(question, delm_k * 2, language), model, config,
               agent="orchestrator", stall_timeout=300.0, max_timeout=900.0)
    stages.append({"role": "orchestrator", "num_actions": o["num_actions"],
                   "peak_rss_mb": o["peak_rss_mb"], **o["usage"]})
    usages.append(o["usage"])
    logs.append(f"===== orchestrator (seed queue) =====\n{o['stdout']}")
    subtasks = _parse_subtasks(o["stdout"], delm_k * 2)
    decompose_fallback = not subtasks
    if decompose_fallback:
        subtasks = [question]  # degrade to one whole-question task, visibly in metadata

    board = _board_for(work_root, run_name, question_id, "p3v")
    board.seed_queue(subtasks)
    max_tasks = max(len(subtasks), delm_k * 2) + delm_k  # headroom for peer-pushed follow-ups

    peer_names = [f"peer{j}" for j in range(delm_k)]
    peer_dirs: dict[str, Path] = {}
    for name in peer_names:
        _c, _t, wd = _prepare(question_id, data_root=data_root, work_root=work_root,
                              run_name=run_name, no_data=no_data, language=language,
                              avoid_images=avoid_images, subdir=f"{question_id}/{name}")
        peer_dirs[name] = wd

    peer_answers: dict[str, str] = {name: "" for name in peer_names}  # last non-empty per peer
    start = time.monotonic()
    turns_used = 0
    any_timeout = False
    while (turns_used < delm_max_turns and board.open_count() > 0
           and time.monotonic() - start < T7_WALL_BUDGET_S):
        claims: list[tuple[str, str, str]] = []  # (peer, task_id, task_text)
        for name in peer_names:
            c = board.claim_open(name)
            if c is None:
                break
            claims.append((name, c[0], c[1]))
        if not claims:
            break
        section = build_board_section(board.digest(), board_dir=str(board.root), verified=True)
        dirs = [peer_dirs[p] for p, _, _ in claims]
        tasks = [build_delm_peer_prompt(question, ttext, section, language=language)
                 for _, _, ttext in claims]
        results = _solve_round(dirs, tasks, model, config, parallel_workers=parallel_workers,
                               stall_timeout=stall_timeout, max_timeout=max_timeout)
        for (name, tid, _), r in zip(claims, results):
            stages.append({"role": f"{name}[{tid}]", "num_actions": r["num_actions"],
                           "timed_out": r["timed_out"], "peak_rss_mb": r["peak_rss_mb"], **r["usage"]})
            usages.append(r["usage"])
            logs.append(f"===== {name} turn {turns_used + 1} ({tid}) =====\n{r['stdout']}")
            any_timeout = any_timeout or r["timed_out"]
            # board digest is what LATER peers/turns read: prefer a clean gist, then the
            # peer's answer, and only fall back to a raw stdout tail as a last resort (a
            # timed-out peer with neither still leaves *something*, but not garbage-first).
            board.post(name, r["gist"] or r["answer"] or r["stdout"][-1000:])
            if r["answer"]:
                peer_answers[name] = r["answer"]  # capture the peer's current-best OVERALL answer
            for nt in NEW_TASK_RE.findall(r["stdout"])[:1]:  # at most one follow-up per turn
                board.push_task(nt, max_total=max_tasks)
            board.mark_done(name, tid)
        _run_gate(board, question, peer_dirs, model, config,
                  stages=stages, usages=usages, logs=logs)
        turns_used += 1

    verified = board.read_verified()
    gate_fallback = not verified
    # The aggregator needs ANSWER-shaped candidates. Prefer the peers' own current-best
    # answers to the overall question (each cross-checked against the verified board they
    # read while solving); fall back to raw board gists only if no peer produced an answer.
    peer_ans = [f"[{p}] {a}" for p, a in peer_answers.items() if a]
    if peer_ans:
        candidates = peer_ans
        answer_source = "peer_answers"
    else:
        gists = verified if verified else board.read_posted()  # gate rejected everything -> raw fallback
        candidates = [f"[{g.peer}]\n{g.text}" for g in gists]
        answer_source = "board_gists"
    answer, agg_fell_back = _aggregate(_agg_dir(work_root / run_name / question_id), question,
                                       candidates, model, config, stages=stages, usages=usages, logs=logs)
    (out_dir / f"{question_id}.opencode.log").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text("\n\n".join(logs))

    return _emit(
        question_id, out_dir, answer=answer, cap=cap,
        task=build_task_prompt(question, language, no_data),
        nb=_richest_notebook(list(peer_dirs.values())), model=model, run_name=run_name,
        topology="T7", protocol="P3verified+queue(DeLM)",
        stages=stages, usages=usages,
        extra={"protocol_axis": "p3v", "delm_k": delm_k, "delm_max_turns": delm_max_turns,
               "turns_used": turns_used, "tasks_seeded": len(subtasks),
               "decompose_fallback": decompose_fallback, "gate_fallback": gate_fallback,
               "answer_source": answer_source,
               "n_candidates": len(candidates), "timed_out": any_timeout,
               "no_data": no_data, "avoid_images": avoid_images, "aggregated": True,
               "aggregator_fell_back": agg_fell_back, "answer_recovered": agg_fell_back,
               "peak_rss_mb": _peak(stages),
               "num_actions": sum(s.get("num_actions", 0) for s in stages),
               **board.counters()},
    )


# ============================================================================
# Dispatch
# ============================================================================
_TOPOLOGIES = {
    "single": t0_single, "t0": t0_single,
    "chain": t1_chain, "t1": t1_chain,
    "loop": t1c_loop, "t1c": t1c_loop,
    "parallel": t2_parallel, "t2": t2_parallel,
    "star": t3_star, "t3": t3_star,
    "moa": t5_moa, "t5": t5_moa,
    "debate": t6_debate, "t6": t6_debate,
    "delm": t7_delm, "t7": t7_delm,
}
_CANONICAL = {"single": "t0", "chain": "t1", "loop": "t1c", "parallel": "t2",
              "star": "t3", "moa": "t5", "debate": "t6", "delm": "t7"}


def run_topology(topology: str, question_id: str, out_dir: Path, *, data_root: Path,
                 work_root: Path, run_name: str, model: str = MODEL, config: str | None = None,
                 no_data: bool = False, language: str = "python", avoid_images: bool = True,
                 chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                 aggregate: bool | None = None, parallel_workers: int = 1,
                 protocol: str | None = None, star_k: int = 3, moa_n: int = 3,
                 moa_layers: int = 2, debate_m: int = 3, debate_r: int = 2,
                 delm_k: int = 3, delm_max_turns: int = 6,
                 stall_timeout: float = 600.0, max_timeout: float = 2700.0) -> Path:
    """Dispatch to a topology x protocol cell. `topology` is case-insensitive
    (single/t0, chain/t1, loop/t1c, parallel/t2, star/t3, moa/t5, debate/t6, delm/t7).
    `protocol=None` uses each topology's native default (see PROTOCOL_DEFAULT); invalid
    (topology, protocol) pairs raise, matching the study's validity map, so a typo can't
    silently run a degenerate cell. `aggregate=None` uses each cell's default (mandatory
    for the multi-candidate cells, off elsewhere)."""
    key = topology.strip().lower()
    if key not in _TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; choose from {sorted(_TOPOLOGIES)}")
    canon = _CANONICAL.get(key, key)
    proto = (protocol or PROTOCOL_DEFAULT[canon]).strip().lower()
    if proto not in PROTOCOL_VALIDITY[canon]:
        raise ValueError(
            f"protocol {proto!r} is not a valid column on topology {canon!r} "
            f"(valid: {sorted(PROTOCOL_VALIDITY[canon])}) — degenerate/empty cells are "
            f"rejected by design; see the validity map in the study docs")
    fn = _TOPOLOGIES[key]
    config = config or DEFAULT_CONFIG
    kwargs: dict[str, Any] = dict(
        data_root=data_root, work_root=work_root, run_name=run_name, model=model, config=config,
        no_data=no_data, language=language, avoid_images=avoid_images,
        chain_n=chain_n, loop_r=loop_r, parallel_k=parallel_k, parallel_workers=parallel_workers,
        protocol=proto, star_k=star_k, moa_n=moa_n, moa_layers=moa_layers,
        debate_m=debate_m, debate_r=debate_r, delm_k=delm_k, delm_max_turns=delm_max_turns,
        stall_timeout=stall_timeout, max_timeout=max_timeout,
    )
    if aggregate is not None:
        kwargs["aggregate"] = aggregate
    return fn(question_id, out_dir, **kwargs)
