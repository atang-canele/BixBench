"""Modal orchestration for the OpenCode BixBench harness.

Each capsule runs in its own Modal container (the container IS the sandbox — no
Docker-in-Docker). Results (the per-question .json) land on a Modal Volume and are
pulled locally for grading with the unchanged scratch_results/grade_study.py.

Prereqs (user, one-time):
  modal token new                                   # auth (interactive)
  modal secret create openrouter OPENROUTER_API_KEY=$(grep OPENROUTER_API_KEY .env | cut -d= -f2)

Usage:
  modal run modal_app/app.py --question-ids "bix-1-q1,bix-1-q2" --run-id smoke5
  # then pull + grade locally:
  modal volume get bixbench-results /<run_id> ./study_runs/ && uv run python scratch_results/grade_study.py study_runs/<run_id>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

# Make sibling modules importable both locally (modal_app/) and in-container, where
# app.py runs from /root but the code dir is mounted at /root/app (see add_local_dir).
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/root/app")
from image import image  # noqa: E402

APP_CODE_DIR = str(Path(__file__).parent)
REPO_ROOT = Path(__file__).resolve().parent.parent
image = image.add_local_dir(APP_CODE_DIR, remote_path="/root/app")

# Above this, a capsule is routed to the solo (non-packed) tier instead of the packed one.
# Set from real data (packed-validation-3, 26 questions, 2026-07-07): the tail splits
# cleanly — most capsules sit at ~1-2.5GB, the true outliers are 9.4/12.4/13.6GB, and the
# next-highest ("normal") value observed was 5.06GB. 6GB sits in that gap with margin on
# both sides.
HEAVY_RSS_THRESHOLD_MB = 6144.0


def _known_heavy_questions(threshold_mb: float = HEAVY_RSS_THRESHOLD_MB) -> set[str]:
    """Question IDs whose peak RSS exceeded threshold_mb in ANY past local run.

    Runs client-side (local entrypoint, before spawning) against study_runs/ on disk —
    peak_rss_mb has been recorded in every trajectory's metadata since the RSS sampler
    landed in harness.py, so this census grows automatically as normal runs accumulate,
    no separate tracking step needed. Unknown questions (never run, or run before the
    sampler existed) default to the packed tier — coverage improves run over run.
    """
    heavy: set[str] = set()
    # recursive glob: runs get reorganized into nested dirs (e.g. study_runs/topology-grid/
    # <run>/<model>/*.json), which the old fixed-depth study_runs/*/*/*.json pattern MISSED —
    # it saw only the flat legacy runs. `**` picks up trajectories at any depth.
    for f in REPO_ROOT.glob("study_runs/**/*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:  # noqa: BLE001 - skip unreadable/partial files
            continue
        rss = (d.get("metadata") or {}).get("peak_rss_mb")
        qid = d.get("problem_id")
        if rss is not None and qid and rss >= threshold_mb:
            heavy.add(qid)
    return heavy


def _registry_solo_questions() -> set[str]:
    """Capsules that DIED (failed to commit) in a past run, recorded in the capsule registry.
    They are force-routed to the big solo tier (run_one_topo: 48GB, no packing, long timeout)
    from the start, so k=3 and later runs NEVER repeat the discover-then-retry loop.

    This is the durable complement to _known_heavy_questions(): the RSS census can't catch a
    capsule that OOM'd, because it never committed a trajectory (hence no peak_rss on disk).
    The registry is the only record of those. Regenerate the registry after a run to append
    any newly-discovered casualties. Missing/unreadable registry -> empty set (no forcing)."""
    reg = REPO_ROOT / "study_runs" / "topology-grid" / "capsule_registry.json"
    try:
        return set(json.loads(reg.read_text()).get("died", {}))
    except Exception:  # noqa: BLE001
        return set()


app = modal.App("bixbench-opencode")
results_vol = modal.Volume.from_name("bixbench-results", create_if_missing=True)
# Capsule zips (some 300+MB) previously re-downloaded from HuggingFace + re-extracted into
# ephemeral /tmp on EVERY container, even across separate `modal run` invocations. Caching
# them on a persistent Volume means only the first-ever container to touch a given capsule
# pays the download+extract cost; every container after that (this run or a future one)
# just reads it off the Volume.
capsule_vol = modal.Volume.from_name("bixbench-capsules", create_if_missing=True)
openrouter = modal.Secret.from_name("openrouter")  # holds OPENROUTER_API_KEY


def _model_folder(model: str) -> str:
    """Filesystem-safe subfolder for a model slug, so multiple models can share a
    run_id without their per-question .json files colliding."""
    return "sample-" + model.replace("/", "_").replace(":", "_")


def _solve_impl(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                 config_file: str = "opencode.json", topology: str = "single",
                 chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                 aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                 star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                 debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                 delm_max_turns: int = 6) -> dict:
    """Runs the actual solve. Deliberately called ONLY from a function with no `/results`
    mount (see the _solve_* / run_one_* split below): `/results` holds every past run_id's
    trajectory json (each with `ideal_answer` in plaintext) plus any grades.csv ever
    written, and the solver's bash/read/glob tools have no sandbox — a solver that goes
    looking (confirmed happening in ~1.7% of grid1-t2 logs, 2026-07-08 audit) could read the
    answer key for the very question it's supposed to be solving. Writes the trajectory to
    LOCAL container disk (never a Volume) and returns its content over the Modal RPC
    boundary; the caller — which DOES have `/results` mounted, and never itself runs
    `opencode` — persists it. `/capsules` stays mounted here: it's raw per-capsule bio data
    with no `ideal_answer` embedded, and dropping it would force a re-download+re-extract
    of every capsule on every run.
    """
    sys.path.insert(0, "/root/app")
    from harness import MODEL

    model = model or MODEL
    out_dir = Path("/local_results") / run_id / _model_folder(model)
    # closed-book has no analysis to do, so use tighter timeouts (a stuck no-data run is
    # just a hang; a productive one answers in a couple of minutes).
    extra = dict(stall_timeout=180.0, max_timeout=600.0) if no_data else {}
    if not no_data:
        # pick up capsules any sibling container (this batch or a past run) already cached —
        # this container's view of the Volume is only fresh as of its last mount/reload.
        capsule_vol.reload()

    topo = topology.strip().lower()
    # T7 (DeLM) peers run a full multi-step analysis per claimed task; the 2700s default
    # ceiling was hit by heavy capsules (observed on bix-1-q2), collapsing the peer's work
    # to "cannot compute". Give T7 peers more room (3600s). Kept T7-specific — the other
    # cells validated fine at 2700. This stays coherent with run_one_topo's raised function
    # timeout (12000s) so a late long turn + gate + aggregator can't be killed mid-run.
    if topo in ("delm", "t7") and not no_data:
        extra = {**extra, "max_timeout": 3600.0}
    # ALL cells (incl. single/T0) go through run_topology so every run is instrumented
    # identically — n_llm_calls, per-stage tokens, peak_rss, and the session/subagent guard.
    # T0 -> t0_single with aggregate=False is a PURE single agent: one solver call, NO
    # aggregator (that would be multi-agent machinery and would contaminate the baseline).
    # The `build` solver in opencode_multiagent.json is bit-for-bit the same as opencode.json
    # (same model, task tool off), so this is the identical solving to the old run_capsule
    # path — just properly tracked instead of logging n_llm_calls=0.
    from topologies import run_topology

    cfg = f"/root/app/{config_file}" if config_file != "opencode.json" \
        else "/root/app/opencode_multiagent.json"
    path = run_topology(
        topo, question_id, out_dir=out_dir, data_root=Path("/capsules"),
        work_root=Path("/tmp/work"), model=model, run_name=_model_folder(model),
        config=cfg, no_data=no_data, chain_n=chain_n, loop_r=loop_r,
        parallel_k=parallel_k, aggregate=aggregate, protocol=protocol or None,
        parallel_workers=parallel_workers, star_k=star_k, moa_n=moa_n,
        moa_layers=moa_layers, debate_m=debate_m, debate_r=debate_r,
        delm_k=delm_k, delm_max_turns=delm_max_turns, **extra,
    )
    if not no_data:
        capsule_vol.commit()  # persist any newly-downloaded capsule for future containers/runs
    log_path = path.parent / f"{path.stem}.opencode.log"
    return {
        "run_name": _model_folder(model),
        "question_id": question_id,
        "json_name": path.name,
        "trajectory_json": json.loads(path.read_text()),
        "log_text": log_path.read_text() if log_path.exists() else "",
        "model": model,
        "topo": topo,
    }


def _persist(result: dict, run_id: str) -> str:
    """Writes a solved trajectory (returned over the RPC boundary from a _solve_* call) to
    `/results`. Runs in a function that has `/results` mounted but never runs `opencode` —
    the answer-key archive and the untrusted agent execution never share a container."""
    out_dir = Path("/results") / run_id / result["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / result["json_name"]).write_text(json.dumps(result["trajectory_json"], indent=2))
    if result["log_text"]:
        (out_dir / f"{Path(result['json_name']).stem}.opencode.log").write_text(result["log_text"])
    results_vol.commit()
    return f"{result['model']} {result['question_id']} [{result['topo']}] -> {result['json_name']}"


# Two tiers sharing the same implementation. Packed: most capsules (~1-2.5GB) pack 4-to-a-
# container safely. Solo (heavy): capsules with history of exceeding HEAVY_RSS_THRESHOLD_MB
# get their own dedicated container — no @modal.concurrent means Modal defaults to exactly
# 1 input per container, i.e. the original pre-packing behavior, sized for the observed
# max (13.6GB) with headroom rather than reusing the full packed-tier ceiling.
#
# 2026-07-09 SPLIT (answer-key leak fix): each tier used to be ONE function with BOTH
# `/results` and `/capsules` mounted, running `opencode` directly — so the solver's own
# bash/read tools shared a container with the entire historical results archive. Now each
# tier is TWO functions: a `_solve_*` (no `/results`, runs `opencode`) and a thin
# `run_one*` wrapper (`/results` only, never runs `opencode`) that calls it via `.remote()`
# and persists what comes back. `.remote()` from inside a `spawn()`ed function is still a
# server-side call — this preserves the "survives local disconnect" property `main()`
# relies on. `run_one`/`run_one_heavy`/`run_one_topo` keep their exact names/signatures so
# `main()`'s existing tier-routing logic below is untouched.
_SOLVE_KWARGS = dict(
    image=image,
    secrets=[openrouter],
    volumes={"/capsules": capsule_vol},  # deliberately NO /results — see _solve_impl docstring
    # 7200s whole-capsule ceiling for ALL tiers (was 3600 on the packed tier). Multi-call
    # cells (chain=3, loop=3, debate up to 9 sequential solves) on a slow capsule were hitting
    # the 3600s wall and dying before committing — the biggest driver of n<205. run_one_topo
    # already used 7200; this makes it uniform so no cell is starved of time.
    timeout=7200,
    cpu=4.0,
    retries=1,
)
# The wrapper's own timeout must exceed its solve tier's (it blocks on .remote() for the
# whole solve) — margin, not a hard requirement, since Modal doesn't need them to match.
_PERSIST_KWARGS = dict(image=image, volumes={"/results": results_vol}, timeout=7260, retries=1)


@app.function(memory=32768, **_SOLVE_KWARGS)
# target_inputs matters as much as max_inputs: without it, Modal's autoscaler targets
# ~1 input/container whenever it has capacity to scale out, only bursting toward
# max_inputs when container startup can't keep pace with a sudden spike. Confirmed on a
# live 190-question run (2026-07-07) that reached ~191 containers for ~190 tasks — no
# packing at all — because target_inputs was left unset. Small (8-26 question) validation
# batches misleadingly looked packed only because the burst outran container cold-start
# time. Setting target_inputs=4 (matching max_inputs) tells the autoscaler to actually
# aim for 4-per-container as steady state, not just as a rare overflow ceiling.
@modal.concurrent(max_inputs=4, target_inputs=4)
def _solve_packed(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                   config_file: str = "opencode.json", topology: str = "single",
                   chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                   aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                   star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                   debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                   delm_max_turns: int = 6) -> dict:
    return _solve_impl(question_id, run_id, no_data, model, config_file, topology,
                        chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                        star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)


@app.function(**_PERSIST_KWARGS)
def run_one(question_id: str, run_id: str, no_data: bool = False, model: str = "",
            config_file: str = "opencode.json", topology: str = "single",
            chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
            aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
            star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
            debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
            delm_max_turns: int = 6) -> str:
    result = _solve_packed.remote(question_id, run_id, no_data, model, config_file, topology,
                                   chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                                   star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)
    return _persist(result, run_id)


# Real per-topology RSS census (grid1-*, 2026-07-07, ~1200 samples across T0/T1/T1c/T2):
# max observed for the topologies actually routed here (T0/T1/T1c/T2 — T3/T5/T6/T7 go to
# run_one_topo below) was 18.1GB (T1/chain). 20480 left only ~10% headroom, and the same
# capsule has been observed swinging from ~2GB to ~12GB across separate runs (agent
# exploration path isn't deterministic) — thin margin given that variance. Bumped for
# headroom, not because 20480 was observed failing.
@app.function(memory=24576, **_SOLVE_KWARGS)
def _solve_heavy(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                  config_file: str = "opencode.json", topology: str = "single",
                  chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                  aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                  star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                  debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                  delm_max_turns: int = 6) -> dict:
    return _solve_impl(question_id, run_id, no_data, model, config_file, topology,
                        chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                        star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)


@app.function(**_PERSIST_KWARGS)
def run_one_heavy(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                   config_file: str = "opencode.json", topology: str = "single",
                   chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                   aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                   star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                   debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                   delm_max_turns: int = 6) -> str:
    result = _solve_heavy.remote(question_id, run_id, no_data, model, config_file, topology,
                                  chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                                  star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)
    return _persist(result, run_id)


# Multi-solver topology cells (T3/T5/T6/T7, and T2 with intra-container threads) get a
# dedicated SOLO tier: k concurrent solvers + jupyter kernels in one container rules out
# packing, needs more headroom than the packed ceiling, and the many sequential rounds
# need a longer function lifetime than 3600s (T7 budgets 5400s for its turn loop alone —
# see topologies.T7_WALL_BUDGET_S). memory is a first guess: calibrate from smoke
# peak_rss_mb per stage before any grid run.
@app.function(memory=49152, **{**_SOLVE_KWARGS, "timeout": 12000})
def _solve_topo(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                 config_file: str = "opencode.json", topology: str = "single",
                 chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                 aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                 star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                 debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                 delm_max_turns: int = 6) -> dict:
    return _solve_impl(question_id, run_id, no_data, model, config_file, topology,
                        chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                        star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)


@app.function(**{**_PERSIST_KWARGS, "timeout": 12060})
def run_one_topo(question_id: str, run_id: str, no_data: bool = False, model: str = "",
                  config_file: str = "opencode.json", topology: str = "single",
                  chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3,
                  aggregate: bool = False, protocol: str = "", parallel_workers: int = 1,
                  star_k: int = 3, moa_n: int = 3, moa_layers: int = 2,
                  debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
                  delm_max_turns: int = 6) -> str:
    result = _solve_topo.remote(question_id, run_id, no_data, model, config_file, topology,
                                 chain_n, loop_r, parallel_k, aggregate, protocol, parallel_workers,
                                 star_k, moa_n, moa_layers, debate_m, debate_r, delm_k, delm_max_turns)
    return _persist(result, run_id)


# Topologies that run multiple solvers per capsule — routed to run_one_topo.
_MULTI_SOLVER_TOPOLOGIES = {"star", "t3", "moa", "t5", "debate", "t6", "delm", "t7"}


@app.local_entrypoint()
def main(question_ids: str, run_id: str = "opencode-smoke", no_data: bool = False,
         models: str = "", config_file: str = "opencode.json", topology: str = "single",
         chain_n: int = 3, loop_r: int = 2, parallel_k: int = 3, aggregate: bool = False,
         protocol: str = "", parallel_workers: int = 1, star_k: int = 3, moa_n: int = 3,
         moa_layers: int = 2, debate_m: int = 3, debate_r: int = 2, delm_k: int = 3,
         delm_max_turns: int = 6, solo: bool = False):
    """question_ids: comma-separated list, e.g. 'bix-1-q1,bix-1-q2'.

    --no-data runs a CLOSED-BOOK baseline: no capsule data is staged, the agent answers
    from its own knowledge only. Measures memorization / benchmark contamination.

    --models: comma-separated OpenRouter model list (default: the pinned DeepSeek V4 Flash).
    Every (model x question) pair is spawned; each model's results land in its own
    subfolder so they don't collide. Use for cross-model landscape probes.

    --topology: which topology x protocol cell to run (default 'single' = the locked
    baseline). Options: single/t0, chain/t1 (--chain-n N refiners), loop/t1c
    (--loop-r R gen<->critic rounds), parallel/t2 (--parallel-k K ensemble),
    star/t3 (--star-k workers), moa/t5 (--moa-n x --moa-layers), debate/t6
    (--debate-m x --debate-r rounds), delm/t7 (--delm-k peers, --delm-max-turns).
    --protocol picks the context-protocol column (p0|p1|p2|p3raw|p3v; default = the
    topology's native protocol; invalid pairs are rejected). --parallel-workers runs
    a cell's concurrent solves on threads inside its container. --aggregate routes the
    final answer through the fixed aggregator (mandatory for the multi-candidate cells;
    the matched-compute anchor variant elsewhere). Topology runs use
    opencode_multiagent.json. Multi-solver cells route to the solo run_one_topo tier
    (48GB, 7200s).

    Uses spawn() (fire-and-forget): each capsule runs as an independent server-side
    function that commits its own result to the Volume, so the run survives the local
    client / session disconnecting (a .map() coordinated by this entrypoint does NOT).
    Poll the Volume for results:  modal volume ls bixbench-results /<run_id>/...
    """
    if question_ids.strip() == "all":
        import datasets
        qids = [r["question_id"] for r in datasets.load_dataset("futurehouse/bixbench", split="train")]
    else:
        qids = [q.strip() for q in question_ids.split(",") if q.strip()]
    model_list = [m.strip() for m in models.split(",") if m.strip()] or [""]

    heavy_ids = _known_heavy_questions() if not no_data else set()
    # HARD RULE: capsules on the registry died-list ALWAYS get the big solo tier, in every
    # cell, from the start — so we never repeat the discover-then-retry loop on the k=3
    # duplicates. (Distinct from --solo, which forces the whole run onto solo.)
    solo_ids = _registry_solo_questions() if not no_data else set()
    topo = topology.strip().lower()
    # --solo forces the big solo tier (48GB / no packing / long timeout) for EVERY spawn,
    # regardless of topology. Use it to retry died capsules: max memory + time + no packing
    # contention gives the OOM/timeout casualties their best shot, and it also works around the
    # RSS-census blind spot (a capsule that OOM'd never committed its peak_rss, so the census
    # can't know it's heavy — --solo doesn't rely on that history).
    is_topo_tier = topo in _MULTI_SOLVER_TOPOLOGIES or parallel_workers > 1 or solo
    calls = []
    n_heavy = n_solo = 0
    for m in model_list:
        for q in qids:
            # priority: (1) whole-run solo tier (multi-solver cell / --solo), OR a registry
            # died-list capsule → run_one_topo; (2) RSS-heavy history → run_one_heavy;
            # (3) everything else → the packed tier.
            if is_topo_tier or q in solo_ids:
                fn = run_one_topo
                n_solo += (not is_topo_tier) and (q in solo_ids)
            elif q in heavy_ids:
                fn = run_one_heavy
                n_heavy += 1
            else:
                fn = run_one
            calls.append(fn.spawn(q, run_id=run_id, no_data=no_data, model=m, config_file=config_file,
                                   topology=topology, chain_n=chain_n, loop_r=loop_r,
                                   parallel_k=parallel_k, aggregate=aggregate, protocol=protocol,
                                   parallel_workers=parallel_workers, star_k=star_k, moa_n=moa_n,
                                   moa_layers=moa_layers, debate_m=debate_m, debate_r=debate_r,
                                   delm_k=delm_k, delm_max_turns=delm_max_turns))
    mode = "CLOSED-BOOK (no data)" if no_data else "full (with data)"
    if is_topo_tier:
        print(f"routed ALL {len(calls)} to the solo topology tier (48GB; multi-solver cell / --solo)")
    else:
        print(f"routed {n_solo} registry-died -> solo tier, {n_heavy}/{len(calls)} RSS-heavy -> heavy tier "
              f"(threshold {HEAVY_RSS_THRESHOLD_MB:.0f}MB); rest packed")
    print(f"spawned {len(calls)} run(s) [{len(model_list)} model(s) x {len(qids)} q] "
          f"as run_id={run_id} topology={topology} [{mode}] (running server-side)")
    print(f"pull when done: modal volume get bixbench-results /{run_id} ./study_runs/")
