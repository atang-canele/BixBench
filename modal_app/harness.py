"""Core OpenCode BixBench harness — solve one capsule, emit a gradable trajectory.

Self-contained: imports only stdlib + datasets/huggingface_hub + nbformat + the sibling
modal_app modules, so it runs unchanged locally and inside the Modal image (which does
NOT install bixbench/fhda/aviary/ldp).

Pipeline per capsule:
  1. resolve the capsule (dataset row + extracted data dir)
  2. stage data into a workdir + write AGENTS.md (system prompt)
  3. run `opencode run` headless (DeepSeek V4 Flash via opencode.json)
  4. extract <answer>...</answer> from OpenCode's final output
  5. read the notebook.ipynb the agent produced (or a stub)
  6. write <problem_id>.json in the grading schema
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import datasets
from huggingface_hub import hf_hub_download

from prompts import build_system_prompt, build_task_prompt
from emit_trajectory import build_trajectory, write_trajectory

HF_REPO = "futurehouse/bixbench"
MODEL = "openrouter/deepseek/deepseek-v4-flash"
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")  # strip terminal color/format codes

_DATASET_CACHE: dict[str, dict[str, Any]] = {}
_dataset_lock = threading.Lock()

# Many questions share one capsule zip (e.g. bix-10-q1..q7 all pull the same
# CapsuleFolder). With @modal.concurrent, several of those can call resolve_capsule()
# on separate threads at once, and two threads racing shutil.unpack_archive/move into
# the same extract_dir corrupts it. Serialize per-zip so only the first thread for a
# given capsule downloads/extracts; the rest see it already populated.
_capsule_locks: dict[str, threading.Lock] = {}
_capsule_locks_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _capsule_locks_guard:
        if key not in _capsule_locks:
            _capsule_locks[key] = threading.Lock()
        return _capsule_locks[key]


_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _tree_rss_bytes(root_pid: int) -> int:
    """Sum RSS of `root_pid` and all its descendants, read straight from /proc.

    This is the real per-capsule memory footprint: the opencode process plus the
    bash / python-kernel / R children it spawns to run the notebook. Dependency-free
    (no psutil — not in the from-history image). Returns 0 on non-Linux (local Mac
    runs have no /proc) so run_local.py still works; robust to PIDs dying mid-scan.
    """
    proc_root = Path("/proc")
    if not proc_root.exists():
        return 0
    # map pid -> (ppid, rss_bytes) for every live process, tolerating races
    procs: dict[int, tuple[int, int]] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            # /proc/<pid>/stat: fields after "(comm)" are space-split; ppid is the 2nd.
            # split on ") " to survive comms containing spaces/parens.
            ppid = int((entry / "stat").read_text().rsplit(") ", 1)[1].split()[1])
            rss_pages = int((entry / "statm").read_text().split()[1])
        except (OSError, IndexError, ValueError):
            continue  # process exited between listing and read
        procs[pid] = (ppid, rss_pages * _PAGE_SIZE)
    # walk down from root_pid collecting it + all transitive children
    total = 0
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen or pid not in procs:
            continue
        seen.add(pid)
        total += procs[pid][1]
        stack.extend(child for child, (ppid, _) in procs.items() if ppid == pid)
    return total


def _load_dataset() -> dict[str, dict[str, Any]]:
    if not _DATASET_CACHE:
        with _dataset_lock:
            if not _DATASET_CACHE:
                rows = datasets.load_dataset(HF_REPO, split="train").to_list()
                for r in rows:
                    _DATASET_CACHE[r["question_id"]] = r
    return _DATASET_CACHE


def _extract_capsule(zip_path: Path, extract_dir: Path) -> None:
    """Port of TrajectoryGenerator._extract_and_process_files: unpack the capsule zip,
    hoist the Data/ contents up, drop the reference Notebook/ and any .ipynb.

    Extracts into a private staging dir and atomically renames into place. data_root may
    be a shared Modal Volume (cached across containers/runs, not just threads within one
    container), and Volumes give no cross-container locking — the in-process _lock_for()
    only protects threads inside a single container. Building the full result in isolation
    and rename()-ing it in means two containers racing the same capsule's first extraction
    each produce a complete, uncorrupted copy; whichever renames first wins and the loser's
    rename() fails (target dir exists) rather than half-overwriting the winner's files.
    """
    staging_dir = Path(tempfile.mkdtemp(dir=str(extract_dir.parent), prefix=f".{extract_dir.name}.tmp-"))
    shutil.unpack_archive(str(zip_path), str(staging_dir))
    data_folder = next((p for p in staging_dir.rglob("*") if p.is_dir() and "Data" in p.name), None)
    if data_folder is None:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise FileNotFoundError("no 'Data' directory in capsule")
    for item in data_folder.iterdir():
        shutil.move(str(item), str(staging_dir / item.name))
    shutil.rmtree(data_folder)
    nb_folder = next((p for p in staging_dir.rglob("*") if p.is_dir() and "Notebook" in p.name), None)
    if nb_folder is not None:
        shutil.rmtree(nb_folder)
    for ipynb in staging_dir.glob("*.ipynb"):
        ipynb.unlink()
    zip_path.unlink(missing_ok=True)
    try:
        staging_dir.rename(extract_dir)
    except OSError:
        shutil.rmtree(staging_dir, ignore_errors=True)  # another container won the race first


def resolve_capsule(question_id: str, data_root: Path) -> dict[str, Any]:
    row = _load_dataset()[question_id]
    zip_name = row["data_folder"]
    extract_dir = data_root / zip_name.replace(".zip", "")
    with _lock_for(zip_name):
        if not (extract_dir.exists() and any(extract_dir.iterdir())):
            data_root.mkdir(parents=True, exist_ok=True)
            # Download to a genuinely ephemeral local dir, NOT data_root — data_root may be
            # a mounted Modal Volume, and hf_hub_download's cache/lock file handling can
            # leave the downloaded zip looking "open" on a Volume-backed path, which makes
            # capsule_vol.commit() fail with ConflictError and silently drops the whole
            # capsule result (observed 2026-07-07: 2/8 capsules lost this way in ram-probe-1,
            # no exception surfaced to Modal, just a missing trajectory json). Only the
            # extracted directory (via _extract_capsule's staging+rename) ever touches the
            # Volume; the zip itself never does.
            with tempfile.TemporaryDirectory() as tmp_dl_dir:
                hf_hub_download(repo_id=HF_REPO, filename=zip_name, local_dir=tmp_dl_dir, repo_type="dataset")
                _extract_capsule(Path(tmp_dl_dir) / zip_name, extract_dir)
    return {**row, "local_dir": extract_dir}


def _stage_workdir(work_dir: Path, capsule_dir: Path, system_prompt: str) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    for item in capsule_dir.iterdir():
        dst = work_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
    # OpenCode reads AGENTS.md from the project root as system-level instructions.
    (work_dir / "AGENTS.md").write_text(system_prompt)


def _run_opencode(work_dir: Path, task: str, model: str, opencode_config: str | None = None,
                  stall_timeout: float = 600.0, max_timeout: float = 2700.0,
                  agent: str | None = None) -> tuple[str, int, bool, str, int]:
    """Run `opencode run` headless in work_dir; return (final_stdout, num_actions).

    Uses default (formatted) output and scrapes it — robust to not knowing the exact
    JSON event schema. The <answer> tags are recovered from the full stdout regardless
    of formatting.

    opencode_config is passed explicitly (not via a shared os.environ mutation) because
    concurrent capsules in the same container (@modal.concurrent) run on separate threads
    that share process-wide env — two threads racing different config files could clobber
    each other's setting between it being set and this subprocess launching.

    agent selects a named OpenCode agent via `--agent` (e.g. the fixed `aggregator` or
    `critic` defined in opencode_multiagent.json). Default (None) runs the built-in `build`
    solver — the same agent every prior single-agent run used.
    """
    # Only pass through what opencode/the underlying toolchain actually needs. Blindly
    # inheriting the whole parent environment (the old `dict(os.environ)`) leaked the REAL
    # launch-time location via PWD/OLDPWD (and locally, `uv run`'s VIRTUAL_ENV) straight into
    # the solver's subprocess — even with `cwd=` below correctly set to the isolated workdir,
    # a solver that reads its own env got a live pointer to the actual repo and used it
    # (2026-07-09: a T2 replica `cd`'d to the real repo root and overwrote a tracked
    # notebook.ipynb there). cwd= isolates where the process STARTS; this isolates what it
    # can learn about where it REALLY is.
    _ENV_ALLOWLIST = (
        "PATH", "HOME", "LANG", "LC_ALL", "TERM",
        "OPENROUTER_API_KEY",
        "SSL_CERT_FILE", "SSL_CERT_DIR",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    )
    env = {k: v for k, v in os.environ.items() if k in _ENV_ALLOWLIST}
    env["OPENCODE_CONFIG"] = opencode_config or str(Path(__file__).parent / "opencode.json")
    # OpenCode keeps a single shared workspace/session SQLite DB under
    # $XDG_DATA_HOME/opencode/ (default ~/.local/share/opencode). Concurrent `opencode run`
    # subprocesses in the same container (@modal.concurrent) share $HOME and therefore this
    # DB, and race its CREATE TABLE schema migration on first use — observed in practice as
    # "Error: Unexpected error / Failed query: CREATE TABLE `workspace`" with an empty
    # answer, no exception raised up to Modal (so retries=1 never kicks in). Giving each
    # capsule its own XDG_DATA_HOME avoids the shared DB entirely. Leaves XDG_CACHE_HOME
    # (the models.dev catalog fetched on cold start) shared/default so that cache stays warm.
    env["XDG_DATA_HOME"] = str(work_dir / ".opencode-data")
    # --auto: headless mode must auto-approve tool use (bash/edit/write) or the agent
    # cannot execute any code.
    # --format json: emit per-step JSON events incl. {"tokens":{...},"cost":X} on each
    # step_finish, so we can account tokens+cost per question (INCLUDING any subagent steps,
    # which stream into the same output). The <answer> tags still appear literally in the
    # assistant text parts, so answer extraction is unaffected.
    cmd = ["opencode", "run", "--auto", "--format", "json", "-m", model]
    if agent:
        cmd += ["--agent", agent]
    cmd.append(task)

    # No-progress watchdog: let the agent run as long as it keeps PRODUCING OUTPUT,
    # but kill it if output stalls for `stall_timeout` (a hang — e.g. the old Explore
    # subagent stall), or if total time exceeds `max_timeout` (a generous backstop
    # against genuine infinite loops). This finishes slow-but-working runs while
    # catching hangs in ~stall_timeout instead of wasting the whole ceiling.
    log_path = work_dir / "_opencode_stream.log"
    timed_out = False
    reason = ""
    peak_rss = 0  # peak RSS (bytes) of the opencode process tree — the per-capsule footprint
    with open(log_path, "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env, stdout=fh, stderr=subprocess.STDOUT)
        start = time.monotonic()
        last_change = start
        last_size = 0
        while proc.poll() is None:
            time.sleep(15)
            # sample the whole opencode subtree's RSS each tick; keep the max
            peak_rss = max(peak_rss, _tree_rss_bytes(proc.pid))
            try:
                size = log_path.stat().st_size
            except OSError:
                size = last_size
            now = time.monotonic()
            if size > last_size:
                last_size, last_change = size, now
            if now - last_change > stall_timeout:
                timed_out, reason = True, f"stalled_{int(stall_timeout)}s_no_output"
                proc.terminate()
                break
            if now - start > max_timeout:
                timed_out, reason = True, f"ceiling_{int(max_timeout)}s"
                proc.terminate()
                break
        try:
            proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            proc.kill()
    out = log_path.read_text(errors="replace")
    # tool-invocation count from the JSON stream: each tool call is a part with
    # type "tool" (the old word-boundary regex matched "tool/read/write" inside JSON
    # keys and wildly overcounted, e.g. 250 vs the real ~33).
    num_actions = out.count('"type":"tool"')
    return out, num_actions, timed_out, reason, peak_rss


# per-step usage from --format json `step_finish` events; sums across ALL steps in the
# run (incl. any subagent steps, which stream into the same output). Parse the JSONL
# properly rather than regex: OpenCode's real schema is
#   {"type":"step_finish",...,"part":{...,"cost":X,"tokens":{"input":N,"output":N,
#    "reasoning":N,"cache":{"read":N,"write":N}}}}
# i.e. cost comes BEFORE tokens and there is NO "total" key — a field-order/`total`
# regex silently matches nothing and records zeros. JSON parsing is order-agnostic.
def _parse_usage(out: str) -> dict[str, Any]:
    import json as _json

    cost = inp = outp = reason = cache_r = cache_w = tot = steps = 0
    for line in out.splitlines():
        line = line.strip()
        if '"step_finish"' not in line and '"step-finish"' not in line:
            continue
        try:
            e = _json.loads(line)
        except Exception:  # noqa: BLE001 - skip any non-JSON / partial line
            continue
        part = e.get("part", e) if isinstance(e, dict) else {}
        tk = (part or {}).get("tokens")
        if not isinstance(tk, dict):
            continue
        i = int(tk.get("input", 0) or 0)
        o = int(tk.get("output", 0) or 0)
        r = int(tk.get("reasoning", 0) or 0)
        cache = tk.get("cache") or {}
        cr = int(cache.get("read", 0) or 0)
        cw = int(cache.get("write", 0) or 0)
        inp += i; outp += o; reason += r; cache_r += cr; cache_w += cw
        # OpenCode's own per-step "total" includes cache-read (billed) tokens; prefer it,
        # else reconstruct the same definition (input+output+reasoning+cache_read).
        tot += int(tk.get("total") or (i + o + r + cr))
        cost += float(part.get("cost", 0) or 0)
        steps += 1
    return {
        "cost_usd": round(cost, 6),
        "input_tokens": inp,
        "output_tokens": outp,
        "reasoning_tokens": reason,
        "cache_read_tokens": cache_r,
        "cache_write_tokens": cache_w,
        "total_tokens": tot,
        "llm_steps": steps,
    }


_SESSION_ID_RE = re.compile(r"ses_[A-Za-z0-9]+")


def _all_sessions_usage(out: str, work_dir: Path, opencode_config: str | None) -> dict[str, Any]:
    """Sum cost/tokens across ALL OpenCode sessions this capsule touched — primary AND any
    subagent (child) sessions. This is the ONLY way to account subagent tokens: child
    sessions do NOT appear in the primary `--format json` stream (`_parse_usage` above is
    primary-only).

    Session IDs are scraped from the run's own stream `out` — the primary's `sessionID`
    appears on every event and each subagent's child id appears in its task-tool result
    (`<task id="ses_...">`). (`opencode session list` returns empty in this headless/isolated
    context, but `opencode export <id>` works by id.) Each capsule has an isolated
    XDG_DATA_HOME so the DB holds only this capsule's sessions. `opencode export <id>` ->
    {"info": {"cost": X, "tokens": {...}}} is that session's total. Returns {} on failure so
    the caller keeps the primary-only numbers.
    """
    import json as _json

    ids = sorted(set(_SESSION_ID_RE.findall(out or "")))
    if not ids:
        return {}
    env = dict(os.environ)
    env["XDG_DATA_HOME"] = str(work_dir / ".opencode-data")
    env["OPENCODE_CONFIG"] = opencode_config or str(Path(__file__).parent / "opencode.json")
    cost = inp = outp = reason = cache_r = n = 0
    for sid in ids:
        try:
            ex = subprocess.run(["opencode", "export", sid], env=env, cwd=str(work_dir),
                                capture_output=True, text=True, timeout=60)
            info = (_json.loads(ex.stdout or "{}") or {}).get("info", {}) or {}
            tk = info.get("tokens", {}) or {}
            if not tk and not info.get("cost"):
                continue  # id that didn't resolve to a real session
            cost += float(info.get("cost", 0) or 0)
            inp += int(tk.get("input", 0) or 0)
            outp += int(tk.get("output", 0) or 0)
            reason += int(tk.get("reasoning", 0) or 0)
            cache_r += int((tk.get("cache") or {}).get("read", 0) or 0)
            n += 1
        except Exception:  # noqa: BLE001
            continue
    if not n:
        return {}
    return {
        "all_sessions_cost_usd": round(cost, 6),
        "all_sessions_input_tokens": inp,
        "all_sessions_output_tokens": outp,
        "all_sessions_total_tokens": inp + outp + reason + cache_r,
        "n_sessions": n,  # >1 => subagent(s) were used; subagent cost = all_sessions - (primary) cost_usd
    }


def _read_notebook(work_dir: Path) -> dict[str, Any]:
    """Find the agent's notebook anywhere under work_dir (it doesn't always write to
    the exact ./notebook.ipynb path), and return the richest one (most cells)."""
    import nbformat

    candidates = [p for p in work_dir.rglob("*.ipynb") if ".ipynb_checkpoints" not in str(p)]
    best, best_cells = None, -1
    for p in candidates:
        try:
            nb = dict(nbformat.read(str(p), as_version=4))
        except Exception:
            continue
        n = len(nb.get("cells", []))
        # prefer notebook.ipynb on ties, else the one with the most cells
        score = n + (1 if p.name == "notebook.ipynb" else 0) * 0.5
        if score > best_cells:
            best, best_cells = nb, score
    if best is not None:
        return best
    # minimal valid stub so postprocessing loads without error (nb is metadata)
    return {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def run_capsule(
    question_id: str,
    out_dir: Path,
    *,
    data_root: Path,
    work_root: Path,
    run_name: str = "opencode-deepseek-v4-flash",
    model: str = MODEL,
    language: str = "python",
    avoid_images: bool = True,
    stall_timeout: float = 600.0,
    max_timeout: float = 2700.0,
    no_data: bool = False,
    opencode_config: str | None = None,
) -> Path:
    """Solve one capsule and emit a gradable trajectory.

    no_data=True runs a CLOSED-BOOK baseline: the capsule zip is NOT downloaded and NO
    data files are staged — the agent gets only the question and must answer from its own
    knowledge. This measures memorization / benchmark contamination (how much of the score
    survives with zero data). Grading is identical (still joins the dataset ideal answer).
    """
    system_prompt = build_system_prompt(language=language, avoid_images=avoid_images,
                                         no_data=no_data)
    if no_data:
        cap = _load_dataset()[question_id]  # row only; no HF download / extract
    else:
        cap = resolve_capsule(question_id, data_root)
    task = build_task_prompt(question=cap["question"], language=language, no_data=no_data)

    work_dir = (work_root / run_name / question_id).absolute()
    if no_data:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "AGENTS.md").write_text(system_prompt)  # empty workdir, no data
    else:
        _stage_workdir(work_dir, cap["local_dir"], system_prompt)

    stdout, num_actions, timed_out, reason, peak_rss = _run_opencode(
        work_dir, task, model, opencode_config=opencode_config,
        stall_timeout=stall_timeout, max_timeout=max_timeout)
    stdout = ANSI_RE.sub("", stdout)
    matches = ANSWER_RE.findall(stdout)
    # take the LAST <answer> emitted (the agent's final answer); empty if none
    # (empty -> grader marks it no_answer, which is honest — no garbage tail).
    agent_answer = f"<answer>{matches[-1].strip()}</answer>" if matches else ""

    # save the raw OpenCode output next to the result for diagnosis (timeout vs
    # prompt-non-adherence vs early failure). Cheap, and lost otherwise (ephemeral /tmp).
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.opencode.log").write_text(stdout)

    nb = _read_notebook(work_dir)
    traj = build_trajectory(
        problem_id=question_id,
        agent_answer=agent_answer,
        ideal_answer=cap.get("ideal", ""),
        problem=task,
        nb=nb,
        question_format="open",
        model=model,
        run_name=run_name,
        metadata={"num_actions": num_actions, "avoid_images": avoid_images,
                  "capsule_uuid": cap.get("capsule_uuid"), "timed_out": timed_out,
                  "timeout_reason": reason, "no_data": no_data,
                  "peak_rss_mb": round(peak_rss / (1024 * 1024), 1), **_parse_usage(stdout),
                  # all-session totals (incl. subagent/child sessions), from the isolated
                  # per-capsule store; cost_usd above is primary-only. n_sessions>1 => subagents ran.
                  **_all_sessions_usage(stdout, work_dir, opencode_config)},
    )
    return write_trajectory(traj, out_dir)
