"""Single-agent BixBench harness driven by the **Claude Code CLI** (`claude -p`).

This is the OpenCode harness's twin (see harness.py), swapping the solver: instead of
`opencode run ... deepseek-v4-flash` via OpenRouter, it runs the local `claude` CLI in
headless print mode. The point is BILLING — `claude -p` uses whatever auth Claude Code
has configured, which on this machine is a Claude subscription (OAuth), NOT the Anthropic
API. So a run here draws down the subscription's usage limits instead of spending
OpenRouter/API dollars. The CLI still reports `total_cost_usd` per capsule (what the same
tokens WOULD cost on the API), which is the "gauge on price" this harness exists to give.

Pipeline per capsule (identical seams to harness.run_capsule, so grading is unchanged):
  1. resolve the capsule (reuse harness.resolve_capsule)
  2. stage data into a workdir + write CLAUDE.md (Claude Code reads it from the project
     root as system-level instructions — the analog of OpenCode's AGENTS.md)
  3. run `claude -p "<task>" --model <m> --output-format json --dangerously-skip-permissions`
  4. extract <answer>...</answer> from the CLI's final `result` text
  5. read the notebook.ipynb the agent produced (reuse harness._read_notebook)
  6. write <problem_id>.json in the grading schema (reuse emit_trajectory)

Run it via run_claude_local.py; grade with the unchanged scratch_results/grade_study.py.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from prompts import build_system_prompt, build_task_prompt
from emit_trajectory import build_trajectory, write_trajectory
from harness import (
    ANSWER_RE,
    ANSI_RE,
    resolve_capsule,
    _read_notebook,
    _load_dataset,
)

# `claude --model <alias>` resolves the alias to the current model. "haiku" -> the latest
# Haiku (claude-haiku-4-5 as of writing) — the cheap tier the price gauge wants.
DEFAULT_MODEL = "haiku"


def _stage_workdir_claude(work_dir: Path, capsule_dir: Path, system_prompt: str) -> None:
    """Stage capsule data into work_dir and drop the system prompt as CLAUDE.md.

    Mirrors harness._stage_workdir but writes CLAUDE.md (Claude Code's project-memory
    file) instead of AGENTS.md (OpenCode's). Claude Code auto-loads CLAUDE.md from the
    working directory, so this delivers the same system-level instructions.
    """
    import shutil

    work_dir.mkdir(parents=True, exist_ok=True)
    for item in capsule_dir.iterdir():
        dst = work_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
    (work_dir / "CLAUDE.md").write_text(system_prompt)


def _run_claude(work_dir: Path, task: str, model: str,
                max_timeout: float = 1800.0) -> tuple[dict[str, Any], str, bool, str]:
    """Run `claude -p` headless in work_dir; return (parsed_json, raw_stdout, timed_out, reason).

    Uses `--output-format json`, which emits a single JSON object at the end carrying the
    final assistant text (`.result`), token `.usage`, and `.total_cost_usd`.
    `--dangerously-skip-permissions` is the headless analog of OpenCode's `--auto`: without
    it, bash/write tool calls are not auto-approved and the agent can't build or execute the
    notebook. It is acceptable here because each capsule runs in an isolated staged workdir
    OUTSIDE the repo (see run_claude_local's work_root default).

    Auth is NOT injected: we intentionally do NOT set ANTHROPIC_API_KEY, so the CLI falls
    back to the Claude Code subscription OAuth credential — the whole reason for this harness.
    """
    # Don't leak an API key into the child even if the parent shell has one set: that would
    # silently switch billing back to the API and defeat the subscription-billing purpose.
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}

    cmd = [
        "claude", "-p", task,
        "--model", model,
        "--output-format", "json",
        "--dangerously-skip-permissions",
    ]

    log_path = work_dir / "_claude_stream.log"
    timed_out, reason = False, ""
    with open(log_path, "wb") as fh:
        proc = subprocess.Popen(cmd, cwd=str(work_dir), env=env,
                                stdout=fh, stderr=subprocess.STDOUT)
        start = time.monotonic()
        while proc.poll() is None:
            time.sleep(5)
            if time.monotonic() - start > max_timeout:
                timed_out, reason = True, f"ceiling_{int(max_timeout)}s"
                proc.terminate()
                break
        try:
            proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            proc.kill()

    raw = log_path.read_text(errors="replace")
    parsed: dict[str, Any] = {}
    # With --output-format json the whole stdout is one JSON object; parse it. On timeout
    # the process was killed mid-run and stdout may be empty/partial -> parsed stays {}.
    try:
        parsed = json.loads(raw.strip())
    except Exception:  # noqa: BLE001
        # tolerate trailing noise: try the last JSON-looking line
        for line in reversed(raw.strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except Exception:  # noqa: BLE001
                    continue
    return parsed, raw, timed_out, reason


def _usage_fields(parsed: dict[str, Any]) -> dict[str, Any]:
    """Flatten the CLI result JSON's usage/cost into trajectory metadata fields.

    total_cost_usd is the API-equivalent cost of the tokens spent (what this WOULD cost on
    the Anthropic API) — the price gauge. On a subscription it is not actually billed; it
    counts against subscription usage limits instead.
    """
    usage = parsed.get("usage") or {}
    return {
        "cost_usd": round(float(parsed.get("total_cost_usd", 0) or 0), 6),
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "output_tokens": int(usage.get("output_tokens", 0) or 0),
        "cache_read_tokens": int(usage.get("cache_read_input_tokens", 0) or 0),
        "cache_write_tokens": int(usage.get("cache_creation_input_tokens", 0) or 0),
        "total_tokens": (int(usage.get("input_tokens", 0) or 0)
                         + int(usage.get("output_tokens", 0) or 0)
                         + int(usage.get("cache_read_input_tokens", 0) or 0)
                         + int(usage.get("cache_creation_input_tokens", 0) or 0)),
        "num_turns": int(parsed.get("num_turns", 0) or 0),
        "duration_ms": int(parsed.get("duration_ms", 0) or 0),
        "cli_is_error": bool(parsed.get("is_error", False)),
        "cli_stop_reason": parsed.get("stop_reason"),
        "service_tier": (usage.get("service_tier") or ""),
    }


def run_capsule_claude(
    question_id: str,
    out_dir: Path,
    *,
    data_root: Path,
    work_root: Path,
    run_name: str = "sample-claude-haiku",
    model: str = DEFAULT_MODEL,
    language: str = "python",
    avoid_images: bool = True,
    max_timeout: float = 1800.0,
    no_data: bool = False,
) -> Path:
    """Solve one capsule with the Claude Code CLI and emit a gradable trajectory."""
    system_prompt = build_system_prompt(language=language, avoid_images=avoid_images,
                                         no_data=no_data)
    if no_data:
        cap = _load_dataset()[question_id]
    else:
        cap = resolve_capsule(question_id, data_root)
    task = build_task_prompt(question=cap["question"], language=language, no_data=no_data)

    work_dir = (work_root / run_name / question_id).absolute()
    if no_data:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "CLAUDE.md").write_text(system_prompt)
    else:
        _stage_workdir_claude(work_dir, cap["local_dir"], system_prompt)

    parsed, raw, timed_out, reason = _run_claude(
        work_dir, task, model, max_timeout=max_timeout)

    # The agent's final answer is in parsed["result"]; fall back to the whole raw stream.
    result_text = ANSI_RE.sub("", str(parsed.get("result", "")))
    matches = ANSWER_RE.findall(result_text) or ANSWER_RE.findall(ANSI_RE.sub("", raw))
    agent_answer = f"<answer>{matches[-1].strip()}</answer>" if matches else ""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{question_id}.claude.log").write_text(raw)

    nb = _read_notebook(work_dir)
    resolved_model = ""
    mu = parsed.get("modelUsage") or {}
    if mu:
        resolved_model = next(iter(mu.keys()), "")
    traj = build_trajectory(
        problem_id=question_id,
        agent_answer=agent_answer,
        ideal_answer=cap.get("ideal", ""),
        problem=task,
        nb=nb,
        question_format="open",
        model=resolved_model or f"claude-cli:{model}",
        run_name=run_name,
        metadata={"avoid_images": avoid_images, "capsule_uuid": cap.get("capsule_uuid"),
                  "timed_out": timed_out, "timeout_reason": reason, "no_data": no_data,
                  "solver": "claude-cli", "cli_model_alias": model,
                  **_usage_fields(parsed)},
    )
    return write_trajectory(traj, out_dir)
