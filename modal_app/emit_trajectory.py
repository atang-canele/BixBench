"""Build and write the per-question `.json` that BixBench grading consumes.

Schema mirrors `TrajectoryGenerator.store_trajectory` (bixbench/generate_trajectories.py:228).
The grader (scratch_results/grade_study.py) only needs problem_id / agent_answer /
ideal_answer / question_format; postprocessing.py also reads nb / mcq_* / actions /
refusal_option, so we emit the full set for compatibility with both.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def collect_notebook_stats(nb: dict[str, Any]) -> dict[str, int]:
    """Best-effort reproduction of fhda.collect_notebook_stats keys from a notebook dict.

    `nb` is metadata (not part of the correctness grade), so approximate counts are fine.
    """
    stats = {
        "code_lines": 0, "comment_lines": 0, "markdown_lines": 0,
        "code_cells": 0, "markdown_cells": 0, "images": 0, "tables": 0,
        "r_cells": 0, "bash_cells": 0, "shell_commands": 0,
    }
    for cell in (nb or {}).get("cells", []):
        ctype = cell.get("cell_type")
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        lines = src.splitlines()
        if ctype == "markdown":
            stats["markdown_cells"] += 1
            stats["markdown_lines"] += len(lines)
            continue
        if ctype != "code":
            continue
        stats["code_cells"] += 1
        for ln in lines:
            s = ln.strip()
            if s.startswith("#"):
                stats["comment_lines"] += 1
            elif s:
                stats["code_lines"] += 1
            if s.startswith("!"):
                stats["shell_commands"] += 1
        if src.lstrip().startswith("%%bash") or src.lstrip().startswith("%%R"):
            if "%%bash" in src:
                stats["bash_cells"] += 1
            if "%%R" in src:
                stats["r_cells"] += 1
        # count image/table outputs
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if any(k.startswith("image/") for k in data):
                stats["images"] += 1
            if "text/html" in data and "<table" in "".join(data.get("text/html", "")):
                stats["tables"] += 1
    return stats


def build_trajectory(
    *,
    problem_id: str,
    agent_answer: str | None,
    ideal_answer: str,
    problem: str,
    nb: dict[str, Any],
    question_format: str,
    model: str,
    run_name: str,
    metadata: dict[str, Any] | None = None,
    mcq_options: list | None = None,
    mcq_question: str = "",
    refusal_option: bool = True,
    refusal_options: str | None = None,
) -> dict[str, Any]:
    num_actions = int((metadata or {}).get("num_actions", 0))
    return {
        "problem_id": problem_id,
        "agent_answer": agent_answer,
        "ideal_answer": ideal_answer,
        "problem": problem,
        "mcq_options": mcq_options or [],
        "mcq_question": mcq_question,
        "notebook_stats": collect_notebook_stats(nb),
        "num_actions": num_actions,
        "actions": num_actions,  # postprocessing.py reads "actions"; store both
        "question_format": question_format,
        "refusal_option": refusal_option,
        "model": model,
        "metadata": {k: v for k, v in (metadata or {}).items() if k != "local_data_folder"},
        "refusal_options": refusal_options,
        "nb": nb,
        "run_name": run_name,
        "avoid_images": bool((metadata or {}).get("avoid_images", True)),
    }


def write_trajectory(traj: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{traj['problem_id']}.json"
    path.write_text(json.dumps(traj, indent=2, default=str))
    return path
