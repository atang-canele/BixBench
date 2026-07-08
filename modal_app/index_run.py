"""Make a run browsable: flat index.csv + extracted notebooks + README.

Usage:
  uv run python modal_app/index_run.py study_runs/<run_dir>

Reads the per-question <qid>.json trajectories (and grades.csv if present) and writes,
inside <run_dir>:
  index.csv         one row per question: correct, answer vs ideal, cells, timeout, links
  notebooks/<qid>.ipynb   the agent's notebook, extracted so you can open it directly
  README.md         run summary + how to read the folder
The raw .json trajectories and .opencode.log traces stay in the sample-* subdir.
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path


def main(run_dir: str) -> None:
    run = Path(run_dir)
    sample_dirs = [p for p in run.glob("*") if p.is_dir() and p.name.startswith("sample")]
    if not sample_dirs:
        sys.exit(f"no sample-* dir under {run}")
    sample = sample_dirs[0]
    jsons = sorted(glob.glob(str(sample / "*.json")))
    if not jsons:
        sys.exit(f"no trajectory json under {sample}")

    # grades.csv (qid -> correct/eval_mode/note), if grading has been run
    grades = {}
    gp = run / "grades.csv"
    if gp.exists():
        for row in csv.DictReader(open(gp)):
            grades[row["qid"]] = row

    nbdir = run / "notebooks"
    nbdir.mkdir(exist_ok=True)
    import nbformat

    rows = []
    for jf in jsons:
        d = json.load(open(jf))
        qid = d["problem_id"]
        m = d.get("metadata", {})
        nb = d.get("nb") or {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        ncells = len(nb.get("cells", []))
        # extract the notebook so it can be opened directly
        nbpath = nbdir / f"{qid}.ipynb"
        try:
            nbformat.write(nbformat.from_dict(nb), str(nbpath))
        except Exception:
            nbpath.write_text(json.dumps(nb))
        g = grades.get(qid, {})
        ans = (d.get("agent_answer") or "").replace("<answer>", "").replace("</answer>", "").strip()
        rows.append({
            "qid": qid,
            "correct": g.get("correct", ""),
            "eval_mode": g.get("eval_mode", ""),
            "agent_answer": ans[:200],
            "ideal_answer": str(d.get("ideal_answer", ""))[:200],
            "n_cells": ncells,
            "answered": bool(ans),
            "timed_out": m.get("timed_out"),
            "timeout_reason": m.get("timeout_reason", ""),
            "num_actions": d.get("num_actions", ""),
            "trajectory": f"{sample.name}/{qid}.json",
            "log": f"{sample.name}/{qid}.opencode.log",
            "notebook": f"notebooks/{qid}.ipynb",
        })
    rows.sort(key=lambda r: r["qid"])

    with open(run / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # summary numbers
    n = len(rows)
    answered = sum(1 for r in rows if r["answered"])
    tos = sum(1 for r in rows if r["timed_out"])
    zero = sum(1 for r in rows if r["n_cells"] == 0)
    correct = sum(1 for r in rows if str(r["correct"]).lower() == "true")
    summ = {}
    sp = run / "summary.json"
    if sp.exists():
        summ = json.loads(sp.read_text()).get("grading", {})

    readme = f"""# Run: {run.name}

- **Questions:** {n}/205
- **Accuracy:** {summ.get('accuracy', f'{correct}/{n} (run grade_study.py)')}  {('by verifier: ' + json.dumps(summ.get('by_verifier', {}))) if summ else ''}
- **Answered (emitted <answer>):** {answered} ({100*answered//max(n,1)}%)
- **Timed out:** {tos}
- **Zero-cell notebooks:** {zero}

## How to read this folder
- `index.csv` — one row per question: correct?, agent vs ideal answer, #cells, timeout, and links.
- `notebooks/<qid>.ipynb` — the agent's actual notebook, open it in Jupyter/VS Code.
- `{sample.name}/<qid>.json` — full trajectory record (answer, ideal, notebook, metadata).
- `{sample.name}/<qid>.opencode.log` — raw OpenCode trace (what the agent did step by step).
- `grades.csv` / `summary.json` — grading output.

Start with `index.csv`; drill into a notebook or `.opencode.log` for any question of interest.
"""
    (run / "README.md").write_text(readme)
    print(f"wrote {run/'index.csv'}, {run/'README.md'}, and {n} notebooks/ files")
    print(f"summary: {answered}/{n} answered, {tos} timed_out, {zero} zero-cell, "
          f"accuracy={summ.get('accuracy','(ungraded)')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "study_runs/stock-opencode-default")
