"""Audit cross-agent context isolation in topology×protocol runs.

The grid's multi-solver cells (T2/T3/T5/T6/T7) put each agent in its OWN workdir
(`.../<qid>/rep0`, `/w1`, `/prop2`, `/dbt0`, `/peerN`, `/orch`) and are SUPPOSED to
exchange context only through supervisor-mediated channels (the compact <handoff>,
<gist>, or the board digest injected into a later prompt). Nothing is meant to cross
laterally by one agent reading another agent's files.

But those workdirs are SIBLINGS under one `<qid>/` parent, so an agent with bash/read
tools *could* `ls ../rep1/` and read a peer's notebook — which would silently break the
P0 "isolated" claim and confound the whole protocol axis. This script quantifies whether
that actually happens, by parsing the `.opencode.log` traces and, for every tool event,
comparing the ACCESSING stage's own agent index against the agent index embedded in the
path it touched.

It ALSO catches a second, nastier leak found 2026-07-08 (`grid1-t2/bix-8-q3`): a solver
`cd /tmp`-ing (or `read`ing an absolute `/tmp/...` path) instead of trusting its assigned
relative cwd. `work_root` is ALWAYS `/tmp/work/...` (harness.py / app.py) — nothing
legitimate ever lives loose at bare `/tmp` — so any reference to `/tmp` or `/tmp/<x>`
where `<x>` doesn't start with `work/` is a genuine escape from the agent's own workdir
tree to the shared container root. Since `parallel_workers=1` runs k replicas
SEQUENTIALLY in one container, a later replica can find (and silently adopt) an earlier
replica's leftover `/tmp/notebook.ipynb` — turning what looks like independent
self-consistency agreement into one replica copying another's answer. This is flagged as
its own `root_escape` violation kind, separate from lateral `repN`<->`repM` reads.

It also reports, per topology, the distinct OpenCode session count per question (each
agent should be its own session — no single continuation) and, for T1/T1c, how often a
later worker re-reads the shared notebook.ipynb (an intended channel, reported not flagged).

Usage:
  uv run python scratch_results/audit_isolation.py study_runs/topology-grid
  uv run python scratch_results/audit_isolation.py study_runs/topology-grid/grid1-t2 --show
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# `===== replica 2 (pass 1) =====`, `===== worker 0 (relay pass) =====`,
# `===== proposer 1 layer 2 =====`, `===== agent 0 round 1 =====`,
# `===== peer1 turn 3 (t2) =====`, `===== orchestrator (decompose) =====`,
# `===== aggregator =====`, `===== gate xyz =====`, `===== critic round 1 =====`
SECTION_RE = re.compile(r"^=====\s*(.*?)\s*=====\s*$")

# Map a section label to (role, own_index). own_index is None for non-indexed roles
# (orchestrator/aggregator/gate/generator/critic/revise) whose isolation we don't police
# laterally (aggregator runs in a clean sibling dir; orchestrator in /orch).
_LABEL_PATTERNS = [
    ("rep", re.compile(r"replica\s+(\d+)")),
    ("rep", re.compile(r"\brep(\d+)\b")),
    ("w", re.compile(r"worker\s+(\d+)")),
    ("prop", re.compile(r"proposer\s+(\d+)")),
    ("dbt", re.compile(r"agent\s+(\d+)")),
    ("peer", re.compile(r"\bpeer(\d+)\b")),
]

# An agent index embedded in a filesystem path: `/rep2/`, `/w0/`, `/prop1/`, `/dbt0/`,
# `/peer3/`. Also `/orch/` and the sibling `__agg` / `__board` dirs (accessing those from
# a worker is a lateral read too).
PATH_AGENT_RE = re.compile(r"/(rep|w|prop|dbt|peer)(\d+)/")
PATH_SPECIAL_RE = re.compile(r"/[^/]*?(__agg|__board)/|/orch/")

# Any `/tmp` or `/tmp/<x>...` token inside a path or bash command. `work_root` is ALWAYS
# `/tmp/work/...` (app.py/harness.py) so `/tmp/work/...` is legitimate; anything else
# rooted at bare `/tmp` (`/tmp`, `/tmp/notebook.ipynb`, `/tmp/foo.xlsx`, ...) is a leak to
# the shared container root, reachable by every stage running in that same container.
TMP_REF_RE = re.compile(r"/tmp(?:/[^\s'\"();&|<>]*)?")

# tool-call inputs that carry a path or a shell command
_PATH_KEYS = ("filePath", "path", "file", "notebookPath")


def _is_root_escape(tmp_ref: str) -> bool:
    """True if a matched `/tmp...` token points outside the legitimate `/tmp/work/` tree."""
    if tmp_ref == "/tmp":
        return True
    rest = tmp_ref[len("/tmp/"):] if tmp_ref.startswith("/tmp/") else ""
    return not (rest == "work" or rest.startswith("work/"))


def _label_role(label: str) -> tuple[str, int | None]:
    low = label.lower()
    for role, pat in _LABEL_PATTERNS:
        m = pat.search(low)
        if m:
            return role, int(m.group(1))
    return low.split()[0] if low.split() else low, None


def _iter_events(section_text: str):
    for line in section_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            yield json.loads(line)
        except Exception:  # noqa: BLE001 - partial / non-JSON line
            continue


def _paths_and_cmds(ev: dict) -> tuple[list[str], list[str]]:
    """Return (file_paths, bash_commands) referenced by a tool_use event."""
    part = ev.get("part") or {}
    if part.get("type") != "tool":
        return [], []
    inp = ((part.get("state") or {}).get("input")) or {}
    paths = [str(inp[k]) for k in _PATH_KEYS if inp.get(k)]
    cmds = [str(inp["command"])] if inp.get("command") else []
    if inp.get("pattern") and inp.get("path"):  # grep/glob rooted at a path
        paths.append(str(inp["path"]))
    return paths, cmds


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split a concatenated multi-stage log into (label, body) sections. A single-agent
    T0 log has no `=====` header — treat the whole file as one 'solver' section."""
    lines = text.splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_label: str | None = None
    cur: list[str] = []
    for ln in lines:
        m = SECTION_RE.match(ln)
        if m:
            if cur_label is not None:
                sections.append((cur_label, cur))
            cur_label, cur = m.group(1), []
        else:
            cur.append(ln)
    if cur_label is not None:
        sections.append((cur_label, cur))
    if not sections:  # no headers -> single-session log
        sections = [("solver", lines)]
    return [(lbl, "\n".join(body)) for lbl, body in sections]


def audit_log(path: Path) -> dict:
    """Audit one <qid>.opencode.log. Returns per-file findings."""
    text = path.read_text(errors="replace")
    sessions: set[str] = set()
    violations: list[dict] = []
    notebook_rereads = 0  # T1/T1c intended-channel signal
    stages = 0

    for label, body in _split_sections(text):
        stages += 1
        role, own_idx = _label_role(label)
        for ev in _iter_events(body):
            sid = ev.get("sessionID") or (ev.get("part") or {}).get("sessionID")
            if sid:
                sessions.add(sid)
            paths, cmds = _paths_and_cmds(ev)
            for ref in paths + cmds:
                # notebook re-read (any stage reading a notebook.ipynb) — informational
                if "notebook.ipynb" in ref:
                    notebook_rereads += 1
                # lateral cross-agent access: only meaningful when THIS stage is an
                # indexed agent and the path names a DIFFERENT indexed agent.
                if own_idx is not None:
                    for m in PATH_AGENT_RE.finditer(ref):
                        other_role, other_idx = m.group(1), int(m.group(2))
                        if (other_role, other_idx) != (role, own_idx):
                            violations.append({
                                "kind": "lateral", "stage": label, "role": role,
                                "own_idx": own_idx, "accessed": f"{other_role}{other_idx}",
                                "ref": ref[:200],
                            })
                    if PATH_SPECIAL_RE.search(ref):
                        violations.append({
                            "kind": "special", "stage": label, "role": role,
                            "own_idx": own_idx, "accessed": "agg/board/orch", "ref": ref[:200],
                        })
                # container-root escape: ANY stage (indexed or not) referencing bare /tmp
                # instead of its assigned /tmp/work/... tree. Indexed roles (rep/w/prop/dbt/
                # peer) are the dangerous case — a shared, mutable /tmp lets one replica's
                # leftovers silently become another's starting state (see module docstring).
                for m in TMP_REF_RE.finditer(ref):
                    if _is_root_escape(m.group()):
                        violations.append({
                            "kind": "root_escape", "stage": label, "role": role,
                            "own_idx": own_idx, "accessed": m.group(), "ref": ref[:200],
                        })
    return {
        "qid": path.stem.replace(".opencode", ""),
        "n_sessions": len(sessions),
        "n_stages": stages,
        "violations": violations,
        "notebook_rereads": notebook_rereads,
    }


def _topo_of(run_dir: Path) -> str:
    # study_runs/topology-grid/grid1-t2 -> t2 ; fall back to dir name
    name = run_dir.name.lower()
    m = re.search(r"(t\d+c?|single|chain|loop|parallel|star|moa|debate|delm)$", name)
    return m.group(1) if m else name


def audit_run(run_dir: Path, show: bool = False) -> dict:
    logs = sorted(run_dir.rglob("*.opencode.log"))
    per_file = [audit_log(p) for p in logs]

    def _has(r: dict, kind: str, *, indexed_only: bool = False) -> bool:
        return any(v["kind"] == kind and (not indexed_only or v["own_idx"] is not None)
                   for v in r["violations"])

    lateral = [r for r in per_file if _has(r, "lateral") or _has(r, "special")]
    root_escape_any = [r for r in per_file if _has(r, "root_escape")]
    root_escape_indexed = [r for r in per_file if _has(r, "root_escape", indexed_only=True)]
    sess_counts = defaultdict(int)
    for r in per_file:
        sess_counts[r["n_sessions"]] += 1
    summary = {
        "run": run_dir.name,
        "topology": _topo_of(run_dir),
        "n_logs": len(per_file),
        "logs_with_lateral_access": len(lateral),
        "logs_with_root_escape": len(root_escape_any),
        "logs_with_indexed_root_escape": len(root_escape_indexed),
        "session_count_distribution": dict(sorted(sess_counts.items())),
        "total_notebook_rereads": sum(r["notebook_rereads"] for r in per_file),
    }
    flagged = [r for r in per_file if r["violations"]]
    if show and flagged:
        summary["examples"] = [
            {"qid": r["qid"], "violations": r["violations"][:5]} for r in flagged[:10]
        ]
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", help="a run dir, a parent of run dirs, or a single .opencode.log")
    ap.add_argument("--show", action="store_true", help="print example violations")
    args = ap.parse_args()

    target = Path(args.target)
    if target.is_file():
        print(json.dumps(audit_log(target), indent=2))
        return

    # a run dir has sample-* subdirs with logs directly; a parent has run-dir children
    run_dirs = [target] if any(target.rglob("*.opencode.log")) and \
        list(target.glob("sample*")) else \
        sorted(d for d in target.iterdir() if d.is_dir() and any(d.rglob("*.opencode.log")))
    if not run_dirs:
        run_dirs = [target]

    results = [audit_run(d, show=args.show) for d in run_dirs]
    results = [r for r in results if r["n_logs"]]
    print(json.dumps(results, indent=2))

    # verdict line per run
    print("\n=== VERDICT ===")
    for r in results:
        lat = r["logs_with_lateral_access"]
        esc = r["logs_with_indexed_root_escape"]
        tags = []
        if lat:
            tags.append(f"LATERAL ACCESS in {lat}/{r['n_logs']}")
        if esc:
            tags.append(f"ROOT ESCAPE (indexed) in {esc}/{r['n_logs']}")
        tag = " | ".join(tags) if tags else "CLEAN"
        print(f"{r['run']:28s} [{r['topology']:6s}] sessions={r['session_count_distribution']}  {tag}")


if __name__ == "__main__":
    main()
