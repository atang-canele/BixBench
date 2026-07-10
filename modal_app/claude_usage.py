"""Price + subscription-usage summary for the Claude CLI harness.

Reads the trajectory JSONs a run wrote (study_runs/<run_id>/sample-claude-haiku/*.json),
sums the API-equivalent cost the CLI reported per capsule, and estimates what fraction of a
Claude subscription's WEEKLY allowance that represents.

Why an estimate: Claude Code does NOT expose remaining subscription usage headlessly (only
the interactive `/usage` command shows the live 5-hour + weekly bars). What we DO get per
call is `total_cost_usd` — the API-equivalent price of the tokens spent. So we meter in
API-dollar-equivalents and divide by a per-plan weekly budget. Those weekly budgets are
ROUGH public-guidance approximations (Anthropic publishes usage in tokens/messages per
rolling window, not a single dollar cap) — treat the % as an order-of-magnitude gauge and
confirm against `/usage`. Override the budget with --plan / BIXBENCH_CLAUDE_PLAN, or set an
exact figure with BIXBENCH_CLAUDE_WEEKLY_USD.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Rough API-$-equivalent WEEKLY allowance per plan. Estimates only — Anthropic enforces
# rolling-window token/message quotas, not a dollar cap, and the effective ceiling varies
# with model mix and demand. Ballpark figures for gauging; override as noted above.
PLAN_WEEKLY_USD = {
    "pro": 250.0,     # Pro ($20/mo): the smallest weekly allowance
    "max5": 1250.0,   # Max 5x ($100/mo): ~5x Pro
    "max20": 5000.0,  # Max 20x ($200/mo): ~20x Pro
}
DEFAULT_PLAN = "max5"  # user confirmed Max 5x (2026-07-09); override per-run with --plan


def _load_trajs(out_dir: Path) -> list[dict[str, Any]]:
    trajs = []
    for p in sorted(out_dir.glob("*.json")):
        try:
            trajs.append(json.loads(p.read_text()))
        except Exception:  # noqa: BLE001
            continue
    return trajs


def summarize_run(out_dir: Path, plan: str | None = None) -> dict[str, Any]:
    """Print and return a price + subscription-% summary for one run directory."""
    plan = (plan or os.environ.get("BIXBENCH_CLAUDE_PLAN") or DEFAULT_PLAN).lower()
    weekly_usd = float(os.environ.get("BIXBENCH_CLAUDE_WEEKLY_USD",
                                      PLAN_WEEKLY_USD.get(plan, PLAN_WEEKLY_USD[DEFAULT_PLAN])))

    trajs = _load_trajs(out_dir)
    n = len(trajs)
    total_cost = 0.0
    total_tokens = 0
    answered = 0
    timed_out = 0
    for t in trajs:
        m = t.get("metadata", {}) or {}
        total_cost += float(m.get("cost_usd", 0) or 0)
        total_tokens += int(m.get("total_tokens", 0) or 0)
        if t.get("agent_answer"):
            answered += 1
        if m.get("timed_out"):
            timed_out += 1

    pct_week = (total_cost / weekly_usd * 100.0) if weekly_usd else 0.0
    per_cap = (total_cost / n) if n else 0.0
    # extrapolate a full 205-question run
    full205_cost = per_cap * 205
    full205_pct = (full205_cost / weekly_usd * 100.0) if weekly_usd else 0.0

    print("── Claude CLI run summary ─────────────────────────────────────────")
    print(f"  capsules run       : {n}  (answered {answered}, timed out {timed_out})")
    print(f"  API-equiv cost     : ${total_cost:.4f}  (${per_cap:.4f}/capsule)")
    print(f"  tokens (all kinds) : {total_tokens:,}")
    print(f"  subscription plan  : {plan}  (~${weekly_usd:,.0f}/week API-equiv, ESTIMATE)")
    print(f"  this run ≈         : {pct_week:.3f}% of the weekly allowance")
    print(f"  full 205-q run ≈   : ${full205_cost:.2f}  ≈ {full205_pct:.1f}% of the week")
    print("  NOTE: %s are estimates — run `claude` then `/usage` for the live bars." % "%")
    print("────────────────────────────────────────────────────────────────────")

    return {
        "n": n, "answered": answered, "timed_out": timed_out,
        "total_cost_usd": round(total_cost, 6), "cost_per_capsule": round(per_cap, 6),
        "total_tokens": total_tokens, "plan": plan, "weekly_usd": weekly_usd,
        "pct_week": pct_week, "full205_cost": full205_cost, "full205_pct": full205_pct,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", type=Path, help="study_runs/<run_id>/sample-claude-haiku")
    ap.add_argument("--plan", default=None)
    args = ap.parse_args()
    summarize_run(args.out_dir, plan=args.plan)
