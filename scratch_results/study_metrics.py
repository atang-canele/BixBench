"""Per-call / per-question token, cost and latency tracking for BixBench study runs.

The BixBench harness discards token usage. But lmi's LLMModel calls
`self.llm_result_callback(result)` for every completion, and each LLMResult
carries prompt_count / completion_count / timing / model / cost. ldp builds a
fresh `LiteLLMModel(config=config)` per LLM call in
`ldp.graph.common_ops.LLMCallOp`, so monkeypatching `LiteLLMModel.__init__` to
attach a recorder callback captures EVERY call, regardless of agent type.

Each record is tagged with the current (question_id, agent_step) set by the
rollout loop. Rollouts run sequentially (batch_size=1) so tagging is race-free.
"""
from __future__ import annotations

import json
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import lmi

# ---- context set by the rollout loop -----------------------------------------
# ContextVars so concurrent rollouts (batch_size > 1) each keep their own
# (qid, step) tag: each rollout runs in its own asyncio task, which owns its
# context copy, and the LLM-result callback fires down the same task's await
# chain — so it reads the right question/step even with parallel questions.
_qid_var: ContextVar[str | None] = ContextVar("study_qid", default=None)
_step_var: ContextVar[int | None] = ContextVar("study_step", default=None)
_call_index: dict[str, int] = {}
_fh = None
_lock = threading.Lock()
records: list[dict[str, Any]] = []


def set_context(qid: str | None = None, step: int | None = None) -> None:
    if qid is not None:
        _qid_var.set(qid)
    if step is not None:
        _step_var.set(step)


def _safe_cost(result) -> float | None:
    try:
        c = result.cost
        return float(c) if c is not None else None
    except Exception:
        return None


def _recorder(result) -> None:
    qid = _qid_var.get()
    step = _step_var.get()
    with _lock:
        idx = _call_index.get(qid, 0)
        _call_index[qid] = idx + 1
    rec = {
        "qid": qid,
        "agent_step": step,
        "call_index": idx,          # monotonic LLM-call index within this question
        "wall_time": time.time(),
        "model": getattr(result, "model", None),
        "prompt_tokens": getattr(result, "prompt_count", None),
        "completion_tokens": getattr(result, "completion_count", None),
        "cost_usd": _safe_cost(result),
        "s_to_first_token": getattr(result, "seconds_to_first_token", None),
        "s_to_last_token": getattr(result, "seconds_to_last_token", None),
    }
    with _lock:
        records.append(rec)
        if _fh is not None:
            _fh.write(json.dumps(rec) + "\n")
            _fh.flush()


def install(metrics_path: str | Path) -> None:
    """Patch LiteLLMModel so every constructed instance records to metrics_path."""
    global _fh
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    _fh = open(metrics_path, "a")  # noqa: SIM115

    _OrigInit = lmi.LiteLLMModel.__init__

    def _patched_init(self, *args, **kwargs):
        _OrigInit(self, *args, **kwargs)
        # attach our recorder unless the caller supplied their own
        if getattr(self, "llm_result_callback", None) is None:
            self.llm_result_callback = _recorder

    # idempotent: don't double-wrap on re-import
    if not getattr(lmi.LiteLLMModel.__init__, "_study_patched", False):
        _patched_init._study_patched = True
        lmi.LiteLLMModel.__init__ = _patched_init


def aggregate() -> dict[str, Any]:
    """Per-question and overall totals from the in-memory records."""
    by_q: dict[str, dict[str, Any]] = {}
    for r in records:
        q = by_q.setdefault(
            r["qid"],
            {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "cost_usd": 0.0, "max_agent_step": -1},
        )
        q["llm_calls"] += 1
        q["prompt_tokens"] += r["prompt_tokens"] or 0
        q["completion_tokens"] += r["completion_tokens"] or 0
        q["cost_usd"] += r["cost_usd"] or 0.0
        if r["agent_step"] is not None:
            q["max_agent_step"] = max(q["max_agent_step"], r["agent_step"])
    total = {
        "questions": len(by_q),
        "llm_calls": sum(q["llm_calls"] for q in by_q.values()),
        "prompt_tokens": sum(q["prompt_tokens"] for q in by_q.values()),
        "completion_tokens": sum(q["completion_tokens"] for q in by_q.values()),
        "cost_usd": round(sum(q["cost_usd"] for q in by_q.values()), 6),
    }
    return {"per_question": by_q, "total": total}


def close() -> None:
    global _fh
    if _fh is not None:
        _fh.close()
        _fh = None
