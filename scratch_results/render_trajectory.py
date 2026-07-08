"""Render a BixBench agentic trajectory into a READABLE step-by-step HTML trace.

Shows, per step: the tool the agent invoked, the code it wrote, the tool's
short result, and (for cell edits) that cell's actual execution output pulled
from the final notebook. Drops the giant cumulative notebook re-dumps that make
the raw trajectory unreadable.

Usage:
  uv run python scratch_results/render_trajectory.py <trajectory_base> <notebook.ipynb>
"""
import html
import json
import sys

base = sys.argv[1] if len(sys.argv) > 1 else "data/trajectories/sample-deepseek-v4/bix-1-q1"
nb_path = sys.argv[2] if len(sys.argv) > 2 else (
    "data/workspace/sample-deepseek-v4/33b801bb-9b47-4a0a-9314-05325c82fde7/bix-1-q1/notebook.ipynb"
)

summary = json.load(open(base + ".json"))
steps = [t for t in (json.loads(l) for l in open(base + ".jsonl").read().splitlines()) if t]
nb = json.load(open(nb_path))


def esc(x):
    return html.escape(str(x))


def trunc(s, n=1400):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n… [+{len(s)-n} more chars]"


def cell_output_text(cell):
    """Flatten a notebook cell's outputs into plain text."""
    parts = []
    for o in cell.get("outputs", []):
        ot = o.get("output_type")
        if ot == "stream":
            parts.append("".join(o.get("text", [])))
        elif ot in ("execute_result", "display_data"):
            data = o.get("data", {})
            if "text/plain" in data:
                parts.append("".join(data["text/plain"]))
        elif ot == "error":
            parts.append(f"[{o.get('ename')}] {o.get('evalue')}")
    return "".join(parts).strip()


BOILERPLATE = ". Based on this reasoning, let's select the appropriate tool!"


def extract_thought(transition):
    """The real reasoning lives in the agent's message history, not action.value.
    Pull the newest assistant 'Thought:' for this step and strip harness boilerplate."""
    msgs = transition.get("next_agent_state", {}).get("messages", [])
    for m in reversed(msgs):
        c = m.get("content")
        if m.get("role") == "assistant" and isinstance(c, str) and "Thought" in c:
            c = c.replace(BOILERPLATE, "").replace("Based on this reasoning, let's select the appropriate tool!", "")
            c = c.replace("Action:", "").strip()
            c = c[len("Thought:"):].strip() if c.startswith("Thought:") else c
            return c
    return ""


nb_cells = nb.get("cells", [])
cards = []
for t in steps:
    ts = t["timestep"]
    val = t["action"]["value"]
    tcs = val.get("tool_calls") or []
    thought = extract_thought(t)
    blocks = []
    if thought:
        blocks.append(f'<div class="lbl">thought</div><div class="reason">{esc(thought)}</div>')
    for tc in tcs:
        fn = tc["function"]["name"]
        raw = tc["function"]["arguments"]
        if fn == "INVALID":
            blocks.append('<div class="invalid">⚠ malformed tool call (model emitted invalid JSON args — skipped, agent retried next step)</div>')
            continue
        try:
            args = json.loads(raw)
        except Exception:
            blocks.append(f'<div class="invalid">⚠ unparseable args</div><pre>{esc(trunc(raw))}</pre>')
            continue
        if fn in ("edit_cell",) and "contents" in args:
            idx = args.get("idx")
            code = args["contents"]
            out = cell_output_text(nb_cells[idx]) if isinstance(idx, int) and idx < len(nb_cells) else ""
            blocks.append(
                f'<div class="fn">▶ {esc(fn)} <span class="idx">cell #{esc(idx)}</span></div>'
                f'<div class="lbl">code written</div><pre class="code">{esc(code)}</pre>'
                + (f'<div class="lbl">output</div><pre class="out">{esc(trunc(out))}</pre>' if out else '<div class="noout">(no output captured)</div>')
            )
        else:
            # short tools like list_workdir, submit_answer
            argstr = ", ".join(f"{k}={v}" for k, v in args.items()) or "(no args)"
            # short tool result from the observation
            res = ""
            for o in t.get("next_observation") or []:
                if isinstance(o, dict) and o.get("role") == "tool":
                    res = str(o.get("content", ""))
                    break
            blocks.append(
                f'<div class="fn">▶ {esc(fn)}</div><div class="args">{esc(argstr)}</div>'
                + (f'<div class="lbl">result</div><pre class="out">{esc(trunc(res))}</pre>' if res else '')
            )
    cards.append(f'<div class="step"><div class="tstep">step {ts}</div>{"".join(blocks)}</div>')

ideal = esc(summary["ideal_answer"])
agent_ans = (summary.get("agent_answer") or "").strip() or "— hit the 12-step limit before submitting an answer —"

page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Trace {esc(summary['problem_id'])}</title>
<style>
 body{{font:14px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:920px;margin:32px auto;padding:0 20px;background:#fafafa;color:#1a1a1a}}
 h1{{font-size:20px;margin:0 0 6px}}
 .hd{{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:16px 18px;margin-bottom:8px}}
 .meta{{display:flex;gap:18px;flex-wrap:wrap;color:#555;font-size:13px;margin:6px 0}}
 .ans{{margin-top:4px}} code{{background:#f2f2f2;padding:2px 6px;border-radius:5px;font-family:ui-monospace,monospace}}
 .banner{{background:#fff7e6;border:1px solid #f0d9a0;border-radius:8px;padding:10px 14px;margin-bottom:20px;font-size:13px;color:#7a5c00}}
 .step{{background:#fff;border:1px solid #e3e3e3;border-left:4px solid #4a7fd0;border-radius:10px;padding:12px 16px;margin-bottom:14px}}
 .tstep{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#4a7fd0;font-weight:700;margin-bottom:8px}}
 .fn{{font-weight:700;color:#6a3fb5;font-family:ui-monospace,monospace;margin-top:6px}}
 .idx{{color:#999;font-weight:400}} .args{{color:#555;font-family:ui-monospace,monospace;font-size:12.5px}}
 .lbl{{font-size:10.5px;text-transform:uppercase;letter-spacing:.05em;color:#aaa;margin:8px 0 3px}}
 .reason{{white-space:pre-wrap;background:#fbf7ff;border:1px solid #e7dcf5;border-radius:6px;padding:9px 11px;color:#3a2a55;font-size:13px}}
 pre{{border-radius:6px;padding:10px;overflow-x:auto;white-space:pre-wrap;font-family:ui-monospace,monospace;font-size:12.5px;margin:0}}
 pre.code{{background:#f6f8fa;border:1px solid #e7ebef}}
 pre.out{{background:#f0f7f0;border:1px solid #dbe9db;color:#20402a}}
 .noout{{color:#bbb;font-size:12px;font-style:italic;margin-top:4px}}
 .invalid{{background:#fdeeee;border:1px solid #f2c9c9;border-radius:6px;padding:8px 10px;color:#a33;font-size:12.5px}}
</style></head><body>
<div class="hd">
  <h1>Agent trajectory — {esc(summary['problem_id'])}</h1>
  <div class="meta"><span><b>model</b> {esc(summary['model'])}</span><span><b>steps</b> {len(steps)}</span><span><b>code cells built</b> {summary['notebook_stats']['code_cells']}</span></div>
  <div class="ans"><b>Ideal answer:</b> <code>{ideal}</code></div>
  <div class="ans"><b>Agent answer:</b> <code>{esc(agent_ans)}</code></div>
</div>
<div class="banner">Note: this model returned <b>no natural-language reasoning</b> between actions — it went straight to tool calls — so there's no "thoughts" to show, just the code it wrote and each cell's output. The step-by-step notebook it built is what the agent "thought".</div>
{"".join(cards)}
</body></html>"""

out = "scratch_results/trajectory.html"
open(out, "w").write(page)
print("wrote", out)
