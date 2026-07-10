"""BixBench trace visualizer.

Turns a run directory into a browsable, self-contained HTML site that shows
*every step* an agent took: its private reasoning before each action, the tool
call (formatted by tool type), the tool's output, per-step tokens/cost/timing,
the resulting notebook cells with their outputs, and the graded verdict.

Input layout (a study_runs/<run> dir):
  <run>/grades.csv                      (optional; adds verdicts + ideal answers)
  <run>/sample*/<qid>.json              (trace: question, answers, notebook, meta)
  <run>/sample*/<qid>.opencode.log      (optional: raw step-by-step trajectory)

Usage:
  uv run python scratch_results/trace_viz.py <run_dir> [--out DIR] [--only qid,qid]
  # e.g.
  uv run python scratch_results/trace_viz.py study_runs/topology-grid/grid1-t0
  # then open study_runs/topology-grid/grid1-t0/viz/index.html

Produces <out>/index.html plus one <out>/<qid>.html per trace. Everything is
self-contained (inline CSS/JS), so the files open straight from disk.
"""
import argparse
import csv
import html
import json
import os
import sys
from pathlib import Path

csv.field_size_limit(10**7)


def esc(x):
    return html.escape(str(x))


def load_grades(run_dir):
    g = {}
    p = run_dir / "grades.csv"
    if not p.exists():
        return g
    for row in csv.DictReader(open(p)):
        g[row["qid"]] = row
    return g


def find_traces(run_dir):
    """Return {qid: {'json': path, 'log': path|None}} across all sample*/ dirs."""
    out = {}
    for sample_dir in sorted(run_dir.glob("sample*")):
        if not sample_dir.is_dir():
            continue
        for jf in sorted(sample_dir.glob("*.json")):
            qid = jf.stem
            log = sample_dir / f"{qid}.opencode.log"
            out[qid] = {"json": jf, "log": log if log.exists() else None}
    return out


def read_log(path):
    """Return ordered events. Non-JSON stage separators (===== replica 0 =====)
    become synthetic {'_stage': label} markers so multi-agent runs keep their
    per-role structure."""
    if not path or not path.exists():
        return []
    ev = []
    for line in open(path):
        line = line.rstrip("\n")
        s = line.strip()
        if not s:
            continue
        if s.startswith("=====") and s.endswith("====="):
            ev.append({"_stage": s.strip("= ").strip()})
            continue
        try:
            ev.append(json.loads(s))
        except json.JSONDecodeError:
            pass
    return ev


def reasoning_of(part):
    md = part.get("metadata", {}) or {}
    orr = md.get("openrouter", {}) or {}
    rds = orr.get("reasoning_details") or []
    texts = [r.get("text", "") for r in rds if r.get("type", "").startswith("reasoning")]
    return "\n".join(t for t in texts if t).strip()


# ---------- per-tool input formatting ----------
def fmt_tool_input(tool, inp):
    """Return (headline, body) — headline is a one-liner, body is a code block or ''."""
    inp = inp or {}
    if tool == "bash":
        return inp.get("description", ""), inp.get("command", "")
    if tool in ("write",):
        return inp.get("filePath", ""), inp.get("content", "")
    if tool == "edit":
        body = "".join([
            "--- old ---\n", inp.get("oldString", ""),
            "\n--- new ---\n", inp.get("newString", ""),
        ])
        return inp.get("filePath", ""), body
    if tool == "read":
        return inp.get("filePath", ""), ""
    if tool in ("glob", "grep"):
        return f"{inp.get('pattern','')}  ({inp.get('path','')})", ""
    if tool == "todowrite":
        todos = inp.get("todos", [])
        lines = [f"[{t.get('status','')[:4]:4}] {t.get('content','')}" for t in todos]
        return f"{len(todos)} todos", "\n".join(lines)
    # fallback
    return "", json.dumps(inp, indent=2)


TOOL_CLASS = {
    "bash": "t-bash", "write": "t-write", "edit": "t-edit", "read": "t-read",
    "glob": "t-search", "grep": "t-search", "todowrite": "t-todo",
}


def block(text, cls="out", limit=4000):
    """A code block; if long, wrap the overflow in a <details> 'show more'."""
    text = str(text or "")
    if not text:
        return ""
    if len(text) <= limit:
        return f'<pre class="{cls}">{esc(text)}</pre>'
    head, tail = text[:limit], text[limit:]
    return (
        f'<pre class="{cls}">{esc(head)}</pre>'
        f'<details class="more"><summary>show {len(tail):,} more chars</summary>'
        f'<pre class="{cls}">{esc(tail)}</pre></details>'
    )


# ---------- trajectory ----------
def build_steps(events):
    """Order events into renderable step entries."""
    if not events:
        return [], None
    t0 = min((e.get("timestamp", 0) for e in events if "timestamp" in e), default=0)
    entries = []
    final_text = None
    for e in events:
        if "_stage" in e:
            entries.append({"kind": "stage_banner", "label": e["_stage"]})
            continue
        p = e.get("part", {}) or {}
        pt = p.get("type")
        ts = e.get("timestamp", t0)
        rel = (ts - t0) / 1000.0
        if pt == "tool":
            state = p.get("state", {}) or {}
            headline, body = fmt_tool_input(p.get("tool"), state.get("input"))
            entries.append({
                "kind": "tool",
                "tool": p.get("tool"),
                "reasoning": reasoning_of(p),
                "headline": headline,
                "body": body,
                "output": state.get("output", ""),
                "status": state.get("status", ""),
                "rel": rel,
            })
        elif pt == "step-finish":
            tok = p.get("tokens", {}) or {}
            entries.append({
                "kind": "step",
                "cost": p.get("cost"),
                "in": tok.get("input"), "out": tok.get("output"),
                "reason_tok": tok.get("reasoning"),
                "cache": (tok.get("cache") or {}).get("read"),
                "rel": rel,
            })
        elif pt == "text":
            txt = (p.get("text") or "").strip()
            if txt:
                final_text = txt
                entries.append({"kind": "text", "text": txt, "rel": rel})
    return entries, final_text


def render_trajectory(entries):
    if not entries:
        return '<p class="empty">No trajectory log for this trace (only the notebook artifact was saved).</p>'
    out = ['<div class="timeline">']
    step_no = 0
    for en in entries:
        if en["kind"] == "stage_banner":
            step_no = 0
            out.append(f'<div class="stagebanner">▸ {esc(en["label"])}</div>')
        elif en["kind"] == "step":
            bits = []
            if en.get("out") is not None:
                bits.append(f'{en["out"]:,} out')
            if en.get("in") is not None:
                bits.append(f'{en["in"]:,} in')
            if en.get("reason_tok"):
                bits.append(f'{en["reason_tok"]:,} think')
            if en.get("cost") is not None:
                bits.append(f'${en["cost"]:.5f}')
            out.append(f'<div class="stepbar">step boundary · {" · ".join(bits)}</div>')
        elif en["kind"] == "text":
            out.append(
                '<div class="node final"><div class="nodehead">'
                '<span class="chip c-final">final message</span>'
                f'<span class="t">{en["rel"]:.1f}s</span></div>'
                f'{highlight_answer(en["text"])}</div>'
            )
        else:  # tool
            step_no += 1
            tclass = TOOL_CLASS.get(en["tool"], "t-other")
            reason_html = ""
            if en["reasoning"]:
                reason_html = (
                    '<details class="reasoning" open><summary>reasoning</summary>'
                    f'<div class="rtext">{esc(en["reasoning"])}</div></details>'
                )
            headline = f'<span class="headline">{esc(en["headline"])}</span>' if en["headline"] else ""
            body = block(en["body"], cls="in") if en["body"] else ""
            output = ""
            if en["output"]:
                output = (
                    '<details class="outwrap"><summary>output</summary>'
                    f'{block(en["output"], cls="out")}</details>'
                )
            out.append(
                f'<div class="node {tclass}">'
                '<div class="nodehead">'
                f'<span class="num">{step_no}</span>'
                f'<span class="chip {tclass}">{esc(en["tool"])}</span>'
                f'{headline}'
                f'<span class="t">{en["rel"]:.1f}s</span></div>'
                f'{reason_html}{body}{output}'
                '</div>'
            )
    out.append("</div>")
    return "".join(out)


def highlight_answer(text):
    """Escape text, then highlight <answer>...</answer> spans."""
    import re
    esc_t = esc(text)
    esc_t = re.sub(
        r"&lt;answer&gt;(.*?)&lt;/answer&gt;",
        r'<span class="ansmark">\1</span>',
        esc_t, flags=re.DOTALL,
    )
    return f'<div class="msg">{esc_t}</div>'


def render_stage_panel(meta):
    """Per-role stage breakdown + protocol flags for multi-agent topologies."""
    stages = meta.get("stages") or []
    topo = meta.get("topology", "")
    if not stages and (not topo or topo.startswith("T0")):
        return ""
    flags = []
    def flag(lbl, key, good_true=True):
        v = meta.get(key)
        if v is None:
            return
        on = bool(v)
        cls = "f-ok" if (on == good_true) else "f-warn"
        flags.append(f'<span class="flag {cls}">{lbl}: {v}</span>')
    for lbl, key in [("candidates", "n_candidates"), ("parallel_k", "parallel_k"),
                     ("relay_passes", "relay_passes"), ("llm_calls", "n_llm_calls")]:
        if meta.get(key) is not None:
            flags.append(f'<span class="flag">{lbl}: {meta.get(key)}</span>')
    flag("aggregated", "aggregated", good_true=True)
    flag("aggregator_fell_back", "aggregator_fell_back", good_true=False)
    flag("answer_recovered", "answer_recovered", good_true=False)

    rows = ""
    for i, s in enumerate(stages):
        def g(k):
            return s.get(k, "")
        rows += (
            f'<tr><td class="role">{esc(g("role"))}</td>'
            f'<td>{esc(g("llm_steps"))}</td><td>{esc(g("num_actions"))}</td>'
            f'<td>{("$%s"%g("cost_usd")) if g("cost_usd")!="" else ""}</td>'
            f'<td>{esc(g("output_tokens"))}</td>'
            f'<td>{esc(g("peak_rss_mb"))}</td>'
            f'<td>{"TIMEOUT" if str(g("timed_out"))=="True" else ""}</td></tr>'
        )
    tbl = (
        '<table class="stagetbl"><thead><tr><th>role</th><th>steps</th><th>actions</th>'
        '<th>cost</th><th>out tok</th><th>peak MB</th><th></th></tr></thead>'
        f'<tbody>{rows}</tbody></table>'
    ) if stages else ""
    return (
        '<div class="stagepanel"><div class="lbl">topology structure</div>'
        f'<div class="flags">{"".join(flags)}</div>{tbl}</div>'
    )


# ---------- notebook ----------
def render_notebook(nb):
    if not nb or not nb.get("cells"):
        return '<p class="empty">No unified notebook in this trace (multi-agent runs keep per-solver notebooks in their own workdirs; see the trajectory stages above for each solver\'s cells).</p>'
    out = ['<div class="nb">']
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"]) if isinstance(c.get("source"), list) else c.get("source", "")
        if c.get("cell_type") == "markdown":
            out.append(f'<div class="cell md">{esc(src)}</div>')
            continue
        out.append(f'<div class="cell code"><div class="cellhead">cell {i}</div>')
        out.append(block(src, cls="in"))
        for o in c.get("outputs", []):
            ot = o.get("output_type")
            if ot == "stream":
                out.append(block("".join(o.get("text", [])), cls="out"))
            elif ot == "error":
                tb = "\n".join(o.get("traceback", [])) or f'{o.get("ename")}: {o.get("evalue")}'
                out.append(block(tb, cls="err"))
            elif ot in ("execute_result", "display_data"):
                data = o.get("data", {})
                if "text/plain" in data:
                    out.append(block("".join(data["text/plain"]), cls="res"))
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


# ---------- page ----------
CSS = """
*{box-sizing:border-box}
body{margin:0;font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#1a1a1a;background:#f5f6f8}
a{color:#2563eb;text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1000px;margin:0 auto;padding:20px}
pre{margin:6px 0;padding:10px 12px;border-radius:6px;overflow-x:auto;font:12px/1.45 'SF Mono',Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-word}
pre.in{background:#1e2430;color:#d6deeb}
pre.out{background:#0f1720;color:#9fb3c8}
pre.res{background:#eef6ff;color:#0b3a66;border:1px solid #cfe3fb}
pre.err{background:#2a0e0e;color:#ffb4b4}
.hdr{background:#fff;border:1px solid #e3e6ea;border-radius:10px;padding:18px 20px;margin-bottom:16px}
.hdr h1{margin:0 0 4px;font-size:20px}
.crumb{font-size:12px;color:#666;margin-bottom:12px}
.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-weight:700;font-size:12px}
.b-ok{background:#dcfce7;color:#166534}.b-no{background:#fee2e2;color:#991b1b}.b-na{background:#e5e7eb;color:#374151}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
.stat{background:#f1f3f5;border-radius:6px;padding:5px 10px;font-size:12px}
.stat b{color:#111}
.ans{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:14px}
.ans .box{border:1px solid #e3e6ea;border-radius:8px;padding:10px 12px;background:#fafbfc}
.ans .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#888;margin-bottom:4px}
.ans .val{font-size:13px;white-space:pre-wrap;word-break:break-word}
.qbox{margin-top:12px}
.qbox summary{cursor:pointer;font-weight:600;color:#444}
.qbox pre{background:#fff;border:1px solid #e3e6ea;color:#333}
h2{font-size:15px;margin:22px 0 10px;padding-bottom:6px;border-bottom:2px solid #e3e6ea}
.toolbar{position:sticky;top:0;z-index:5;background:#f5f6f8;padding:8px 0;display:flex;gap:8px;flex-wrap:wrap}
.toolbar button{font:12px inherit;padding:5px 10px;border:1px solid #cbd2d9;background:#fff;border-radius:6px;cursor:pointer}
.toolbar button:hover{background:#eef1f4}
.timeline{position:relative}
.stepbar{font-size:11px;color:#8a94a0;margin:10px 0 6px;padding-left:6px;border-left:2px dashed #cbd2d9}
.node{background:#fff;border:1px solid #e3e6ea;border-left-width:4px;border-radius:8px;padding:12px 14px;margin:8px 0}
.node.t-bash{border-left-color:#f59e0b}
.node.t-write{border-left-color:#10b981}
.node.t-edit{border-left-color:#14b8a6}
.node.t-read{border-left-color:#6366f1}
.node.t-search{border-left-color:#8b5cf6}
.node.t-todo{border-left-color:#ec4899}
.node.t-other{border-left-color:#94a3b8}
.node.final{border-left-color:#2563eb;background:#f8fbff}
.nodehead{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.num{font-size:11px;color:#fff;background:#64748b;border-radius:5px;padding:1px 7px;font-weight:700}
.chip{font-size:11px;font-weight:700;padding:2px 8px;border-radius:5px;text-transform:uppercase;letter-spacing:.03em}
.chip.t-bash{background:#fef3c7;color:#92400e}
.chip.t-write{background:#d1fae5;color:#065f46}
.chip.t-edit{background:#ccfbf1;color:#115e59}
.chip.t-read{background:#e0e7ff;color:#3730a3}
.chip.t-search{background:#ede9fe;color:#5b21b6}
.chip.t-todo{background:#fce7f3;color:#9d174d}
.chip.t-other{background:#e2e8f0;color:#334155}
.chip.c-final{background:#dbeafe;color:#1e40af}
.headline{font:12px 'SF Mono',Menlo,monospace;color:#475569;word-break:break-all}
.t{margin-left:auto;font-size:11px;color:#94a3b8}
details.reasoning{margin:8px 0}
details.reasoning summary{cursor:pointer;font-size:11px;font-weight:700;color:#7c3aed;text-transform:uppercase;letter-spacing:.03em}
.rtext{background:#faf5ff;border:1px solid #ede9fe;border-radius:6px;padding:8px 10px;margin-top:6px;font-size:12.5px;color:#4c1d70;white-space:pre-wrap}
details.outwrap>summary,details.more>summary{cursor:pointer;font-size:11px;color:#64748b;margin-top:4px}
.msg{white-space:pre-wrap;word-break:break-word}
.ansmark{background:#fef08a;padding:1px 4px;border-radius:4px;font-weight:600}
.cell{margin:8px 0}
.cell.md{background:#fffbeb;border:1px solid #fde68a;border-radius:6px;padding:8px 12px;white-space:pre-wrap}
.cellhead{font-size:11px;color:#94a3b8;font-weight:700}
.empty{color:#94a3b8;font-style:italic}
.stagebanner{margin:16px 0 8px;padding:8px 14px;background:#1e293b;color:#fff;border-radius:8px;font-weight:700;font-size:13px;letter-spacing:.02em}
.stagepanel{margin-top:14px;border:1px solid #dbe4ee;background:#f8fbff;border-radius:8px;padding:12px}
.stagepanel .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.04em;color:#64748b;margin-bottom:8px}
.flags{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px}
.flag{font-size:11px;padding:3px 9px;border-radius:999px;background:#e2e8f0;color:#334155;font-weight:600}
.flag.f-ok{background:#dcfce7;color:#166534}
.flag.f-warn{background:#fee2e2;color:#991b1b}
.stagetbl{font-size:12px}
.stagetbl th{position:static}
.stagetbl td.role{font-weight:700;color:#1e293b}
/* index */
table{width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid #eef0f2;font-size:13px;vertical-align:top}
th{background:#f1f3f5;font-size:11px;text-transform:uppercase;letter-spacing:.03em;color:#666;cursor:pointer;position:sticky;top:0}
tr:hover td{background:#f8fafc}
td.mono{font:12px 'SF Mono',Menlo,monospace;word-break:break-word;max-width:320px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.dot.ok{background:#22c55e}.dot.no{background:#ef4444}.dot.na{background:#cbd5e1}
.filterbar{margin:12px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.filterbar input{padding:6px 10px;border:1px solid #cbd2d9;border-radius:6px;font:13px inherit;flex:1;min-width:180px}
.summ{color:#555;font-size:13px;margin:4px 0 12px}
"""

TOGGLE_JS = """
function toggleAll(sel,open){document.querySelectorAll(sel).forEach(d=>d.open=open)}
document.getElementById('exp')?.addEventListener('click',()=>toggleAll('details',true));
document.getElementById('col')?.addEventListener('click',()=>toggleAll('details',false));
document.getElementById('tr')?.addEventListener('click',e=>{
  const on=e.target.dataset.on!=='1';e.target.dataset.on=on?'1':'0';
  e.target.textContent=(on?'hide':'show')+' reasoning';
  toggleAll('details.reasoning',on);
});
"""


def render_trace_page(qid, tr, grade, rel_index="index.html"):
    meta = tr.get("metadata", {}) or {}
    verdict = None
    if grade:
        verdict = grade.get("correct")
    if verdict == "True":
        badge = '<span class="badge b-ok">CORRECT</span>'
    elif verdict == "False":
        badge = '<span class="badge b-no">INCORRECT</span>'
    else:
        badge = '<span class="badge b-na">ungraded</span>'

    stats = []
    def stat(lbl, val):
        if val is not None and val != "":
            stats.append(f'<span class="stat">{lbl} <b>{val}</b></span>')
    stat("steps", meta.get("llm_steps"))
    stat("actions", meta.get("num_actions") or tr.get("num_actions"))
    stat("cost", f'${meta.get("cost_usd"):.4f}' if meta.get("cost_usd") is not None else None)
    stat("in tok", f'{meta.get("input_tokens"):,}' if meta.get("input_tokens") else None)
    stat("out tok", f'{meta.get("output_tokens"):,}' if meta.get("output_tokens") else None)
    stat("think tok", f'{meta.get("reasoning_tokens"):,}' if meta.get("reasoning_tokens") else None)
    stat("peak RAM", f'{meta.get("peak_rss_mb"):.0f} MB' if meta.get("peak_rss_mb") else None)
    if meta.get("timed_out"):
        stat("TIMED OUT", meta.get("timeout_reason") or "yes")
    stat("verifier", grade.get("eval_mode") if grade else None)

    ideal = grade.get("ideal_answer") if grade else tr.get("ideal_answer", "")
    agent = tr.get("agent_answer", "")

    events = read_log(tr["_logpath"]) if tr.get("_logpath") else []
    entries, _ = build_steps(events)

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{esc(qid)} · trace</title><style>{CSS}</style></head><body><div class="wrap">
<div class="crumb"><a href="{rel_index}">&larr; all traces</a></div>
<div class="hdr">
  <h1>{esc(qid)} {badge}</h1>
  <div style="color:#666;font-size:12px">{esc(tr.get('model',''))} · {esc(tr.get('run_name',''))}</div>
  <details class="qbox"><summary>question</summary><pre>{esc(tr.get('problem',''))}</pre></details>
  <div class="ans">
    <div class="box"><div class="lbl">ideal answer</div><div class="val">{esc(ideal)}</div></div>
    <div class="box"><div class="lbl">agent answer</div><div class="val">{esc(agent)}</div></div>
  </div>
  <div class="stats">{''.join(stats)}</div>
  {render_stage_panel(meta)}
</div>
<h2>Trajectory — every step</h2>
<div class="toolbar">
  <button id="tr" data-on="1">hide reasoning</button>
  <button id="exp">expand all</button>
  <button id="col">collapse all</button>
</div>
{render_trajectory(entries)}
<h2>Notebook artifact</h2>
{render_notebook(tr.get('nb'))}
</div><script>{TOGGLE_JS}</script></body></html>"""


def render_index(run_dir, rows):
    n = len(rows)
    n_ok = sum(1 for r in rows if r["verdict"] == "True")
    n_graded = sum(1 for r in rows if r["verdict"] in ("True", "False"))
    acc = f"{n_ok}/{n_graded} = {n_ok/n_graded*100:.1f}%" if n_graded else "n/a"
    trs = []
    for r in rows:
        v = r["verdict"]
        dot = "ok" if v == "True" else ("no" if v == "False" else "na")
        vtxt = {"True": "correct", "False": "incorrect"}.get(v, "—")
        trs.append(
            f'<tr data-v="{dot}" data-q="{esc(r["qid"]).lower()}">'
            f'<td><span class="dot {dot}"></span><a href="{esc(r["qid"])}.html">{esc(r["qid"])}</a></td>'
            f'<td>{vtxt}</td>'
            f'<td>{esc(r["verifier"])}</td>'
            f'<td class="mono">{esc(r["ideal"])[:80]}</td>'
            f'<td class="mono">{esc(r["agent"])[:100]}</td>'
            f'<td>{r["steps"] or ""}</td>'
            f'<td>{("$%.4f"%r["cost"]) if r["cost"] is not None else ""}</td>'
            f'</tr>'
        )
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{esc(run_dir.name)} · traces</title><style>{CSS}</style></head><body><div class="wrap">
<div class="hdr">
  <h1>{esc(run_dir.name)}</h1>
  <div class="summ">{n} traces · accuracy {acc}</div>
  <div class="filterbar">
    <input id="q" placeholder="filter by qid…">
    <button onclick="setf('all')">all</button>
    <button onclick="setf('ok')">correct</button>
    <button onclick="setf('no')">incorrect</button>
  </div>
</div>
<table><thead><tr>
<th>qid</th><th>verdict</th><th>verifier</th><th>ideal</th><th>agent answer</th><th>steps</th><th>cost</th>
</tr></thead><tbody id="tb">{''.join(trs)}</tbody></table>
</div><script>
let vf='all';
function apply(){{const q=document.getElementById('q').value.toLowerCase();
document.querySelectorAll('#tb tr').forEach(tr=>{{
const okv=vf==='all'||tr.dataset.v===vf;const okq=tr.dataset.q.includes(q);
tr.style.display=(okv&&okq)?'':'none';}});}}
function setf(v){{vf=v;apply();}}
document.getElementById('q').addEventListener('input',apply);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="output dir (default <run_dir>/viz)")
    ap.add_argument("--only", default=None, help="comma-separated qids to render")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    out = Path(args.out).resolve() if args.out else run_dir / "viz"
    out.mkdir(parents=True, exist_ok=True)

    grades = load_grades(run_dir)
    traces = find_traces(run_dir)
    only = set(args.only.split(",")) if args.only else None

    rows = []
    rendered = 0
    for qid in sorted(traces, key=lambda q: [int(p) if p.isdigit() else p for p in q.replace("-", " ").split()]):
        if only and qid not in only:
            continue
        try:
            tr = json.load(open(traces[qid]["json"]))
        except Exception as e:
            print(f"  skip {qid}: {e}", file=sys.stderr)
            continue
        tr["_logpath"] = traces[qid]["log"]
        grade = grades.get(qid)
        (out / f"{qid}.html").write_text(render_trace_page(qid, tr, grade))
        rendered += 1
        meta = tr.get("metadata", {}) or {}
        rows.append({
            "qid": qid,
            "verdict": grade.get("correct") if grade else None,
            "verifier": grade.get("eval_mode") if grade else "",
            "ideal": (grade.get("ideal_answer") if grade else tr.get("ideal_answer", "")) or "",
            "agent": tr.get("agent_answer", "") or "",
            "steps": meta.get("llm_steps"),
            "cost": meta.get("cost_usd"),
        })

    (out / "index.html").write_text(render_index(run_dir, rows))
    print(f"Rendered {rendered} traces -> {out}/index.html")


if __name__ == "__main__":
    main()
