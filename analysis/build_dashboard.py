#!/usr/bin/env python3
"""Rebuild analysis/topology_failure_dashboard.html from analysis/master.json,
applying the auditable ground-truth corrections in scratch_results/gt_corrections.json.
Run from anywhere: `python analysis/build_dashboard.py`."""
import json, html, os
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.dirname(HERE)
SP=HERE
M=json.load(open(os.path.join(HERE,"master.json")))

# ---- apply auditable ground-truth corrections (overlay; raw grades.csv untouched) ----
import re as _re, collections as _c
CORR=json.load(open(os.path.join(ROOT,"scratch_results","gt_corrections.json")))["corrections"]
_NUM=_re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
def _sig3(x):
    if x==0: return 0.0
    from math import log10,floor
    return round(x,3-int(floor(log10(abs(x))))-1)
def _key(a,em):
    a=(a or "").strip(); low=a.lower()
    if not a or low.startswith(("na","n/a","not ","none","unknown","refus")): return "<none>"
    m=_NUM.search(a)
    if m and (em!="llm_verifier" or a[:1].isdigit() or a[:1] in "+-."):
        try: return "num:%s"%_sig3(float(m.group()))
        except: pass
    words=_re.findall(r"[a-z0-9]+",low); return "txt:"+(words[0] if words else "<e>")
def _recat(rec):
    runs=rec["runs"]; cs=[v["c"] for v in runs.values()]
    if not(any(cs) and not all(cs)): rec["cat"]=None; return
    byans=_c.defaultdict(set)
    for v in runs.values():
        if v["a"]: byans[v["a"].lower()].add(v["c"])
    conflict=any(len(s)>1 for s in byans.values())
    wrong=[v for v in runs.values() if not v["c"]]
    noans=sum(1 for v in wrong if not v["a"] or _key(v["a"],rec["em"])=="<none>" or "apierror" in (v.get("note") or "").lower() or (v.get("note") or "").lower() in ("no_answer","no answer"))
    wk=_c.Counter(_key(v["a"],rec["em"]) for v in wrong if _key(v["a"],rec["em"])!="<none>")
    topn=wk.most_common(1)[0][1] if wk else 0
    idn=None
    mm=_NUM.findall(rec["ideal"] or "");
    if mm: idn=float(mm[0])
    prec=False
    if idn not in (None,) and idn!=0:
        for v in wrong:
            m=_NUM.search(v["a"] or "")
            if m:
                try:
                    if abs(float(m.group())-idn)/abs(idn)<0.05: prec=True
                except: pass
    nright=sum(cs)
    if conflict: rec["cat"]="grader_conflict"
    elif noans>=max(1,0.5*len(wrong)): rec["cat"]="no_answer"
    elif prec: rec["cat"]="precision"
    elif topn>=2 and topn>=0.6*sum(wk.values()): rec["cat"]="correlated_wrong"
    elif nright>=2 and topn>=2: rec["cat"]="contested"
    else: rec["cat"]="scattered"
M.setdefault("notes",{}); M["corr"]={}
for rec in M["questions"]:
    q=rec["qid"]
    if q not in CORR: continue
    c=CORR[q]; rg=c["regrade"]; tgt=rg["target"]; tol=rg["rel_tol"]
    rec["orig_ideal"]=c["original_ideal"]; rec["ideal"]=c["corrected_ideal"]; rec["corrected"]=True
    for v in rec["runs"].values():
        m=_NUM.search(v["a"] or "")
        ok=False
        if m:
            try: ok=abs(float(m.group())-tgt)/abs(tgt)<=tol
            except: ok=False
        v["c"]=ok
    _recat(rec)
    M["corr"][q]={"orig":c["original_ideal"],"new":c["corrected_ideal"],"reason":c["reason"]}
# recompute per-run accuracy after corrections
for L in M["labels"]:
    l=L["label"]; cc=nn=0
    for rec in M["questions"]:
        if l in rec["runs"]:
            nn+=1; cc+=1 if rec["runs"][l]["c"] else 0
    M["acc"][l]={"c":cc,"n":nn}

# short codes for each run label
SHORT={
 'T0 single':'T0','T1 chain':'T1','T1c loop':'T1c','T2 parallel':'T2','T3 star':'T3','T5 MoA':'T5','T6 debate':'T6',
 'single r-b':'r·b','single r-c':'r·c','single r-d':'r·d',
 'subagent r2':'sa2','subagent r3':'sa3','subagent v2':'saV','stock default':'stk',
 'MiniMax M3':'MM','GLM 5.2':'GLM','DeepSeek Pro':'DSP',
}
GROUP_LABEL={'topo':'Topology grid (DeepSeek, k=1)','single':'Single-agent replicates (DeepSeek)',
 'subon':'Subagents-on (DeepSeek)','model':'Other solver models'}
for L in M['labels']:
    L['short']=SHORT[L['label']]

DATA=json.dumps(M,separators=(',',':'))

HTML=r"""<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BixBench — Topology Grid & Failure Analysis</title>
<style>
:root{
  --paper:#eef1f2; --panel:#ffffff; --ink:#14181b; --muted:#5c666c; --faint:#8b959b;
  --line:#dde3e5; --line2:#eceff0;
  --accent:#0f6e66; --accent-soft:#e3efed;
  --ok:#2f8f5b; --ok-bg:#e5f2ea; --bad:#c8492f; --bad-bg:#f8e6e1; --none-bg:#eceef0; --none-fg:#9aa3a8;
  --amber:#b5751a; --violet:#6a4bb0; --blue:#2f5fa8; --slate:#516170;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--sans);
  font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
.wrap{max-width:1240px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:26px;letter-spacing:-.02em;margin:0 0 4px;font-weight:650}
h1 .k{color:var(--accent)}
.sub{color:var(--muted);font-size:14.5px;max-width:70ch;margin:0 0 4px}
.meta{color:var(--faint);font-size:12.5px;font-family:var(--mono);margin-top:8px}
.meta b{color:var(--muted);font-weight:600}
a{color:var(--accent)}
/* tabs */
.tabs{display:flex;gap:4px;margin:24px 0 18px;border-bottom:1px solid var(--line)}
.tab{appearance:none;background:none;border:0;font:inherit;cursor:pointer;padding:10px 16px;
  color:var(--muted);font-weight:600;border-bottom:2px solid transparent;margin-bottom:-1px}
.tab[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent)}
.tab:focus-visible{outline:2px solid var(--accent);outline-offset:2px;border-radius:4px}
.panel{display:none}
.panel.active{display:block}
/* controls */
.controls{display:flex;flex-wrap:wrap;gap:16px 24px;align-items:flex-end;
  background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.cgroup{display:flex;flex-direction:column;gap:6px}
.cgroup .lab{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--faint);font-weight:700}
.toggles{display:flex;gap:6px;flex-wrap:wrap}
.chip{appearance:none;font:inherit;cursor:pointer;border:1px solid var(--line);background:var(--panel);
  color:var(--muted);border-radius:999px;padding:5px 12px;font-size:12.5px;font-weight:600;display:inline-flex;gap:6px;align-items:center}
.chip[aria-pressed="true"]{background:var(--accent-soft);border-color:var(--accent);color:var(--accent)}
.chip .dot{width:8px;height:8px;border-radius:50%;background:currentColor;opacity:.9}
.chip:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
select{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--ink)}
/* accuracy strip */
.accstrip{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:14px}
.acc{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-width:76px}
.acc .n{font-family:var(--mono);font-size:11px;color:var(--faint)}
.acc .pct{font-family:var(--mono);font-weight:650;font-size:16px}
.acc .bar{height:4px;border-radius:2px;background:var(--line2);margin-top:5px;overflow:hidden}
.acc .bar i{display:block;height:100%;background:var(--accent)}
/* matrix */
.matwrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel)}
table.mat{border-collapse:collapse;font-family:var(--mono);font-size:12px;width:100%}
table.mat th,table.mat td{border-bottom:1px solid var(--line2);text-align:center;white-space:nowrap}
table.mat thead th{position:sticky;top:0;background:var(--panel);z-index:3;padding:8px 6px;
  font-size:11px;color:var(--muted);font-weight:700;border-bottom:1px solid var(--line)}
table.mat thead th.grp{background:var(--accent-soft);color:var(--accent);font-size:10px;letter-spacing:.04em;text-transform:uppercase}
.qcol{position:sticky;left:0;background:var(--panel);z-index:2;text-align:left !important;
  padding:6px 10px;min-width:150px;border-right:1px solid var(--line)}
thead .qcol{z-index:4}
.qid{font-weight:650;color:var(--ink)}
.em{font-size:9.5px;color:var(--faint);text-transform:uppercase;letter-spacing:.03em}
tr.row{cursor:pointer}
tr.row:hover td{background:#f6f9f9}
tr.row:hover .qcol{background:#eef6f5}
.cell{width:30px;height:26px;padding:0}
.cell .m{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;
  border-radius:5px;font-size:11px;font-weight:700}
.m.ok{background:var(--ok-bg);color:var(--ok)}
.m.bad{background:var(--bad-bg);color:var(--bad)}
.m.na{background:var(--none-bg);color:var(--none-fg)}
.m.empty{color:var(--line)}
.catcell{font-size:10px;font-weight:700;padding:0 8px;text-align:left !important}
.rc{font-family:var(--mono);color:var(--muted)}
/* category colors */
.k-scattered{color:var(--slate)} .k-correlated_wrong{color:var(--amber)}
.k-grader_conflict{color:var(--violet)} .k-precision{color:var(--blue)}
.k-contested{color:var(--accent)} .k-no_answer{color:var(--bad)}
.badge{display:inline-block;font-size:10.5px;font-weight:700;padding:2px 8px;border-radius:999px;
  text-transform:uppercase;letter-spacing:.03em;border:1px solid currentColor}
.badge.b-scattered{color:var(--slate)} .badge.b-correlated_wrong{color:var(--amber)}
.badge.b-grader_conflict{color:var(--violet)} .badge.b-precision{color:var(--blue)}
.badge.b-contested{color:var(--accent)} .badge.b-no_answer{color:var(--bad)}
/* drawer */
.drawer{position:fixed;top:0;right:0;height:100%;width:min(520px,92vw);background:var(--panel);
  box-shadow:-8px 0 40px rgba(0,0,0,.16);transform:translateX(100%);transition:transform .22s ease;
  z-index:50;overflow-y:auto;padding:22px 24px;border-left:1px solid var(--line)}
.drawer.open{transform:none}
.drawer h3{margin:0 0 2px;font-size:18px}
.drawer .close{position:absolute;top:14px;right:16px;font-size:22px;background:none;border:0;cursor:pointer;color:var(--muted)}
.qtext{color:var(--muted);font-size:13.5px;margin:8px 0 14px;padding-bottom:14px;border-bottom:1px solid var(--line)}
.idl{font-family:var(--mono);font-size:12.5px}
.idl b{color:var(--accent)}
.anslist{display:flex;flex-direction:column;gap:3px;margin-top:12px}
.ansrow{display:grid;grid-template-columns:64px 22px 1fr;gap:8px;align-items:start;padding:5px 6px;border-radius:6px}
.ansrow:hover{background:var(--line2)}
.ansrow .rl{font-family:var(--mono);font-size:11px;color:var(--muted);font-weight:600}
.ansrow .rv{font-family:var(--mono);font-size:11.5px;word-break:break-word;white-space:pre-wrap}
.ansrow.w .rv{color:var(--bad)} .ansrow.c .rv{color:var(--ink)}
.mk{font-weight:800;font-family:var(--mono)} .mk.ok{color:var(--ok)} .mk.bad{color:var(--bad)}
/* why view */
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-bottom:22px}
.lc{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;border-top:3px solid}
.lc h4{margin:0 0 2px;font-size:13.5px;display:flex;justify-content:space-between;align-items:baseline}
.lc h4 .ct{font-family:var(--mono);font-size:12px;color:var(--faint);font-weight:600}
.lc p{margin:6px 0 0;font-size:12.5px;color:var(--muted);line-height:1.45}
.lc.l-scattered{border-color:var(--slate)} .lc.l-correlated_wrong{border-color:var(--amber)}
.lc.l-grader_conflict{border-color:var(--violet)} .lc.l-precision{border-color:var(--blue)}
.lc.l-contested{border-color:var(--accent)} .lc.l-no_answer{border-color:var(--bad)}
.filterbar{display:flex;flex-wrap:wrap;gap:7px;margin-bottom:16px;align-items:center}
.qcard{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin-bottom:12px}
.qcard .top{display:flex;justify-content:space-between;gap:12px;align-items:baseline;flex-wrap:wrap}
.qcard .qh{font-weight:650;font-family:var(--mono);font-size:13.5px}
.qcard .qq{color:var(--muted);font-size:13px;margin:6px 0 10px}
.qcard .id{font-family:var(--mono);font-size:12px;color:var(--muted);margin-bottom:8px}
.qcard .id b{color:var(--accent)}
.note{background:var(--accent-soft);border-radius:8px;padding:10px 12px;font-size:12.5px;color:#12433e;margin:10px 0}
.note .vh{font-weight:700;text-transform:uppercase;letter-spacing:.04em;font-size:10px;color:var(--accent);display:block;margin-bottom:3px}
.note.corr{background:#fdf3e3;color:#5c4212}
.note.corr .vh{color:var(--amber)}
.note.corr .swap{font-family:var(--mono);font-weight:700}
.note.corr .swap del{color:var(--bad);text-decoration:line-through}
.note.corr .swap ins{color:var(--ok);text-decoration:none}
.corrtag{font-family:var(--sans);font-size:9.5px;font-weight:800;color:var(--amber);
  border:1px solid var(--amber);border-radius:4px;padding:0 4px;margin-left:5px;text-transform:uppercase;letter-spacing:.03em}
.ansgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:5px;margin-top:8px}
.ag{display:grid;grid-template-columns:20px 58px 1fr;gap:6px;align-items:start;font-family:var(--mono);
  font-size:11px;padding:4px 6px;border-radius:5px;background:var(--paper)}
.ag.w{background:#fbeee9} .ag.c{background:#e9f4ee}
.ag .rl{color:var(--muted);font-weight:600}
.ag .rv{word-break:break-word}
.ag.w .rv{color:var(--bad)}
.empty-note{color:var(--faint);font-size:13px;padding:20px;text-align:center}
.foot{color:var(--faint);font-size:12px;margin-top:26px;line-height:1.6;border-top:1px solid var(--line);padding-top:14px}
@media (prefers-reduced-motion:reduce){.drawer{transition:none}}
</style>

<div class="wrap">
  <h1><span class="k">BixBench</span> — topology grid & failure analysis</h1>
  <p class="sub">Per-question results across every run we have: the 7-cell topology grid, its single-agent
  replicates, the subagents-on variants, and three other solver models. Then, for every question that
  <em>some</em> runs got right and <em>some</em> got wrong, why it went wrong.</p>
  <p class="meta"><b>205</b> questions &nbsp;·&nbsp; <b>17</b> runs &nbsp;·&nbsp; solver <b>DeepSeek V4 Flash</b> (except MiniMax / GLM / DeepSeek-Pro cells) &nbsp;·&nbsp; judge <b>GLM 5.2</b> throughout &nbsp;·&nbsp; k=1 per cell</p>
  <p class="meta" style="color:var(--amber)">✎ <b>1 ground-truth correction applied</b> (bix-4-q2: ideal 0.57→0.54, mean mislabeled as median). Raw grades.csv untouched; overlay documented in scratch_results/gt_corrections.json.</p>

  <div class="tabs" role="tablist">
    <button class="tab" role="tab" aria-selected="true" id="tab-grid" onclick="showTab('grid')">Topology grid</button>
    <button class="tab" role="tab" aria-selected="false" id="tab-why" onclick="showTab('why')">Why it goes wrong</button>
  </div>

  <!-- GRID -->
  <section class="panel active" id="panel-grid">
    <div class="controls">
      <div class="cgroup">
        <span class="lab">Column groups</span>
        <div class="toggles" id="grpToggles"></div>
      </div>
      <div class="cgroup">
        <span class="lab">Rows</span>
        <select id="rowFilter" onchange="renderGrid()">
          <option value="all">All 205 questions</option>
          <option value="split">Split only (some right, some wrong)</option>
          <option value="allwrong">Nobody got it (all wrong)</option>
          <option value="allright">Everybody got it (all right)</option>
        </select>
      </div>
      <div class="cgroup">
        <span class="lab">Sort</span>
        <select id="sortBy" onchange="renderGrid()">
          <option value="qid">Question id</option>
          <option value="ncorrect">Fewest correct first</option>
          <option value="ncorrectd">Most correct first</option>
          <option value="cat">Failure category</option>
        </select>
      </div>
    </div>
    <div class="accstrip" id="accStrip"></div>
    <div class="matwrap"><table class="mat" id="mat"></table></div>
    <p class="foot" id="gridfoot"></p>
  </section>

  <!-- WHY -->
  <section class="panel" id="panel-why">
    <p class="sub" style="margin-bottom:16px">Of 205 questions, <b id="nsplit"></b> are <em>split</em> — at least one
    run right, at least one wrong. Each is bucketed by <em>how</em> the wrong runs failed, read off the spread of
    answers against the ideal. Buckets are distribution-derived; spotlighted cases are trajectory-verified.</p>
    <div class="legend" id="legend"></div>
    <div class="filterbar" id="whyFilter"></div>
    <div id="whyList"></div>
  </section>
</div>

<div class="drawer" id="drawer">
  <button class="close" onclick="closeDrawer()" aria-label="Close">×</button>
  <div id="drawerBody"></div>
</div>

<script>
const M=__DATA__;
const LABELS=M.labels, ACC=M.acc, NOTES=M.notes||{}, CORR=M.corr||{};
function corrNote(qid){const c=CORR[qid];if(!c)return '';
  return `<div class="note corr"><span class="vh">Ground-truth corrected</span>
    <span class="swap">ideal <del>${esc(c.orig)}</del> → <ins>${esc(c.new)}</ins></span> — ${esc(c.reason)}</div>`}
const GROUPS=[['topo','Topology'],['single','Single reps'],['subon','Subagents-on'],['model','Other models']];
const GROUP_ON={topo:true,single:false,subon:false,model:false};
const CATMETA={
  correlated_wrong:['Correlated wrong','Multiple runs independently land on the SAME wrong value — usually a shared misreading of a term-of-art or an off-by-one everyone makes. The danger case: looks like consensus, is actually manufactured agreement.'],
  scattered:['Scattered','Wrong runs disagree with each other too — no common wrong answer. Signals a genuinely hard or under-specified question where each rollout goes its own way.'],
  grader_conflict:['Grader conflict','The identical answer string is graded correct in one run and wrong in another. The model didn’t differ — the GLM judge did. Pipeline noise, not a capability gap.'],
  precision:['Precision / boundary','A wrong run’s number sits within 5% of the ideal — right ballpark, but truncated or just outside the accepted range. A formatting/rounding loss, not a reasoning loss.'],
  contested:['Contested','A substantial right cluster and a substantial wrong cluster coexist — the question admits two defensible computations and runs split between them.'],
  no_answer:['No answer','Half or more of the wrong runs produced nothing — an empty tag, a refusal, or an APIError/crash mid-run. Failure of execution, not of reasoning.'],
};
const CATORDER=['correlated_wrong','scattered','grader_conflict','precision','contested','no_answer'];

function esc(s){return (s||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]))}
function nCorrect(q,labels){let c=0,n=0;labels.forEach(l=>{if(q.runs[l]){n++;if(q.runs[l].c)c++}});return[c,n]}
function isSplit(q,labels){let c=0,w=0;labels.forEach(l=>{if(q.runs[l]){q.runs[l].c?c++:w++}});return c>0&&w>0}
function activeLabels(){return LABELS.filter(L=>GROUP_ON[L.group]).map(L=>L.label)}

/* ---------- tabs ---------- */
function showTab(t){
  document.getElementById('panel-grid').classList.toggle('active',t==='grid');
  document.getElementById('panel-why').classList.toggle('active',t==='why');
  document.getElementById('tab-grid').setAttribute('aria-selected',t==='grid');
  document.getElementById('tab-why').setAttribute('aria-selected',t==='why');
}

/* ---------- group toggles ---------- */
function buildToggles(){
  const box=document.getElementById('grpToggles');
  box.innerHTML=GROUPS.map(([g,lab])=>
    `<button class="chip" aria-pressed="${GROUP_ON[g]}" onclick="toggleGroup('${g}',this)">
       <span class="dot"></span>${lab}</button>`).join('');
}
function toggleGroup(g,btn){
  if(g==='topo'){return} // keep topology always on
  GROUP_ON[g]=!GROUP_ON[g]; btn.setAttribute('aria-pressed',GROUP_ON[g]);
  renderGrid();
}

/* ---------- accuracy strip ---------- */
function renderAcc(){
  const labels=activeLabels();
  document.getElementById('accStrip').innerHTML=labels.map(l=>{
    const a=ACC[l],p=a.c/a.n;
    return `<div class="acc"><div class="n">${esc(shortOf(l))}</div>
      <div class="pct">${(p*100).toFixed(0)}%</div>
      <div class="bar"><i style="width:${(p*100).toFixed(0)}%"></i></div>
      <div class="n">${a.c}/${a.n}</div></div>`}).join('');
}
function shortOf(l){const o=LABELS.find(x=>x.label===l);return o?o.short:l}

/* ---------- matrix ---------- */
function renderGrid(){
  renderAcc();
  const labels=activeLabels();
  const rf=document.getElementById('rowFilter').value;
  const sb=document.getElementById('sortBy').value;
  let qs=M.questions.filter(q=>{
    if(rf==='all')return true;
    const sp=isSplit(q,labels);
    const [c,n]=nCorrect(q,labels);
    if(rf==='split')return sp;
    if(rf==='allwrong')return c===0&&n>0;
    if(rf==='allright')return c===n&&n>0;
    return true;
  });
  const catRank=c=>{const i=CATORDER.indexOf(c);return i<0?99:i};
  qs=qs.slice().sort((a,b)=>{
    if(sb==='qid')return qnum(a.qid)-qnum(b.qid);
    if(sb==='cat'){return catRank(a.cat)-catRank(b.cat)|| qnum(a.qid)-qnum(b.qid)}
    const ca=nCorrect(a,labels)[0], cb=nCorrect(b,labels)[0];
    return sb==='ncorrect'?(ca-cb||qnum(a.qid)-qnum(b.qid)):(cb-ca||qnum(a.qid)-qnum(b.qid));
  });
  // header: group row + label row
  let grpRow='<tr><th class="qcol"></th>';
  GROUPS.forEach(([g,lab])=>{if(!GROUP_ON[g])return;const n=LABELS.filter(L=>L.group===g).length;
    grpRow+=`<th class="grp" colspan="${n}">${lab}</th>`});
  grpRow+='<th></th></tr>';
  let hRow='<tr><th class="qcol">question</th>';
  labels.forEach(l=>hRow+=`<th title="${esc(l)}">${esc(shortOf(l))}</th>`);
  hRow+='<th title="failure bucket">why</th></tr>';
  let body='';
  qs.forEach(q=>{
    body+=`<tr class="row" onclick="openDrawer('${q.qid}')"><td class="qcol"><span class="qid">${esc(q.qid)}</span> <span class="em">${esc(q.em.replace('_verifier',''))}</span>${q.corrected?'<span class="corrtag">GT✎</span>':''}</td>`;
    labels.forEach(l=>{
      const r=q.runs[l];
      if(!r){body+='<td class="cell"><span class="m empty">·</span></td>';return}
      const cls=r.c?'ok':(!r.a||/apierror|no_answer|no answer/i.test(r.note)?'na':'bad');
      const g=r.c?'✓':(cls==='na'?'–':'✗');
      body+=`<td class="cell"><span class="m ${cls}" title="${esc((r.a||'(no answer)').slice(0,90))}">${g}</span></td>`;
    });
    const cat=q.cat?`<span class="k-${q.cat}">${CATMETA[q.cat]?CATMETA[q.cat][0]:q.cat}</span>`:'<span class="rc">—</span>';
    body+=`<td class="catcell">${cat}</td></tr>`;
  });
  document.getElementById('mat').innerHTML='<thead>'+grpRow+hRow+'</thead><tbody>'+body+'</tbody>';
  document.getElementById('gridfoot').textContent=
    `${qs.length} questions shown · ✓ correct · ✗ wrong · – no answer/crash · · not run in this cell. Click any row for every answer.`;
}
function qnum(qid){const m=qid.match(/bix-(\d+)-q(\d+)/);return m?(+m[1])*100+(+m[2]):0}

/* ---------- drawer ---------- */
function openDrawer(qid){
  const q=M.questions.find(x=>x.qid===qid);
  const rows=LABELS.filter(L=>q.runs[L.label]).map(L=>{
    const r=q.runs[L.label];
    const cls=r.c?'c':'w';const mk=r.c?'<span class="mk ok">✓</span>':'<span class="mk bad">✗</span>';
    return `<div class="ansrow ${cls}"><span class="rl">${esc(L.short)}</span>${mk}
      <span class="rv">${esc(r.a||'(no answer)')}</span></div>`}).join('');
  const note=NOTES[qid]?`<div class="note"><span class="vh">Trajectory-verified</span>${esc(NOTES[qid])}</div>`:'';
  const catb=q.cat?`<span class="badge b-${q.cat}">${CATMETA[q.cat]?CATMETA[q.cat][0]:q.cat}</span>`:'';
  const ctag=q.corrected?'<span class="corrtag">GT corrected</span>':'';
  document.getElementById('drawerBody').innerHTML=
    `<h3>${esc(qid)} ${catb}${ctag}</h3>
     <div class="idl"><span class="em">${esc(q.em)}</span></div>
     <p class="qtext">${esc(q.text||'(question text unavailable)')}</p>
     <div class="idl">Ideal answer: <b>${esc(q.ideal)}</b></div>
     ${corrNote(qid)}${note}
     <div class="anslist">${rows}</div>`;
  document.getElementById('drawer').classList.add('open');
}
function closeDrawer(){document.getElementById('drawer').classList.remove('open')}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrawer()});

/* ---------- why view ---------- */
let WHYCAT='all';
function splitQs(){const labs=LABELS.map(L=>L.label);return M.questions.filter(q=>isSplit(q,labs)&&q.cat)}
function renderWhy(){
  const sq=splitQs();
  document.getElementById('nsplit').textContent=sq.length;
  const counts={}; sq.forEach(q=>counts[q.cat]=(counts[q.cat]||0)+1);
  document.getElementById('legend').innerHTML=CATORDER.map(c=>{
    const m=CATMETA_full(c);
    return `<div class="lc l-${c}"><h4>${m[0]}<span class="ct">${counts[c]||0}</span></h4><p>${m[1]}</p></div>`}).join('');
  const fb=document.getElementById('whyFilter');
  fb.innerHTML=`<button class="chip" aria-pressed="${WHYCAT==='all'}" onclick="setWhy('all')">All ${sq.length}</button>`+
    CATORDER.map(c=>`<button class="chip" aria-pressed="${WHYCAT===c}" onclick="setWhy('${c}')">
      <span class="dot k-${c}"></span>${CATMETA[c][0]} ${counts[c]||0}</button>`).join('');
  renderWhyList();
}
function CATMETA_full(c){return CATMETA[c]}
function setWhy(c){WHYCAT=c;renderWhy()}
function renderWhyList(){
  let sq=splitQs().filter(q=>WHYCAT==='all'||q.cat===WHYCAT);
  sq.sort((a,b)=>{
    const na=Object.values(a.runs).filter(r=>r.c).length, nb=Object.values(b.runs).filter(r=>r.c).length;
    return na-nb||qnum(a.qid)-qnum(b.qid);
  });
  const el=document.getElementById('whyList');
  if(!sq.length){el.innerHTML='<p class="empty-note">No questions in this bucket.</p>';return}
  el.innerHTML=sq.map(q=>{
    const rr=LABELS.filter(L=>q.runs[L.label]);
    const cor=rr.filter(L=>q.runs[L.label].c), wr=rr.filter(L=>!q.runs[L.label].c);
    const cell=L=>{const r=q.runs[L.label];return `<div class="ag ${r.c?'c':'w'}">
        <span>${r.c?'✓':'✗'}</span><span class="rl">${esc(L.short)}</span>
        <span class="rv">${esc(r.a||'(none)')}</span></div>`};
    const note=NOTES[q.qid]?`<div class="note"><span class="vh">Trajectory-verified — why</span>${esc(NOTES[q.qid])}</div>`:'';
    return `<div class="qcard">
      <div class="top"><span class="qh">${esc(q.qid)}${q.corrected?'<span class="corrtag">GT corrected</span>':''}</span>
        <span class="badge b-${q.cat}">${CATMETA[q.cat][0]}</span></div>
      <div class="qq">${esc(q.text||'')}</div>
      <div class="id">Ideal: <b>${esc(q.ideal)}</b> &nbsp;·&nbsp; ${esc(q.em)} &nbsp;·&nbsp;
        <span class="rc">${cor.length} right / ${wr.length} wrong</span></div>
      ${corrNote(q.qid)}${note}
      <div class="ansgrid">${cor.map(cell).join('')}${wr.map(cell).join('')}</div>
    </div>`}).join('');
}

/* ---------- init ---------- */
buildToggles();renderGrid();renderWhy();
</script>
"""
HTML=HTML.replace("__DATA__",DATA)
OUT=os.path.join(HERE,"topology_failure_dashboard.html")
open(OUT,"w").write(HTML)
print("wrote",OUT, round(len(HTML)/1024),"KB")
