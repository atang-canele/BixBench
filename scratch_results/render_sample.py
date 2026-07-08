"""Render scratch_results/sample.csv to a readable standalone HTML page.
Run: uv run python scratch_results/render_sample.py  ->  scratch_results/sample.html
"""
import html
import pandas as pd
from datasets import load_dataset

sample = pd.read_csv("scratch_results/sample.csv")
ds = load_dataset("futurehouse/BixBench")["train"].to_pandas().set_index("question_id")

MODEL = "deepseek/deepseek-v4-flash (zero-shot, MCQ + refusal option)"

cards = []
n_correct = n_refused = 0
for _, r in sample.iterrows():
    row = ds.loc[r.uuid]
    refused = r.predicted == r.unsure
    correct = r.predicted == r.target
    n_correct += int(correct)
    n_refused += int(refused)
    if refused:
        badge, cls = "REFUSED (chose 'unsure')", "refused"
    elif correct:
        badge, cls = "CORRECT", "correct"
    else:
        badge, cls = "INCORRECT", "incorrect"
    cards.append(f"""
    <div class="card {cls}">
      <div class="head"><span class="id">{html.escape(r.uuid)}</span><span class="badge {cls}">{badge}</span></div>
      <div class="q">{html.escape(str(r.question))}</div>
      <div class="grid">
        <div><span class="k">Correct answer</span><span class="v ideal">{html.escape(str(row['ideal']))}</span></div>
        <div><span class="k">Model picked</span><span class="v">option {html.escape(str(r.predicted))}</span></div>
        <div><span class="k">Correct option</span><span class="v">option {html.escape(str(r.target))}</span></div>
        <div><span class="k">'Unsure' was</span><span class="v">option {html.escape(str(r.unsure))}</span></div>
      </div>
    </div>""")

summary = f"{n_correct}/{len(sample)} correct &nbsp;·&nbsp; {n_refused}/{len(sample)} refused"

page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BixBench sample results</title>
<style>
 body{{font:15px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;max-width:860px;margin:40px auto;padding:0 20px;color:#1a1a1a;background:#fafafa}}
 h1{{font-size:22px;margin:0 0 4px}}
 .sub{{color:#666;margin:0 0 24px}}
 .sum{{background:#fff;border:1px solid #e3e3e3;border-radius:10px;padding:12px 16px;margin-bottom:24px;font-weight:600}}
 .card{{background:#fff;border:1px solid #e3e3e3;border-left-width:5px;border-radius:10px;padding:16px 18px;margin-bottom:16px}}
 .card.correct{{border-left-color:#2e9e4f}} .card.incorrect{{border-left-color:#d23f3f}} .card.refused{{border-left-color:#d99100}}
 .head{{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}}
 .id{{font-family:ui-monospace,monospace;color:#888;font-size:13px}}
 .badge{{font-size:12px;font-weight:700;letter-spacing:.04em;padding:3px 9px;border-radius:20px;color:#fff}}
 .badge.correct{{background:#2e9e4f}} .badge.incorrect{{background:#d23f3f}} .badge.refused{{background:#d99100}}
 .q{{margin-bottom:14px}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px 24px;border-top:1px solid #f0f0f0;padding-top:12px}}
 .k{{display:block;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#999}}
 .v{{font-weight:600}} .v.ideal{{font-family:ui-monospace,monospace;color:#2e9e4f}}
 .note{{color:#777;font-size:13px;margin-top:8px}}
</style></head><body>
<h1>BixBench — zero-shot sample</h1>
<p class="sub">{html.escape(MODEL)}</p>
<div class="sum">{summary}</div>
{''.join(cards)}
<p class="note">Note: the model only returned a letter (A–E); the letter→text mapping is randomized per question at eval time and isn't stored, so we show the correct answer text from the dataset for context. "Refused" means it chose the unsure/refusal option — the expected zero-shot behavior, since these need running real analysis code to answer.</p>
</body></html>"""

with open("scratch_results/sample.html", "w") as f:
    f.write(page)
print("wrote scratch_results/sample.html")
