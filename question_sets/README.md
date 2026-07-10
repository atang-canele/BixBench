# BixBench question subsets

Reusable slices of the 205-question benchmark, derived from the **answer
multiverse**: each question was answered by all 7 topologies in the k=1 grid
(`study_runs/topology-grid/grid1-*`, GLM-graded), and we counted how many of the
7 got it right. A question only helps *compare methods* if the methods disagree
on it — so we split by that.

Regenerate with `python3 scratch_results/make_question_sets.py` (deterministic,
no API). Each set has a `.txt` (comma-separated, paste straight into
`--question-ids`) and a `.csv` (per-question metadata).

## The sets

| Set | N | What / when to use |
|-----|---|--------------------|
| **discriminating_76** | 76 | **DEFAULT cheap benchmark.** Questions where 1–6 of 7 topologies were correct — the only items whose outcome depends on which method ran. Drops the 35 all-right and 94 all-wrong items (every method scores identically on those). |
| discriminating_q1..q4 | 19 each | The 76 split into 4 balanced mini-benchmarks (stratified by difficulty). Run one quarter for a fast, representative spot check. |
| **hardmode** | 86 | All-wrong (0/7) questions that are genuinely hard — every current method fails. **Useless for topology-vs-topology** (all score 0); informative only when testing a NEW / stronger method, where a flip is unambiguous signal. |
| flagged_review | 12 | All-wrong items that are NOT clean model misses: 8 answer-extraction glitches (tool-call JSON leaked into the answer field → a rig bug, not a model error) + 4 near-boundary numerics where the grade may be too strict. Eyeball, don't score. |

Not stored as a set: the **35 all-right** (7/7) questions — pure ballast for a
comparison. The 205-question full run remains the source of truth for a headline
accuracy number.

## Usage

```bash
# default cheap benchmark
modal run --detach modal_app/app.py --question-ids "$(cat question_sets/discriminating_76.txt)" --run-id disc76-run1

# quick quarter
modal run --detach modal_app/app.py --question-ids "$(cat question_sets/discriminating_q1.txt)" --run-id q1-smoke
```

## Caveats (read before trusting)

1. **Selection leakage.** These sets were chosen *using* the 7 topologies' own
   results. Valid for ranking a **new** method or for **replication** (k=3
   re-runs). NOT valid for re-declaring which of the *original 7* is best — that
   selects the questions where they disagree most, then measures their
   disagreement, inflating the gaps (train-on-test).
2. **k=1 basis.** One draw per topology, so a question at the 4/7 boundary might
   wobble to 3/7 or 5/7 on a re-draw. The edges of the 76 are fuzzy. Rerun the
   generator once k=3 data is in to firm them up.
3. **Not a headline number.** Accuracy measured on `discriminating_76` will be
   far lower than on the full 205 (you removed the easy wins) and is not
   comparable to published BixBench numbers. It's a *ranking* tool, not a score.
4. **The grader is mostly fine.** The all-wrong questions are genuinely hard, not
   mis-scored — an earlier "format artifacts" heuristic was wrong. Only the 12 in
   `flagged_review` are questionable, and most of those are a rig extraction bug.
