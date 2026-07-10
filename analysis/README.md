# BixBench topology-grid analysis

Interactive dashboard + data for the per-question analysis of the topology×protocol study.

## Contents
- **`topology_failure_dashboard.html`** — self-contained interactive dashboard (open in a browser).
  - *Topology grid* tab: 205 questions × 17 runs (7 topology cells, 3 single-agent replicates,
    4 subagents-on variants, 3 other solver models), correct/wrong matrix; click any row for every
    run's answer vs. the ideal.
  - *Why it goes wrong* tab: the split questions bucketed by failure mode
    (correlated-wrong, scattered, grader-conflict, precision, contested, no-answer).
- **`master.json`** — the assembled per-question dataset the dashboard is built from
  (question text, ideal, per-run answer + correctness, failure category, per-run accuracy).
- **`build_dashboard.py`** — regenerates the HTML from `master.json`, applying the ground-truth
  corrections. Run: `python analysis/build_dashboard.py`.

## Ground-truth corrections
Some BixBench `ideal` answers are wrong (e.g. **bix-4-q2**: the question asks for the *median* DVMC
but the stored ideal `0.57` is the *mean*; the true median is `0.54`). These are recorded as an
auditable overlay in [`../scratch_results/gt_corrections.json`](../scratch_results/gt_corrections.json)
and applied at build time — the raw `study_runs/*/grades.csv` files are left untouched. Each entry
documents the original value, corrected value, re-grade tolerance, reason, and evidence file.

All runs graded by GLM 5.2; solver DeepSeek V4 Flash except the MiniMax / GLM / DeepSeek-Pro cells;
k=1 per cell. Raw trajectories (~2 GB) live on the Modal volume and are not committed here.
