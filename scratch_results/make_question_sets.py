#!/usr/bin/env python3
"""Generate reusable BixBench question subsets from the answer-multiverse table.

Reads the per-question multiverse table (answer_multiverse.py output) plus the
raw grid1 answers, and writes question_sets/ at repo root. Deterministic, no API.

Sets:
  discriminating_76   DEFAULT cheap benchmark. Questions where the 7 topologies
                      DISAGREED (1-6 of 7 correct) -> the only items that can
                      separate methods. All-right (35) and all-wrong (94) items
                      are ballast for a method comparison and are excluded.
  discriminating_q1..q4  the 76 split into 4 balanced mini-benchmarks (stratified
                      by difficulty via round-robin, so each ~19 is representative,
                      NOT q1=hardest). Run one quarter for a quick cheap signal.
  hardmode            all-wrong (0/7) questions that are GENUINELY hard (every
                      current method fails). Useless for topology-vs-topology
                      (all score 0); informative only when testing a NEW/stronger
                      method -- a flip here is unambiguous signal.
  flagged_review      the handful of all-wrong items that are NOT clean model
                      misses: answer-extraction glitches (tool-call JSON leaked
                      into the answer field -> a rig bug) and near-boundary
                      numeric answers where the grade might be too strict.

CAVEAT (leakage): these sets were derived from the 7 topologies' own k=1 grades.
Use them to rank a NEW method or to replicate (k=3) -- NOT to re-declare which of
the original 7 is best (that would select-then-test on the same runs and inflate
gaps). Also: k=1 basis means the 76's edges are fuzzy; rerun after k=3.
"""
import csv, glob, os, re, sys, collections

csv.field_size_limit(sys.maxsize)
HERE = os.path.dirname(__file__)
GRID = os.path.join(HERE, "..", "study_runs", "topology-grid")
SRC = os.path.join(GRID, "answer_multiverse.csv")
OUT = os.path.join(HERE, "..", "question_sets")
os.makedirs(OUT, exist_ok=True)
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def natkey(q):
    m = re.match(r"bix-(\d+)-q(\d+)", q)
    return (int(m.group(1)), int(m.group(2))) if m else (9999, 0)


def firstnum(a):
    m = NUM.search(a.replace("\\n", " "))
    try:
        return float(m.group()) if m else None
    except ValueError:
        return None


def parse_range(ideal):
    ns = [float(x) for x in NUM.findall(ideal.replace(" ", ""))]
    return (min(ns), max(ns)) if len(ns) >= 2 else None


def load_answers(qids):
    ans = collections.defaultdict(list)
    meta = {}
    for d in sorted(glob.glob(os.path.join(GRID, "grid1-*"))):
        for r in csv.DictReader(open(os.path.join(d, "grades.csv"))):
            if r["qid"] in qids:
                ans[r["qid"]].append(r["agent_answer"])
                meta[r["qid"]] = (r["ideal_answer"], r["eval_mode"])
    return ans, meta


def categorize_allwrong(qids, ans, meta):
    """genuine_hard | extraction_glitch | non_answer | tolerance_boundary"""
    cat = {}
    for q in qids:
        aa = ans[q]
        joined = " ".join(aa)
        n_empty = sum(1 for a in aa if a.strip() == "")
        glitch = any(t in joined for t in
                     ('tags"', '"priority"', '"status"', 'format":"unknown', "prt_", '"index":'))
        ideal, mode = meta[q]
        if n_empty >= len(aa) / 2:
            cat[q] = "non_answer"
        elif glitch:
            cat[q] = "extraction_glitch"
        else:
            rng = parse_range(ideal) if mode == "range_verifier" else None
            nums = [n for n in (firstnum(a) for a in aa) if n is not None]
            near = False
            if rng and nums:
                lo, hi = rng
                ctr = abs((lo + hi) / 2) or 1
                mode_n = collections.Counter(round(n, 8) for n in nums).most_common(1)[0][0]
                if not (lo <= mode_n <= hi) and min(abs(mode_n - lo), abs(mode_n - hi)) <= 0.15 * ctr:
                    near = True
            cat[q] = "tolerance_boundary" if near else "genuine_hard"
    return cat


def write(name, rows_by_qid, qids, cat=None):
    qids = sorted(qids, key=natkey)
    open(os.path.join(OUT, name + ".txt"), "w").write(",".join(qids) + "\n")
    cols = ["qid", "n_correct", "regime", "ideal"] + (["category"] if cat else [])
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for q in qids:
            r = rows_by_qid[q]
            row = [q, r["n_correct"], r["regime"], r["ideal"]]
            if cat:
                row.append(cat.get(q, ""))
            w.writerow(row)
    return qids


def main():
    rows = {r["qid"]: r for r in csv.DictReader(open(SRC))}
    for r in rows.values():
        r["n_correct"] = int(r["n_correct"])

    disc = [q for q, r in rows.items() if 0 < r["n_correct"] < 7]
    allwrong = set(q for q, r in rows.items() if r["n_correct"] == 0)
    ans, meta = load_answers(allwrong)
    cat = categorize_allwrong(allwrong, ans, meta)

    hardmode = [q for q in allwrong if cat[q] in ("genuine_hard", "tolerance_boundary")]
    review = [q for q in allwrong if cat[q] in ("extraction_glitch", "non_answer", "tolerance_boundary")]

    write("discriminating_76", rows, disc)
    write("hardmode", rows, hardmode, cat)
    write("flagged_review", rows, review, cat)

    # balanced quarters: sort by difficulty, round-robin into 4
    disc_sorted = sorted(disc, key=lambda q: (rows[q]["n_correct"], natkey(q)))
    quarters = [[], [], [], []]
    for i, q in enumerate(disc_sorted):
        quarters[i % 4].append(q)
    for i, qs in enumerate(quarters, 1):
        write(f"discriminating_q{i}", rows, qs)

    print(f"discriminating_76: {len(disc)}  (quarters: {[len(q) for q in quarters]})")
    print(f"hardmode         : {len(hardmode)}  (genuine-hard 0/7, incl boundary)")
    print(f"flagged_review   : {len(review)}  {dict(collections.Counter(cat[q] for q in review))}")
    print(f"\nWrote {OUT} (.txt = comma-sep for --question-ids; .csv = metadata)")


if __name__ == "__main__":
    main()
