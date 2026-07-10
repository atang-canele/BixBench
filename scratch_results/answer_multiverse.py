#!/usr/bin/env python3
"""Direction 1: the Answer Multiverse (offline, no API).

For each BixBench question, pool the answers from every topology run in the
grid1 k=1 grid (one draw per topology), cluster them by value, and classify
the question by the *shape* of that pile:

  converge_correct : the crowd agrees AND is right
  converge_wrong   : the crowd agrees AND is wrong  <-- the dangerous ones
                     (correlated error / manufactured consensus)
  contested        : a right cluster and a wrong cluster both substantial
  scattered        : no agreement, answers spread out

Correctness per answer is taken from the already-computed GLM grade
(`correct` column) so this script makes ZERO model calls.
"""
import csv, glob, os, re, sys, collections, json

csv.field_size_limit(sys.maxsize)
ROOT = os.path.join(os.path.dirname(__file__), "..", "study_runs", "topology-grid")

NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def sig3(x):
    """Round to 3 significant figures for clustering near-equal numbers."""
    if x == 0:
        return 0.0
    from math import log10, floor
    d = 3 - int(floor(log10(abs(x)))) - 1
    return round(x, d)


def cluster_key(ans, eval_mode):
    """Canonical key so 1.666655 and 1.667 land together, 1.612101 stays apart,
    and 'Downregulation...' / 'Down-regulation' collapse to one text key."""
    a = (ans or "").strip()
    low = a.lower()
    # non-answers
    if not a or low.startswith(("na", "n/a", "not ", "none", "unknown")):
        return "<none>"
    m = NUM_RE.search(a)
    # prefer numeric key when the answer leads with / is dominated by a number
    if m and (eval_mode != "llm_verifier" or a[:1].isdigit() or a[:1] in "+-."):
        try:
            return f"num:{sig3(float(m.group()))}"
        except ValueError:
            pass
    # text key: strip non-alphanumerics, take the leading content word
    words = re.findall(r"[a-z0-9]+", low)
    return "txt:" + (words[0] if words else "<empty>")


def load():
    byq = {}  # qid -> {topo: (correct_bool, answer, ideal, eval_mode)}
    for d in sorted(glob.glob(os.path.join(ROOT, "grid1-*"))):
        topo = os.path.basename(d).replace("grid1-", "")
        for r in csv.DictReader(open(os.path.join(d, "grades.csv"))):
            byq.setdefault(r["qid"], {})[topo] = (
                r["correct"].strip().lower() == "true",
                r["agent_answer"],
                r["ideal_answer"],
                r["eval_mode"],
            )
    return byq


def classify(runs):
    """runs: list of (topo, correct, answer, eval_mode). Returns dict of stats."""
    k = len(runs)
    eval_mode = runs[0][3]
    # cluster
    clusters = collections.defaultdict(list)  # key -> list of (topo, correct, ans)
    for topo, correct, ans, em in runs:
        clusters[cluster_key(ans, em)].append((topo, correct, ans))
    sized = sorted(clusters.items(), key=lambda kv: -len(kv[1]))
    top_key, top_members = sized[0]
    s1 = len(top_members)
    top_correct = sum(c for _, c, _ in top_members) >= (s1 + 1) // 2
    s2 = len(sized[1][1]) if len(sized) > 1 else 0
    n_correct = sum(c for _, c, _, _ in runs)
    n_distinct = len(sized)

    frac = s1 / k
    if frac >= 0.6 and top_correct:
        regime = "converge_correct"
    elif frac >= 0.6 and not top_correct:
        regime = "converge_wrong"
    elif s1 >= 2 and s2 >= 2 and n_correct > 0 and n_correct < k:
        regime = "contested"
    elif frac < 0.4:
        regime = "scattered"
    else:
        # plurality but not majority; call by whether the plurality is right
        regime = "lean_correct" if top_correct else "lean_wrong"

    # is a correlated WRONG cluster present (>=2 runs share one wrong value)?
    corr_wrong = max(
        (len(m) for key, m in clusters.items()
         if len(m) >= 2 and sum(c for _, c, _ in m) < (len(m) + 1) // 2 + 1
         and sum(c for _, c, _ in m) == 0),
        default=0,
    )
    return dict(
        k=k, eval_mode=eval_mode, n_correct=n_correct, n_distinct=n_distinct,
        top_key=top_key, top_size=s1, top_correct=top_correct,
        second_size=s2, regime=regime, corr_wrong=corr_wrong,
    )


def main():
    byq = load()
    rows = []
    for qid, runs_d in byq.items():
        runs = [(t, c, a, em) for t, (c, a, ide, em) in runs_d.items()]
        ideal = next(iter(runs_d.values()))[2]
        st = classify(runs)
        st["qid"] = qid
        st["ideal"] = ideal
        rows.append(st)

    # write per-question csv
    out = os.path.join(ROOT, "answer_multiverse.csv")
    cols = ["qid", "eval_mode", "k", "regime", "n_correct", "n_distinct",
            "top_size", "top_correct", "second_size", "corr_wrong",
            "top_key", "ideal"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["qid"]):
            w.writerow({c: r.get(c, "") for c in cols})

    # summary
    reg = collections.Counter(r["regime"] for r in rows)
    print(f"Questions: {len(rows)}  (k={collections.Counter(r['k'] for r in rows)})\n")
    print("REGIME BREAKDOWN")
    order = ["converge_correct", "lean_correct", "contested", "scattered",
             "lean_wrong", "converge_wrong"]
    for g in order:
        n = reg.get(g, 0)
        print(f"  {g:18s} {n:3d}  ({100*n/len(rows):4.1f}%)")
    for g in reg:
        if g not in order:
            print(f"  {g:18s} {reg[g]:3d}")

    n_corrwrong = sum(1 for r in rows if r["corr_wrong"] >= 2)
    print(f"\nQuestions with a correlated WRONG cluster (>=2 runs share one wrong value): {n_corrwrong}")

    print("\n--- CONVERGE_WRONG: crowd agrees, crowd is wrong (most dangerous) ---")
    for r in sorted(rows, key=lambda r: -r["top_size"]):
        if r["regime"] == "converge_wrong":
            print(f"  {r['qid']:12s} {r['top_size']}/{r['k']} agree on {r['top_key']:20s} ideal={r['ideal'][:32]!r}")

    print("\n--- CONTESTED: a right cluster and a wrong cluster compete ---")
    for r in sorted(rows, key=lambda r: r["qid"]):
        if r["regime"] == "contested":
            print(f"  {r['qid']:12s} correct {r['n_correct']}/{r['k']}, "
                  f"{r['n_distinct']} distinct, corr_wrong={r['corr_wrong']} ideal={r['ideal'][:28]!r}")

    print(f"\nWrote per-question table -> {os.path.relpath(out)}")


if __name__ == "__main__":
    main()
