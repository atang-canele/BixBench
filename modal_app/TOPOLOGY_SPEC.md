# Topology × Protocol — As-Built Implementation Spec

*What each cell **actually does** on this rig, call by call. This is the implementation
contract for [`topologies.py`](topologies.py) + [`opencode_multiagent.json`](opencode_multiagent.json).*

**How this differs from the other docs.** The *Canonical Implementation Reference* gives the
source-paper algorithms; the *Study Design & Catalog* gives the grid and which cells matter;
[`DECISIONS.md`](DECISIONS.md) §13 records *why* we built it this way. **This doc is the
as-built spec** — the exact stage sequence, which OpenCode agent runs each stage, what text
crosses each edge, and what lands in the trajectory. If the code and this doc disagree, the
code wins and this doc is a bug.

---

## 0. Shared substrate (every cell)

**A "call"** = one headless `opencode run` (`harness._run_opencode` → `topologies._solve`):
- `opencode run --auto --format json -m <model> [--agent <name>] "<task>"`, cwd = a workdir.
- **Fresh session every call** (no `--continue`): the *only* thing that crosses between calls
  is (a) the text we inject into the next `task`, and (b) files left in the shared workdir
  (chiefly `notebook.ipynb`). This is deliberate — it's what lets us control the protocol
  shape precisely instead of leaking the whole transcript.
- `_solve` returns a dict: `stdout`, `answer` (last `<answer>…</answer>`), `handoff`
  (last `<handoff>…</handoff>`), `critique` (last `<critique>…</critique>`), `gist`
  (last `<gist>…</gist>`), `num_actions`, `timed_out`, `reason`, `peak_rss_mb`,
  `usage` (per-`step_finish` tokens+cost).

**Four fixed roles** (defined once in `opencode_multiagent.json`, invoked by `--agent`):
| Role | `--agent` | Tools | Runs where | Emits |
|---|---|---|---|---|
| **Solver** | *(none → `build`)* | full (bash/edit/write); subagents OFF (`task:false`) | capsule workdir (data + `AGENTS.md`) | `<answer>` (+ `<handoff>` / `<gist>` where the cell asks) |
| **Aggregator** | `aggregator` | **none** | a **clean sibling** `…__agg/` dir (empty `AGENTS.md`, no data) | `<answer>` |
| **Critic** | `critic` | read-only (read/bash/grep/glob/list) | capsule workdir (so it can read `notebook.ipynb`) | `<critique>` |
| **Orchestrator** | `orchestrator` | read-only (read/bash/grep/glob/list) | its own capsule copy `qid/orch` | `<subtasks>` |

**The protocol axis + the board** (`board.py`; DECISIONS.md §9 resolution — file-based, no MCP):
- `run_topology(..., protocol=…)` selects the context-protocol column; invalid
  (topology, protocol) pairs **raise** (`PROTOCOL_VALIDITY` = the study's validity map;
  `protocol=None` → the topology's native column, `PROTOCOL_DEFAULT`).
- What crosses a P2/P3 edge is ONE compact `<gist>` (FINDING/EVIDENCE/CAVEAT, capped 2000
  chars, **no confidence stated** — anti-conformity). The supervisor extracts it from
  stdout and files it on the board (`<qid>__board/`, a clean sibling dir): **p2** → the
  append-only `broadcast.log` (unfiltered); **p3raw** → `gists/verified/` directly (no
  gate); **p3v** → `gists/pending/` until `_run_gate` provenance-checks it with the fixed
  critic *in the posting peer's workdir* (all_clear → `verified/`; else `rejected/` + a
  dead-end constraint).
- Reads are hybrid: `board.digest()` (capped 3000 chars, newest kept) is **injected into
  the next round's prompt** (guaranteed delivery — the compliance hedge for DeepSeek), and
  the board dir path is named in the prompt so an agent MAY browse it with its own tools.
- Sharing happens at **round barriers** (a second pass / next layer / next turn). T7's
  async is scheduler-simulated: the supervisor claims queue tasks (atomic rename — never
  the agent) and dispatches concurrent short runs per turn. Not free-running peers.

**Fixed invariants** (enforced in code):
- Aggregator runs in a sibling dir (`_agg_dir`), never nested under the capsule dir, so the
  capsule's `AGENTS.md` can't reach it → the aggregator is genuinely *fixed* across cells.
- Communication unit is capped at `CU_MAX_CHARS = 4000` → a chain stays "structured-summary",
  can't silently become a full-transcript handoff.
- Every cell emits the **same trajectory JSON** (`emit_trajectory.build_trajectory`); the grader
  is untouched. Per-stage usage is recorded in `metadata.stages[]` and summed.

**Trajectory metadata every cell writes:** `topology`, `protocol` (human label),
`protocol_axis` (`single|p0|p1|p2|p3raw|p3v` — the analysis pivot), `capsule_uuid`,
`n_llm_calls`, `stages[]` (per call: `role`, tokens/cost, and `peak_rss_mb`), summed usage
(`cost_usd`, `input/output/reasoning/cache_*_tokens`, `total_tokens`, `llm_steps`),
`num_actions`, `timed_out`, `aggregated`, plus cell-specific knobs. **Uniform robustness +
resource fields (every cell, 2026-07-07):** `peak_rss_mb` (max across stages — the per-capsule
memory footprint, also feeds the heavy-tier routing census; ≈ true container peak at
`parallel_workers=1`), `aggregator_fell_back` (the aggregator emitted no `<answer>` and we used
the first raw candidate), and `answer_recovered` (the final answer came via any fallback rather
than the clean primary path — the audit signal for the answer-capture fixes). The aggregator's
own stdout is captured in the `.opencode.log` (`===== aggregator =====`) alongside every other
stage. Board cells additionally write `board.counters()`: `board_gists_posted`, `verified_count`,
`rejected_count`, `pending_count`, `constraints_count`, `broadcasts`, `tasks_open/claimed/done`,
`board_digests_built`.

---

## 1. T0 — Single (`t0_single`) · baseline / matched-compute anchor

- **Cell:** T0 × single. **Knobs:** `aggregate` (default `False`).
- **Protocol label:** `single`.

```
stage_solver:  r = solve(build_task_prompt(question))        # build agent, capsule workdir
answer = r.answer
if aggregate and answer:                                      # optional strict-invariant anchor
    answer = aggregate([answer])                              # aggregator, clean sibling dir
emit(T0, protocol="single")
```

- **Edges:** none (or solver→aggregator if `aggregate`).
- **Note:** with `aggregate=False` this is the locked baseline solver. On Modal, plain
  `--topology single` (no `--aggregate`) is routed to `run_capsule` directly (bit-for-bit
  baseline, `opencode.json`); `t0_single` is the `topologies.py` path used when `--aggregate`.

---

## 2. T1 — Chain (`t1_chain`) · Chain-of-Agents

- **Cell:** T1 × P1 (structured-summary handoff, notebook-ON). **Knobs:** `chain_n` (default 3), `aggregate`.
- **Protocol label:** `P1-structured-summary+notebook-ON`.

```
prepare ONE shared workdir (data + AGENTS.md)
cu = ""
for i in 1..chain_n:
    r = solve(build_chain_worker_prompt(question, i, chain_n, cu))   # build agent, SAME workdir, fresh session
    cu = (r.handoff or r.stdout[-4000:])[:4000]                      # the communication unit → next worker
    answer = r.answer or answer                                      # carry forward last non-empty (capture fallback)
if aggregate and answer: answer = aggregate([answer])                # optional finalizer
emit(T1, protocol="P1-structured-summary+notebook-ON")
```

- **What crosses each edge (worker i → i+1):** the capped `<handoff>` block *only* (FINDINGS /
  OPEN / NEXT), injected into worker i+1's prompt — **plus** the shared `notebook.ipynb` on disk
  (notebook-ON). Not the transcript.
- **Fidelity:** if a worker omits `<handoff>`, we fall back to its last 4000 chars of stdout so
  the relay doesn't stall (recorded implicitly — the CU is still capped). Homogeneous refiner
  (single model) → expect diminishing returns past a few passes.
- **Answer-capture robustness (2026-07-07 fix):** every worker (not just the last) emits a
  current-best `<answer>` — a pure capture fallback, NOT injected downstream (the `<handoff>` is
  still the only thing crossing the edge). Capture carries the last non-empty answer forward, so a
  dropped final-worker tag falls back to an earlier worker instead of grading `no_answer`.
  `metadata.answer_recovered` flags when the fallback fired.

---

## 3. T1c — Feedback loop (`t1c_loop`) · Self-Refine + provenance critic

- **Cell:** T1c × P1 (generator↔evaluator). **Knobs:** `loop_r` (default 2, = max rounds), `aggregate`.
- **Protocol label:** `P1-loop(provenance-critic)`.

```
prepare workdir
d = solve(build_task_prompt(question))            # generator (build agent)
answer = d.answer
for r_i in 1..loop_r:
    crit = solve(build_critic_task(question, answer), agent="critic")   # reads notebook.ipynb
    critique = crit.critique or crit.stdout[-4000:]
    if answer and normalized(critique) contains "all_clear:yes": break  # stop only once we HAVE an answer
    rev = solve(build_revise_prompt(question, critique))               # generator revises
    answer = rev.answer or answer
if aggregate and answer: answer = aggregate([answer])
emit(T1c, protocol="P1-loop(provenance-critic)", loop_r_used=<rounds actually run>)
```

- **Critic = provenance checker, NOT correctness oracle.** It checks each claim ⇐ an *executed*
  notebook cell output (BixBench has no hard verifier). This is the single biggest divergence
  from Self-Refine/DeLM and must be stated as a limitation. The critic is the **same component**
  reused later by T7.
- **Edges:** generator→critic (draft), critic→generator (critique), iterated.
- **Answer-capture robustness (2026-07-07 fix):** the early-stop is guarded on `answer` being
  non-empty — if the generator emits no `<answer>` and the critic immediately says `all_clear`, the
  loop still runs one revise (which is prompted to emit `<answer>`) rather than returning empty.
  `metadata.answer_recovered` flags this.

---

## 4. T2 — Parallel (`t2_parallel`) · Self-Consistency ensemble + cooperative-k columns

- **Cells:** T2 × {P0, P2, P3raw, P3v}. **Knobs:** `parallel_k` (default 3), `protocol`
  (default `p0`), `parallel_workers` (threads within the container, default 1 = sequential),
  `aggregate` (**always** aggregates if any candidate exists — the param is a no-op for T2 by design).
- **Protocol labels:** `P0-isolated(ensemble)` · `P2-broadcast(coop-k)` ·
  `P3raw-sharedboard(coop-k)` · `P3verified-sharedboard(coop-k)`.

```
resolve capsule once
for j in 1..parallel_k:                                   # each in its OWN workdir  qid/rep{j}  (isolated)
    r_j = solve(build_task_prompt(question) [+ GIST_INSTRUCTION if protocol != p0])
if protocol != p0:                                        # the cooperative-k share point (TWO-PASS)
    board.post(rep{j}, r_j.gist or r_j.answer)   for each j
    if p3v: _run_gate(...)                                # fixed critic gates pending → verified
    for j in 1..parallel_k:                               # pass 2: SAME workdir/notebook refines
        r_j = solve(build_coop_refine_prompt(question, board.digest()))
candidates = [pass-2 answer or pass-1 answer, per replica, if non-empty]
answer = aggregate(candidates) if candidates else ""      # aggregator marginalizes → one answer
nb = richest notebook across the k replica dirs
emit(T2, protocol_axis, parallel_k, relay_passes=1|2, n_candidates, board counters)
```

- **P0 = the isolated endpoint** the shared columns must beat to justify their cost —
  bit-for-bit the original ensemble (no gist instruction, single pass).
- **P2/P3 are deliberately TWO-PASS** (one synchronized share point): a single-pass ensemble
  has no moment at which sharing could happen. Distinct from T6 debate, which exchanges full
  peer ANSWERS and iterates R rounds; here what crosses is the compact gist (digest-mediated).
- **Scaling note:** `parallel_workers>1` runs the k solves on threads *inside one container* →
  k× memory. On Modal that means the solo `run_one_topo` tier; at real scale P0 replicas can
  instead fan out as separate containers (not wired).

---

## 5. T3 — Star (`t3_star`) · Orchestrator-Workers

- **Cells:** T3 × {P0, P1, P2, P3raw, P3v}. **Knobs:** `star_k` (default 3 = max subtasks),
  `protocol` (default `p1` = the native orchestrator-workers cell), `parallel_workers`.
- **Protocol labels:** `P0-subtask-only(star)` · `P1-orchestrator-briefing(star)` ·
  `P2-hub-relay(star)` · `P3raw-/P3verified-sharedboard(star)`.

```
o = solve(build_decompose_task(question, star_k), agent="orchestrator")   # read-only, own capsule copy qid/orch
subtasks = parse <subtasks> (clamped to star_k)          # [] → decompose_fallback=True → k× whole question
briefing = the numbered subtask list                     # "" when protocol == p0
for j, sub in subtasks:                                  # workers ISOLATED, own capsule copy qid/w{j}
    r_j = solve(build_star_worker_prompt(question, sub, briefing [+ gist ask if board]))
if protocol in {p2, p3raw, p3v}:                         # hub-relayed RELAY pass
    board.post(w{j}, gist or answer);  if p3v: _run_gate(...)
    r_j = solve(build_star_worker_prompt(..., board_section=digest))     # same workdirs
candidates = ["[subtask j: …]\n" + answer per worker]    # subtask context travels to the aggregator
answer = aggregate(candidates)                            # the synthesis IS the fixed aggregator
emit(T3, protocol_axis, star_k, n_subtasks, decompose_fallback, relay_passes, board counters)
```

- **Decomposition policy is identical across all protocol columns** (same orchestrator agent,
  same prompt, same parser) — only what crosses the worker edges varies.
- **Columns:** p0 = question + own subtask only · p1 adds the coordinator's plan · p2/p3 add
  the sibling-findings digest on a second pass (on a star, broadcast is hub-relayed by
  construction) · p3v gates it with the fixed critic.
- **No bespoke orchestrator-synthesis call** — the merge is the one fixed aggregator
  (one-aggregator invariant; aggregator quality is the dominant confound).

---

## 6. T5 — Layered (`t5_moa`) · Mixture-of-Agents (homogeneous → Self-MoA)

- **Cells:** T5 × {P2, P3raw, P3v} (P0 would degenerate to T2; native = P2). **Knobs:**
  `moa_n` (default 3 proposers), `moa_layers` (default 2; sweep {1,2,3} — don't assume the
  2-layer sweet spot), `protocol`, `parallel_workers`.
- **Protocol labels:** `P2-broadcast(MoA)` · `P3raw-/P3verified-sharedboard(MoA)`.

```
layer 1: r_j = solve(build_task_prompt(question) [+ gist ask if board])   # == a T2 solver pass
for L in 2..moa_layers:                                   # proposer j KEEPS its workdir qid/prop{j}
    block = build_candidate_block(prior answers)          # p2: full prior-layer answers
          | build_board_section(board.digest())           # p3raw/p3v: (gated) gist digest instead
    r_j = solve(build_moa_layer_prompt(question, block))  # aggregate-and-synthesize, don't copy
answer = aggregate(final-layer answers)
emit(T5, protocol_axis, moa_n, moa_layers, board counters)
```

- **Proposers keep their notebooks across layers** — cross-proposer flow happens only through
  the injected context, so persistent notebooks add depth without collapsing MoA into a chain.
- Single model ⇒ **Self-MoA** (a propose-then-aggregate test, NOT diverse-model aggregation —
  scoped limitation).

---

## 7. T6 — Mesh (`t6_debate`) · Multi-Agent Debate (defensive homogeneous variant)

- **Cell:** T6 × P2 iterated (the combo IS debate; only column). **Knobs:** `debate_m`
  (default 3), `debate_r` (default 2 revision rounds), `parallel_workers`.
- **Protocol label:** `P2-broadcast-iterated(debate)`.

```
round 0: r_j = solve(build_task_prompt(question))         # m independent solves == T2 P0
for r_i in 1..debate_r:                                   # agent j KEEPS its workdir qid/dbt{j}
    break if all m answers identical (unanimity — nothing left to exchange)
    r_j = solve(build_debate_revise_prompt(question, peers=others' latest ANSWERS))
answer = aggregate(final answers)                          # the "majority" step
emit(T6, protocol_axis=p2, debate_m, debate_r_max, debate_r_used)
```

- **Conformity defenses** (single-model group; Wu et al. 2025): only final ANSWERS cross
  (never reasoning or confidence), attribution is anonymous, and the revise prompt states
  that agreement is not evidence — verify against your own notebook before changing.

---

## 8. T7 — Peer (`t7_delm`) · DeLM: task queue + verified board

- **Cell:** T7 × P3v + queue (only column — the queue + claim protocol is exactly what
  distinguishes T7×P3v from T2×P3v). **Knobs:** `delm_k` (default 3 peers),
  `delm_max_turns` (default 6), `parallel_workers`. Wall budget `T7_WALL_BUDGET_S=5400`.
- **Protocol label:** `P3verified+queue(DeLM)`.

```
o = solve(build_decompose_task(question, 2k), agent="orchestrator")   # seeds the queue ONCE
board.seed_queue(subtasks)                               # then NO coordinator mid-run
while open tasks and turns < delm_max_turns and wall < budget:
    supervisor claims ≤ k open tasks (atomic rename — agents never claim)
    r = solve(build_delm_peer_prompt(question, task, verified digest))   # peer{j} keeps its workdir
    board.post(peer, gist or stdout tail)  → pending
    parse ≤1 <new_task> per peer per turn → board.push_task (capped)
    _run_gate(...)                                        # critic: pending → verified | rejected+constraint
answer = aggregate(verified gists)                        # gate_fallback → all posted gists
emit(T7, protocol_axis=p3v, delm_k, turns_used, tasks_seeded, gate_fallback, board counters)
```

- **Async is scheduler-simulated** (supervisor turns), not free-running — stated limitation.
- **BixBench has no hard verifier** ⇒ the gate is the provenance critic, NOT a correctness
  oracle — the study's biggest divergence from DeLM's home turf (SWE-bench/math). If the
  verified column still doesn't beat raw, that is itself the finding.

---

## 9. Status

| Cell | Function | State |
|---|---|---|
| T0 single | `t0_single` / `run_capsule` | **built**; paid smoke done (baseline locked, §12) |
| T1 chain | `t1_chain` | **built + flow-validated**; paid smoke pending |
| T1c loop | `t1c_loop` | **built + flow-validated**; paid smoke pending |
| T2 parallel (P0/P2/P3raw/P3v) | `t2_parallel` | **built + smoke-validated** (2026-07-07, p3v/Modal; gate rejected 2/2) |
| T3 star (P0/P1/P2/P3raw/P3v) | `t3_star` | **built + smoke-validated** (2026-07-07, p0 + p3v; gate promoted 1) |
| T5 MoA (P2/P3raw/P3v) | `t5_moa` | **built + smoke-validated** (2026-07-07, p2/Modal) |
| T6 debate (P2) | `t6_debate` | **built + smoke-validated** (2026-07-07, 2 rounds/Modal) |
| T7 DeLM (P3v+queue) | `t7_delm` | **built + smoke-validated** (2026-07-07; queue drained, gate 1 verified / 1 rejected) |

**Smoke evidence (2026-07-07, `bix-1-q1`, k=1 — plumbing only, NOT accuracy):** every cell emits
a valid trajectory with correct `protocol_axis`/knobs, one stage per role, non-zero tokens, and
the grading seam confirmed (grader extracts answers, not `no_answer`). The provenance gate showed
its full range across cells — promote-only (T3×p3v 1/0), split (T7 1/1), reject-all (T2 0/2) —
evidence it discriminates rather than rubber-stamps. Watch on the grid: DeepSeek sometimes skips
the `<gist>`/`<answer>` block (graceful fallback fired), and the aggregator sometimes narrates
instead of returning a bare value.

**Evaluation discipline (DECISIONS.md §12):** noise floor ≈ ±4pt; every cell must be run k≥3
and reported mean ± sd. A single-run delta between cells is meaningless.
