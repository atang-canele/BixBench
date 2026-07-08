# BixBench Rig Migration — Modal + OpenCode Decision Log

> **Companion to the Topology Experiment design doc.** That doc governs the *science*
> (topology × context-protocol axes). This one governs the *substrate* — how and where
> a rollout runs. It records the 2026-07-06 migration off GCP/Aviary onto Modal +
> OpenCode. Same convention: `[x]` = locked, `[ ]` = open. Each decision carries the
> rationale and the confound/risk it addresses. Don't silently reverse a locked one.

---

## 0. What changed and why

The study previously ran on a **GCP VM** using the **Aviary/ldp `ReActAgent`** harness inside
per-rollout Docker containers. That stack was replaced. Two independent triggers:

- **Infra pain (GCP).** The full-205 run filled a 50 GB disk at **76/205 questions**, then
  OOM-thrashed (`jupyter-nbconvert` ballooning) until sshd was unreachable; it also ran ~30 h
  because a single VM only does ~4 capsules at a time. Recovered via hard-reset, but the VM
  model is fragile and serial.
- **Harness pain (Aviary).** The ReAct *text-parsing* path is what made DeepSeek leak
  `<｜｜DSML｜｜>` tool markup, plus general 3.12/asyncio/Docker friction.

**Decision:** re-platform onto **Modal** (serverless containers, parallel) + **OpenCode**
(open-source, model-agnostic agent harness), model **DeepSeek V4 Flash via OpenRouter**.

---

## 1. Where this sits in the three-layer model

Mapping onto the design doc §1:

- **Layer 1 (topology/orchestration).** The design doc named "Python Claude Agent SDK or raw
  Anthropic API." **Superseded:** the harness is now **OpenCode**, driven headless. Rationale
  below (§3). Topology (N≥2 chains, handoff, context-bus) is **not yet built on this rig** —
  today it does single-agent (homo N=1) only. How topology maps onto OpenCode is **open** (§9).
- **Layer 2 (benchmark + exec env).** Still BixBench data + grader, but the exec env moved from
  the arm64 Docker image to a **rebuilt x86 conda image on Modal** (§4). The grader is untouched.
- **Layer 3 (Claude Code plugin).** Still later. Note: the "plugin" packaging idea is now more
  naturally an **OpenCode MCP server** (§3), not a Claude Code plugin.

**Grading seam preserved (the "gift", design doc §7).** The grader reads only the per-question
`.json` (`problem_id`, `agent_answer` wrapped in `<answer>…</answer>`, `ideal_answer`,
`question_format`, `nb`, mcq fields). Any harness is gradable if it emits that file. This is
what made swapping Aviary → OpenCode tractable at all. **Protect it.**

---

## 2. Clean re-platform (baseline reset)

- [x] **Deleted the GCP 76-question baseline; runs are NOT required to be comparable to it.**
  The user chose a clean re-platform over preserving comparability.
- [x] **Not comparable to the paper either.** Different harness (OpenCode vs Aviary) *and*
  different agent working style (§3), so absolute numbers won't line up with published BixBench.
  This is an accepted **limitation**, stated explicitly. The new rig re-establishes its own
  anchor. (Tension with design-doc §5 "change one axis" — consciously overridden here: this is a
  substrate reset, after which the one-axis discipline resumes.)

---

## 3. Harness = OpenCode (headless)

- [x] **OpenCode is the agent loop**, invoked headless: `opencode run --auto -m <model> "<task>"`.
  - **Model-agnostic** — natively supports OpenRouter, so **DeepSeek V4 Flash needs no proxy**.
    This is the key advantage over *Claude Code* (Anthropic-native; would need a LiteLLM/
    claude-code-router proxy to drive DeepSeek). Choosing OpenCode is what makes DeepSeek easy.
  - **`--auto` is REQUIRED** — headless mode won't auto-approve tool use (bash/edit/write)
    otherwise, and the agent can't execute any code.
  - **First-ever run cold-inits** (fetches the models.dev catalog) and can look like a multi-minute
    hang; it's fast once warm.
  - **Pin `small_model`** in `opencode.json` to the same DeepSeek model — OpenCode uses a separate
    "small model" for session titles and otherwise hits `google/gemini-3.5-flash` (which errors).
  - **Provider routing** `require_parameters: true` to dodge DeepSeek's "No endpoints found"
    (same class of fix as the Aviary provider-pin).
- [x] **Model = `openrouter/deepseek/deepseek-v4-flash`.** Cheapest (~$0.03/q), newest, native on
  OpenCode, uses the existing OpenRouter key. (Note: the model is a one-line config knob if we
  later want Claude/Qwen for a comparison.)
- **"Plugin" framing:** in OpenCode, custom tools = an **MCP server** + `opencode.json`. There's no
  heavyweight plugin needed. This is also the natural home for the eventual context-bus (design
  doc §8) if/when topology work resumes on this rig.

---

## 4. Notebook capture — Option B (agent keeps a real notebook)

The decision that took the most reasoning. Three options were on the table:

| Option | Build effort | Robustness | Notebook realism | Effect on **score** |
|---|---|---|---|---|
| A. native tools + reconstruct notebook from session | High | Fragile | Synthetic | **None** |
| **B. agent maintains a real `notebook.ipynb`** ✅ | Low | Robust | Real | **None** |
| C. native tools + throwaway stub nb | Lowest | Robust | Fake | **None** |

- [x] **Chose B.** The agent uses OpenCode's **native** file/bash tools but is instructed (in the
  AGENTS.md system prompt) to build and run its analysis in `/workspace/notebook.ipynb`; we capture
  that file as-is for the `nb` field. No session-reconstruction code.
- **Why the choice is a wash for results (the crux):** BixBench's score is driven **only by the
  final `<answer>`** (LLM judge for open, exact-match for MCQ). The **notebook is metadata** — it
  feeds `notebook_stats`, not the correctness grade. So notebook realism cannot move the score;
  the decision is purely about engineering robustness, and B is simplest + gives a real artifact.
- **The one indirect score risk:** forcing a notebook workflow *could* make DeepSeek-on-OpenCode
  marginally better or worse than its native bash style. Direction unknown; **measure at the
  smoke, don't pre-optimize.**
- **Score-critical fidelity risk = answer capture, not the notebook.** With no `submit_answer`
  tool, the agent must end its final message with `<answer>…</answer>`. Mitigation: keep the
  `SUBMIT_ANSWER_OPEN` XML instruction verbatim; strip ANSI from captured output; take the LAST
  `<answer>`; leave empty (→ graded `no_answer`) rather than dumping a garbage stdout tail.
- [x] **Mode = `open` for all questions** (matches the prior config). Sidesteps MCQ letter-alignment
  and matches how the baseline was run. Grading still picks open vs mcq per-question via the
  dataset `eval_mode`.

---

## 5. Modal specifics

- [x] **Modal is x86-64 only** (docs: image must be `linux/amd64`). The
  `futurehouse/bixbench:aviary-notebook-env` image is **arm64-only** → cannot run on Modal.
- [x] **Rebuild the exec env on x86 from a conda spec.** The arm64 image is a **conda** env
  (Python 3.12 + R 4.3.3 + bioconductor, 843 pkgs). We captured `conda env export --from-history`
  (~70 explicitly-requested pkgs) and rebuild via `modal.Image.micromamba().micromamba_install(...)`
  with channels **conda-forge + bioconda**, letting conda re-solve for linux-64. The full-pin
  export (`environment.yml`) is kept as reference; the from-history list (`environment.from-history.yml`)
  is what `image.py` actually installs. **The x86 solve succeeded** with no conflicts (the main
  build risk).
- [x] **One Modal function per capsule; the container IS the sandbox** — no Docker-in-Docker
  (which Modal forbids). `.map()` over the question set → **parallel**, so wall-clock collapses
  (see §7).
- [x] **Results → a Modal Volume** (`bixbench-results`), pulled locally for grading. Capsule data
  downloads from HF inside each container (ephemeral `/tmp`).
- [x] **Run detached** (`modal run --detach`) — a non-detached run dies if the local client's
  network blips; detach keeps it server-side. Poll the Volume for results.
- **Build gotchas (all fixed, recorded so they don't recur):**
  1. micromamba's base-env python has **no `pip`** → install python deps via `micromamba_install`,
     not `.pip_install`. (Also add `pip` explicitly for the agent's runtime use.)
  2. conda package is **`huggingface_hub`** (underscore), not `huggingface-hub`.
  3. In-container, `app.py` runs from `/root` but sibling modules mount at `/root/app` →
     `sys.path.insert(0, "/root/app")` before importing them.
- **Prereqs (user, one-time, interactive — can't be done headless):** `modal setup` (auth) +
  `modal secret create openrouter OPENROUTER_API_KEY=…`. **Both done.** After that the rig is
  self-service via the stored token.

---

## 6. Replicas & aggregation (what BixBench actually intends)

- BixBench **does** intend replicas: `generate_trajectories.py --replica_id` writes
  `{qid}_replica_{id}.json`, and `postprocessing.py` has a `MajorityVoteConfig`.
- **Majority vote is MCQ-only** (`run_majority_vote` filters `question_format == "mcq"`) and sweeps
  k to produce the accuracy-vs-#votes curve. Config default is **`k_value: 10`** (not the "k=5" the
  design-doc §5 states — that line should be treated as approximate).
- **We run `open` mode**, so majority vote doesn't apply. Replicas here serve the design-doc §5
  **variance** goal: run each capsule k times, report **mean ± std**.
- [ ] **Replica support not yet wired into the Modal `app.py`.** Small change (loop k with a
  `replica_id` suffix; all parallel on Modal). Decision: **confirm one clean single run first**,
  then add replicas — don't multiply an unvalidated run.

---

## 7. Cost & wall-clock (Modal kills the 30 h)

- **The 30 h was a GCP single-VM artifact, not the task.** Modal `.map()` runs many capsules
  concurrently → full 205 ≈ per-capsule-time × a few waves ≈ **~1–3 h wall-clock** (depends on the
  account concurrency cap, which I can raise).
- **Per capsule:** currently bounded by the 30-min timeout (§8); the smoke gives the real average.
- **Cost estimate:** ~$6 OpenRouter (205 × ~$0.03) + roughly $10–30 Modal compute (4 CPU / 32 GB per
  container). k replicas multiply both. Exact figures come from the smoke.
- [x] **Log cost + latency per run** (design-doc §5 — first-class results).

---

## 8. Timeout / failure detection (current blunt bound → planned watchdog)

- **Current:** a single wall-clock `timeout` (1800 s/capsule; Modal function 3600 s backstop). On
  timeout we capture partial output. **Blunt:** it can't tell "stuck in a loop" from "slow but
  working," so it can kill productive work (false positive).
- [ ] **Planned better design (build before big runs):**
  - **No-progress watchdog (primary):** kill on *inactivity* (no new OpenCode tool event / no
    `notebook.ipynb` growth for ~5 min), not on elapsed time. A working run is never killed.
  - **Step/turn budget** (à la Aviary `max_steps ≈ 40`) instead of seconds.
  - **Loop/repetition detection** (same action failing 3× → kill; the GCP logs showed this).
  - **Per-cell timeout** separate from the whole-capsule timeout (kill one hung cell, let the agent
    recover).
  - **Cost cap** per capsule (thrashing burns far above median tokens).
  - Keep a **generous absolute ceiling** as a last-resort backstop.
- **Sequencing:** measure real durations at the smoke first, then set thresholds from data.

---

## 9. Open decisions / next steps

- [x] **Confirmed a clean single-capsule run end-to-end on Modal (2026-07-06, `diag1`).** DeepSeek+
  OpenCode completed `bix-1-q1`: 8 notebook cells with outputs, emitted `<answer>0.0009</answer>`,
  `timed_out: False`, and `grade_study` scored it (str_verifier, 0.0009 vs ideal 0.0002 → wrong —
  a model-quality result, matches the prior DeepSeek-pinned ~0.0009 on this Q; not a rig bug).
  Earlier empty answers (smoke #1) were pre-hardening answer-extraction + run variance, not systemic.
  **Launch is now via `spawn` (survives client disconnect); `.map()` under a local entrypoint did not.**
- [x] **First full 205-question run (2026-07-06, `full205-deepseek-v1`).** Skipped the small run and
  went straight to full (user call). Results: **35.1% accuracy (72/205)** — str 29.5% (18/61),
  range 36.1% (22/61), llm 38.6% (32/83). **~42 min wall-clock** (all 205 ran concurrently on Modal —
  no throttle), **~$7.66 OpenRouter** (~$0.037/capsule). **90% answer rate** (185/205 emitted
  `<answer>`; 16 timed out). Credible anchor — near the paper's frontier-model range for a cheap model.
  Caveat: **71/205 produced zero notebook cells** (agent did bash-only analysis, ignored the
  keep-a-notebook instruction) — harmless for scoring (nb is metadata) but the real-notebook rate is low.
- [ ] **Wire replica support** into `app.py` (§6) once a single run is clean.
- [ ] **Build the no-progress watchdog** (§8) before any full/large run.
- [ ] **Check/raise Modal concurrency cap** so 205 doesn't serialize into many waves.
- [x] **Context-bus decision (RESOLVED 2026-07-07): file-based board, no MCP server.** The shared
  store behind P2/P3 and T7 is a plain directory (`board.py`: gists / broadcast log / constraints /
  task queue). Delivery is parse-and-inject: agents END their message with a `<gist>` block the
  supervisor extracts (same trick as the proven `<handoff>`), and board reads are a bounded
  `digest()` pasted into the next prompt — depends on neither tool-calling nor file-convention
  compliance, both weak points of the pinned DeepSeek. **Escalation trigger:** if smoke-log greps
  show T7 peers failing to use the board (no mid-run reads, mangled/missing gists), add a thin MCP
  server exposing the same `board.py` API (`read_board`/`post_gist`/`post_task`) and use it
  UNIFORMLY across board cells so delivery mechanism doesn't confound the protocol axis.
- [ ] **Decide k** (variance replicas) for the eventual real run.

---

## 10. File map (`modal_app/`)

- `image.py` — Modal x86 image (micromamba conda stack from the from-history spec + OpenCode CLI).
- `environment.yml` / `environment.from-history.yml` — conda specs captured off the arm64 image.
- `opencode.json` — provider/model config (DeepSeek via OpenRouter, small_model pinned, provider routing).
- `opencode_multiagent.json` — topology config: same solver, **plus** the two fixed multi-agent
  components as OpenCode agents — `aggregator` (primary, no tools) and `critic` (primary, read-only).
  Used by every topology cell; `--agent` selects the role. Confirmed registered via `opencode agent list`.
- `prompts.py` — fhda prompts copied + adapted for OpenCode; **plus** topology prompt builders
  (chain-worker `<handoff>`, aggregator task, provenance-critic task, revise task).
- `harness.py` — core: resolve capsule → stage workdir + AGENTS.md → run OpenCode → capture `<answer>` → read nb → emit json. `_run_opencode` now takes `agent=` (→ `--agent`).
- `topologies.py` — **topology × protocol orchestration** (§13): composes multiple `opencode run`
  calls over a shared workspace into T0/T1/T1c/T2/T3/T5/T6/T7 cells (+ the explicit protocol
  axis with validity checks), all emitting the same gradable json.
- `board.py` — **the file-based context bus** (§9 resolution): gists (pending/verified/rejected),
  broadcast log, dead-end constraints, and the T7 task queue (supervisor-only atomic claims);
  bounded `digest()` for prompt injection; counters for metadata.
- `TOPOLOGY_SPEC.md` — **as-built implementation spec**: the exact stage sequence, per-stage
  agent, and what crosses each edge for every cell (built + deferred). The implementation contract.
- `emit_trajectory.py` — grading-schema `.json` writer + notebook_stats.
- `app.py` — Modal orchestration (function per capsule, `.map()` over a subset, Volume, secret). `run_one`/`main` take `--topology` + knobs (`--chain-n`/`--loop-r`/`--parallel-k`/`--aggregate`).
- `run_local.py` — local driver (no Modal) for smoke tests; same `--topology` knobs.
- `DECISIONS.md` — this file.

## 12. Baseline config + the subagent effect (CORRECTED with k=3, 2026-07-07)

**Baseline config = single-agent (homo N=1): OpenCode headless, DeepSeek V4 Flash, subagents OFF,
no-progress watchdog (10-min stall / 45-min ceiling), notebook glob-capture.** Runs browsable via
`modal_app/index_run.py`. This is the anchor for the topology study (design doc §13).

**⚠️ CORRECTION — the earlier "+7.7 pp, subagents actively hurt" claim was NOISE, refuted by replicates.**
It came from a single ON vs single OFF run (32.8 vs 40.5). Replicating each config k=3 (GLM-judged):

| config | r1 | r2 | r3 | mean ± sd |
|---|---|---|---|---|
| OFF (single) | 40.5% | 37.1% | 31.2% | **36.3% ± 3.8** |
| ON (subagents) | 32.8% | 37.1% | 31.8% | **33.9% ± 2.4** |

- **Run-to-run noise is large**: the OFF config alone swings 31→40% across *identical* runs (±3.8 pt).
- **Subagent effect = mean gap +2.4 pt**, but SE of the difference ≈ 2.6 pt → **~0.9 SE, NOT significant**
  at k=3. So subagents make **no statistically meaningful accuracy difference**; there's at most a tiny,
  non-significant lean toward single-agent.
- The within-run delegated-vs-not gap also shrank across replicates (r1 25% vs 36% → r2 35% vs 38%),
  consistent with noise. The r1 gap was a lucky-high OFF draw vs a low ON draw.
- **Mechanism still real but rare**: Explore returns a *summary* of the data files to the primary (child
  session), which occasionally sends it to the wrong data (e.g. r1 `bix-4-q3`: 51207 vs correct 19808) —
  handoff-drift. But it's rare, not a systematic penalty.
- **Cost**: subagents do strictly MORE LLM work (primary + subagent), but the subagent runs in a CHILD
  session whose token/`step_finish` events are NOT in our `--format json` capture (verified), so our
  token instrumentation is **primary-only** and UNDERCOUNTS subagent runs. So we can't quantify the token
  overhead from captured data (would need `opencode stats`/session export, or OpenRouter management-key
  activity). For the OFF baseline this is moot (no subagents) — its ~$0.033/q, ~728k tok/q is complete.
- **Decision unchanged (keep subagents OFF)** but for the right reason: **no accuracy upside + extra
  (unmeasured) compute + occasional wrong-data harm**, NOT a "+8 pt win." Lesson: single-run deltas on
  BixBench are meaningless — the noise floor is ~±4 pt; always replicate (design doc §5).

**Methodology takeaway now proven on our own data:** k=1 comparisons here are noise. Report mean ± sd
over k≥3; a delta must clear ~±4 pt (per config) to be believed.

## 11. Grading judge (LOCKED: GLM 5.2)

- Grading uses **BixBench's own `bixbench.graders.OpenEndedGrader`** (str/range/llm verifiers), eval_mode
  per-question from the dataset — via our thin `grade_study.py` (we skip postprocessing.py's MCQ vote/plots).
- [x] **Judge LOCKED = `openrouter/z-ai/glm-5.2`.** Must stay fixed across all runs; recorded in each README.
  Solver stays DeepSeek → judge family ≠ solver family → no self-bias.
- **How we got here (4-judge panel on the stock run, 2026-07-06):** graded with Qwen3-235B, Haiku 4.5,
  Sonnet 5, GLM 5.2. Results: Qwen **35.1%**, Haiku **30.7%**, Sonnet **31.7%**, GLM **31.7%**. The three
  "serious" judges (Haiku/Sonnet/GLM) **agree 97.1%** and cluster at 30–32%; **Qwen was the lone lenient
  outlier** (it accepted ~2×-off values). GLM is **indistinguishable from Sonnet** (97.1% agreement,
  identical 65/205) at **~9× lower cost** ($0.11 vs ~$1 per full-205 grade) → chose GLM.
- **Aggregation checked and rejected:** majority vote of all 4 lands at 29.8–33.2% — right on the single-judge
  number, and 90.2% of questions (185/205) get identical grades across all four. So multi-judge aggregation
  doesn't move the result; a single fixed judge suffices. (Reserve a majority-vote panel only for a final
  headline number, if ever.) The residual ~±4% band lives in ~20 ambiguous numeric-tolerance questions —
  a BixBench grading limitation (undefined tolerance), not judge intelligence: even Sonnet mis-called some
  (`7.66e-54`≈`7.70e-54`, `-0.075` inside `(-0.064,-0.084)`). Per-judge grades kept as
  `grades_{qwen,haiku,sonnet5,glm52}.csv`.

## 13. Topology × Protocol orchestration layer (2026-07-07)

First implementation of the two-axis study on this rig (design-doc grid; implementation-reference doc).
Built the cells that need **no MCP context-bus** ("runnable now"); deferred the ones that do.

**What was built (`topologies.py` + `opencode_multiagent.json`):**

| cell | topology | protocol | how it runs |
|---|---|---|---|
| **T0** single | 1 agent | — | `t0_single` (== baseline solver; `--aggregate` = matched-compute anchor) |
| **T1** chain | N refiners in sequence | P1 structured-summary + notebook-ON | `t1_chain --chain-n N`; each worker sees prior `<handoff>` + shared notebook, fresh session |
| **T1c** loop | generator↔critic | P1 gen↔eval | `t1c_loop --loop-r R`; fixed provenance `critic`, stops on `all_clear`, else revise |
| **T2** parallel | k isolated solvers | P0 isolated (ensemble) | `t2_parallel --parallel-k K` → fixed `aggregator` marginalizes |
| **T2** coop-k | k solvers + 1 share point | P2 / P3raw / P3v | `--topology parallel --protocol p2\|p3raw\|p3v`: two-pass — solve → post gists (p3v: critic-gated) → refine with digest → aggregate |
| **T3** star | orchestrator → k isolated workers | P0 / P1 / P2 / P3raw / P3v | `t3_star --star-k K --protocol …`; fixed read-only `orchestrator` decomposes (same policy every column); p2/p3 add a hub-relayed second pass; merge = fixed aggregator |
| **T5** MoA | n proposers × L layers | P2 (native) / P3raw / P3v | `t5_moa --moa-n N --moa-layers L`; layer ≥2 sees prior layer (answers or gated digest); proposers keep notebooks across layers; homogeneous ⇒ Self-MoA |
| **T6** debate | m agents, R rounds all-to-all | P2 iterated (only column) | `t6_debate --debate-m M --debate-r R`; answers-only, anonymous, no confidence (conformity defense); early-stop on unanimity |
| **T7** DeLM | task queue + verified board | P3v + queue (only column) | `t7_delm --delm-k K --delm-max-turns T`; supervisor claims tasks (atomic rename), peers post gists, fixed critic gates, rejected → dead-end constraints; answer = aggregator over VERIFIED board |

**Global invariants honored (implementation-reference doc):**
- [x] **ONE fixed aggregator** = the `aggregator` agent (no tools), run in a **clean workdir** (no data,
  no AGENTS.md) so capsule context can't contaminate it — same prompt every cell. Mandatory for
  multi-candidate cells (T2; later T5/T6), optional finalizer elsewhere (`aggregate=True`).
- [x] **ONE fixed provenance critic** = the `critic` agent (read-only), the SAME component used in T1c
  and (later) T7 P3-verified — built once, in `opencode_multiagent.json`.
- [x] **Communication unit is a COMPACT `<handoff>`** (capped `CU_MAX_CHARS=4000`), injected via prompt
  into a *fresh* session — so a chain stays P1-structured-summary and does NOT silently become a
  full-transcript handoff. Workers share the notebook (files on disk), not the session transcript.
- [x] **Rounds/length are explicit knobs** (`chain_n`, `loop_r`, `parallel_k`), never floating.
- [x] **Per-stage token usage recorded** in metadata (`stages[]` + summed) for compute matching/reporting.
- [x] **Grading seam protected** — every cell emits the identical trajectory json; grader untouched.

**Design choices worth not reversing:**
- **No hard token-budget cap yet** (matched-compute = tune knobs + report per-stage usage). A true
  per-capsule budget ceiling is future work (same status as §8's watchdog notes).
- **T0 default path stays `run_capsule` + `opencode.json`** (bit-for-bit baseline). Topology cells use
  `opencode_multiagent.json`. `--aggregate` on T0 switches to the `topologies.py` anchor variant.
- **BixBench has no hard verifier** → the T1c/T7 critic is a *provenance* checker (claim ⇐ executed
  cell output), NOT a correctness oracle. State this as the study's biggest divergence from
  Self-Refine/DeLM's home turf. If the verified column still doesn't beat raw, that's a real finding.
- Validated cost-free: Python imports + prompt builders + JSON parse + `opencode agent list` shows
  `aggregator (primary)` and `critic (primary)` registered. **End-to-end paid smoke NOT yet run**
  (OpenRouter budget tight) — first real validation should be a tiny run on ~2 capsules per cell.

**Concurrent-cell additions (2026-07-07, second pass — the full grid):**
- **Protocol is now an explicit axis**: `run_topology(..., protocol=…)` validated against
  `PROTOCOL_VALIDITY` (the study's validity map — degenerate pairs raise); every trajectory carries
  `protocol_axis` (`single|p0|p1|p2|p3raw|p3v`) for analysis pivots. Native default per topology
  when unset (`PROTOCOL_DEFAULT`).
- **The board** (`board.py`, §9 resolution) carries P2/P3: compact `<gist>` (2000 chars,
  FINDING/EVIDENCE/CAVEAT, no confidence) parsed from stdout by the supervisor; bounded `digest()`
  (3000 chars) injected into the next round's prompt; p3v gate = the SAME fixed critic run in the
  posting peer's workdir (`_run_gate`), rejected findings become dead-end constraints. Sharing is
  at round barriers; T7 async is scheduler-simulated (stated limitation).
- **A fourth fixed role**: `orchestrator` (read-only decomposer, `<subtasks>` output) — one
  decomposition policy shared by T3 and T7's queue seeding, identical across protocol columns.
- **Modal tier `run_one_topo`** (solo, 48GB first guess, 7200s): all multi-solver cells route
  there (they can't pack, and their rounds outlive the 3600s tiers). Calibrate memory from smoke
  `peak_rss_mb` before any grid run.
- **T6 note:** answers-only + anonymous + "agreement is not evidence" IS the defensive
  summarize-then-revise variant — there is deliberately no knob for raw-transcript debate.

**⚠️ Evaluation discipline (from §12): the noise floor is ~±4 pt — every grid cell must
be run k≥3 and reported mean ± sd; a single-run delta between cells is meaningless.**

**How to run (examples):**
```
# local smoke (needs .env sourced, Colima notebook env):
uv run python modal_app/run_local.py --question_ids bix-1-q1 --topology chain --chain_n 3 --run_id t1-smoke
uv run python modal_app/run_local.py --question_ids bix-1-q1 --topology star --star_k 3 --protocol p3v --run_id t3p3v-smoke
uv run python modal_app/run_local.py --question_ids bix-1-q1 --topology moa --moa_n 3 --moa_layers 2 --run_id t5-smoke
uv run python modal_app/run_local.py --question_ids bix-1-q1 --topology delm --delm_k 3 --delm_max_turns 4 --run_id t7-smoke
# Modal (spawns server-side, survives disconnect; multi-solver cells auto-route to run_one_topo):
modal run modal_app/app.py --question-ids "bix-1-q1,bix-1-q2" --topology debate --debate-m 3 --debate-r 2 --parallel-workers 3 --run-id t6-smoke
```

**Recommended grid-run order (post-smoke, separate costed decision):** (1) structure sweep at
fixed P2 — T2/T3/T5/T6×P2 (only protocol valid on four structures, cheapest sharing: no critic);
(2) protocol sweep at fixed structure (T2 or T3): P0→P2→P3raw→P3v; (3) T7 last (frontier point).

**First paid smoke (T0–T2, 2026-07-07, `smoke-t0/t1/t1c/t2`, 2 q on bix-1).** Confirmed the
mechanisms on real capsules: baseline reproduces `diag1` (0.0009), the critic early-stops on
`all_clear`, and the aggregator synthesizes one answer from k candidates. Accuracy 0/7 is NOT a
signal (n=2, bix-1 is baseline-hard, both q use `str_verifier` = near-exact match on tiny p-values).
**⚠️ GOTCHA:** the smoke first sat at 0/8 because it was launched with plain `modal run` — without
`--detach` the ephemeral app stops the instant the entrypoint returns, cancelling the spawned calls
(0 tasks, nothing commits). **Always `modal run --detach`.**

**Answer-capture robustness fix (2026-07-07).** The smoke surfaced `no_answer` in the two cells
that read their answer from a single terminal stage. `_solve` returns `""` when a call omits the
`<answer>` tag; the multi-candidate cells (T2/T3/T5/T6/T7) already defend (per-agent carry-forward
`r.answer or prev` + aggregator falls back to first candidate), but T1 and T1c did not. Fixed:
(1) **T1 chain** — every worker now emits a current-best `<answer>` (NOT injected downstream — the
`<handoff>` is still the only thing crossing the edge; it's a pure capture fallback), and capture
carries forward the last non-empty across workers so a dropped final tag falls back to an earlier
worker. (2) **T1c loop** — never early-stop on `all_clear` while `answer` is still empty (an empty
generator now forces one revise, which is prompted to emit `<answer>`). Both record
`answer_recovered` in metadata. T0 single stays irreducible (one stage → empty is the accepted
baseline floor; §4 chose empty-over-garbage). Validated cost-free (stubbed control-flow: last-worker-
empty → recovers earlier answer; generator-empty+all_clear → forces revise; normal cases unchanged).

*Status (2026-07-07): BASELINE = single-agent (subagents OFF + watchdog + notebook-glob), ~36.3% ± 3.8
(GLM-judged, k=3; §12 — the old "+7.7 pp subagent win" was refuted as noise). Judge locked = GLM 5.2.
**Topology×protocol layer COMPLETE (§13)** — T0/T1/T1c/T2/T3/T5/T6/T7 + the P0–P3v protocol axis on
OpenCode + the file-based board (§9 resolved). T0–T2 paid-smoked + answer-capture fix landed; T3/T5/T6/T7
paid smoke still pending. Next: tiny paid smoke of the new cells → k≥3 grid runs (order above).*
