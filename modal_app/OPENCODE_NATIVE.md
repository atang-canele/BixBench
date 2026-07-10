# OpenCode-Native Migration Reference

Design reference for migrating the BixBench topology×protocol rig (currently
Python-orchestrated `opencode run` subprocesses in `modal_app/`) onto OpenCode's
**native** agent / task-tool / plugin mechanisms.

Current state (baseline for this doc):
- `harness.py` shells out to `opencode run --auto --format json -m <model> [--agent <name>] <task>`.
- `topologies.py` implements T0/T1/T1c/T2/T3/T5/T6/T7 by making **multiple** `opencode run`
  calls and shuttling context through a filesystem board (`board.py`) + compact handoff text.
- OpenCode's native `task` (subagent) tool is **disabled** (`opencode.json: "tools":{"task":false}`).
- Agents `build`/`aggregator`/`orchestrator`/`critic` are defined in `opencode_multiagent.json`
  with custom prompts; the system prompt is injected via `AGENTS.md` in each workdir.

All doc URLs cited were verified against opencode.ai/docs and the sst/opencode repo.

---

## Part 1 — How OpenCode works natively

### 1.1 Agents: primary vs subagent

Docs: https://opencode.ai/docs/agents/

OpenCode has two agent **modes**:

- **primary** — the assistant you drive directly (`opencode run --agent <name>` selects one;
  in the TUI you Tab between them). Built-ins: `build` (full tool access), `plan` (restricted).
- **subagent** — a specialized assistant a primary agent delegates to via the **`task` tool**,
  or that a user @-mentions (`@review look at this`). Built-ins: `general`, `explore`, `scout`.
- `mode: "all"` — usable as either.

An agent is defined **either** in `opencode.json` under `agent`, **or** as a markdown file in
`.opencode/agents/<name>.md` (project) or `~/.config/opencode/agents/<name>.md` (global). The
markdown filename becomes the agent name.

JSON form (from the agents docs):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "agent": {
    "build": {
      "mode": "primary",
      "model": "anthropic/claude-sonnet-4-20250514",
      "prompt": "{file:./prompts/build.txt}",
      "permission": { "edit": "allow", "bash": "allow" }
    },
    "code-reviewer": {
      "description": "Reviews code for best practices and potential issues",
      "mode": "subagent",
      "model": "anthropic/claude-sonnet-4-20250514",
      "prompt": "You are a code reviewer. Focus on security, performance, and maintainability.",
      "permission": { "edit": "deny" }
    }
  }
}
```

Markdown form (`.opencode/agents/review.md`):

```markdown
---
description: Reviews code for quality and best practices
mode: subagent
model: anthropic/claude-sonnet-4-20250514
temperature: 0.1
permission:
  edit: deny
  bash: deny
---
You are in code review mode. Focus on:
- Code quality and best practices
- Potential bugs and edge cases
Provide constructive feedback without making direct changes.
```

**Agent config fields** (agents docs): `mode` (`primary|subagent|all`), `model`
(`provider/model-id`), `prompt` (inline or `{file:...}`), `temperature`, `top_p`,
`permission` (per-tool `allow|ask|deny`, glob-matchable), `tools` (per-tool `true|false`
enable map), `description` (required — the model reads it to decide when to delegate),
`disable`, `steps` (max agentic iterations), `hidden` (hide from @ menu), `color`.

### 1.2 The `task` tool and delegation

Docs: https://opencode.ai/docs/agents/ (Subagents section)

- A primary agent spawns a subagent by calling the built-in **`task`** tool. The subagent
  runs in an **isolated child session** (separate conversation history + its own tool
  permissions). This is the key native primitive we want to exploit.
- Delegation is **automatic**: the model decides to call `task` based on each subagent's
  `description`. It can also be user-driven via `@mention`.
- **Result return:** the subagent's final output is returned to the parent as the `task`
  tool's result and lands back in the parent's context (the parent then summarizes). This
  is a **blocking call/return** from the parent's perspective — the parent issues `task`,
  waits, and continues with the result. (Sessions are navigable in the TUI via
  `session_child_first`/`session_child_cycle`/`session_parent` keybinds — confirming the
  parent↔child session tree.)
- **Which subagents a primary may call** is gated by `permission.task`, a glob map evaluated
  in order (last match wins). `deny` removes that subagent from the `task` tool description
  entirely, so the model won't attempt it:

```json
{
  "agent": {
    "orchestrator": {
      "mode": "primary",
      "permission": {
        "task": {
          "*": "deny",
          "worker-*": "allow",
          "critic": "ask"
        }
      }
    }
  }
}
```

**Known limitation for our design:** the docs do **not** guarantee subagent nesting
(a subagent spawning its own subagents), and they do **not** expose a native "run k
subagents in parallel and barrier-sync them" primitive — the parent model decides
sequencing. Parallelism, round barriers, and cross-worker context routing are model-mediated,
not orchestrator-guaranteed. This matters for T2/T5/T6/T7 (below).

### 1.3 Plugins and hooks

Docs: https://opencode.ai/docs/plugins/

**Loading.** Plugins are JS/TS modules auto-loaded at startup from `.opencode/plugin/`
(project) or `~/.config/opencode/plugin/` (global), or named as npm packages in
`opencode.json`'s `"plugin": [...]` (installed with Bun into `~/.cache/opencode/node_modules/`).
Load order: global config → project config → global plugin dir → project plugin dir.
Dependencies go in `.opencode/package.json` (bun install runs at startup).

**Shape.** A plugin is an async function receiving a context object and returning a hooks object:

```typescript
import type { Plugin } from "@opencode-ai/plugin"

export const MyPlugin: Plugin = async ({ project, client, $, directory, worktree }) => {
  return {
    // hook implementations
  }
}
```

Context fields: `client` (OpenCode SDK client — can create sessions / send prompts, see §1.4),
`project` (project info), `directory` (cwd), `worktree` (git worktree path), `$` (Bun shell).

**Hooks** (from the plugins docs + the community plugin guides):

- `"tool.execute.before": async (input, output) => {}` — `input = { tool, sessionID, callID }`,
  `output = { args }`. Mutate `output.args` to rewrite a tool call, or `throw` to block it:
  ```javascript
  "tool.execute.before": async (input, output) => {
    if (input.tool === "read" && output.args.filePath.includes(".env"))
      throw new Error("Do not read .env files")
  }
  ```
- `"tool.execute.after": async (input, output) => {}` — inspect/adjust results after a tool runs.
- `"chat.message": async ({}, { message }) => {}` — fires on each chat message; inspect/log
  message content.
- `"chat.params": async ({ model, provider, message }, output) => {}` — mutate LLM params
  per call: `output.temperature = 0.5`, `output.topP`, `output.options.custom = "value"`.
- `event: async ({ event }) => {}` — catch-all. `event.type` ∈ `session.created`,
  `session.idle`, `session.updated`, `session.compacted`, `session.deleted`, `session.error`,
  `file.edited`, `command.executed`, `permission.asked`, `permission.replied`,
  `lsp.client.diagnostics`, `server.connected`, `message.updated`, `message.part.updated`, …
- `"experimental.chat.system.transform": async (input, output) => {}` — rewrite the system
  prompt programmatically.
- `"experimental.session.compacting": async (input, output) => {}` — inject/replace context at
  compaction: `output.context.push("## Custom Context…")` or `output.prompt = "…"`.
- `"shell.env": async (input, output) => { output.env.KEY = "…" }` — inject env into shells.

**Custom tools** can be registered from a plugin (or as standalone files):

```typescript
import { type Plugin, tool } from "@opencode-ai/plugin"

export const CustomToolsPlugin: Plugin = async (ctx) => ({
  tool: {
    board_post: tool({
      description: "Post a finding to the shared board",
      args: { text: tool.schema.string() },
      async execute(args, context) {
        // context.directory, context.sessionID available
        return `posted: ${args.text}`
      },
    }),
  },
})
```

### 1.4 SDK / server (programmatic driving)

Docs: https://opencode.ai/docs/sdk/

The same `client` handed to plugins is the OpenCode SDK against a running server. Relevant methods:

- `client.session.create({ body })` → `Session`
- `client.session.prompt({ path: { id }, body: { model, parts: [{ type:"text", text }] } })`
  → returns the `AssistantMessage`
- `client.session.messages({ path: { id } })` → message array
- `client.session.children({ path: { id } })` → child (subagent) sessions

```javascript
const result = await client.session.prompt({
  path: { id: session.id },
  body: {
    model: { providerID: "anthropic", modelID: "claude-sonnet-4-20250514" },
    parts: [{ type: "text", text: "Hello!" }],
  },
})
```

This is the escape hatch: a plugin (or an external Node driver via `opencode serve` +
`--attach`) can build orchestration **inside** OpenCode's process instead of via Python
subprocesses — but it is JS, not Python, and still doesn't give free-running async peers.

### 1.5 Config schema (what you can customize without touching source)

Docs: https://opencode.ai/docs/config/

Top-level keys: `model`, `small_model`, `default_agent`, `agent` (§1.1), `tools`
(per-tool `true|false|"ask"`), `permission` (per-tool `allow|ask|deny`, glob-matchable,
e.g. `"bash": { "*": "allow", "rm -rf *": "deny" }`), `provider` (apiKey/timeout/options),
`mcp` (local `stdio` or `remote` servers — §1.6), `instructions` (extra rule files, glob),
`plugin` (npm plugin list), `command` (named prompt templates), `compaction`, `experimental`
(incl. `policies`). Variable substitution: `{env:NAME}`, `{file:path}`. Config **merges**
across locations (remote → global → custom path → project → managed).

### 1.6 Custom tools / MCP

Docs: https://opencode.ai/docs/config/ (mcp), https://opencode.ai/docs/plugins/ (custom tools)

Two ways to add tools: (a) a **plugin** `tool: { … }` map (§1.3), (b) an **MCP** server:

```json
{
  "mcp": {
    "board": { "type": "stdio", "command": "node", "args": ["./board-mcp.js"] },
    "jira":  { "type": "remote", "url": "https://jira.example.com/mcp", "enabled": true }
  }
}
```

`board.py`'s docstring already anticipates this: its `post/digest/claim_open/...` API is
"the exact tool surface a future MCP server would expose." An MCP board is the native way to
give a *running* agent live read/write board access (vs. our current prompt-injection digest).

### 1.7 Headless / automation CLI

Docs: https://opencode.ai/docs/cli/

`opencode run [message..]` flags relevant to our rig:
`-m/--model provider/model`, `--agent <name>`, `--format default|json` (JSONL events on stdout),
`--auto` (auto-approve non-denied permissions — required headless), `--dir <cwd>`,
`-c/--continue` (resume last session), `-s/--session <id>` (resume a specific session),
`--fork` (branch a session), `-f/--file`, `--title`, `--attach http://host:port` +
`--port` (drive a running `opencode serve`).

`--format json` emits one JSON object per line (JSONL). A `step-finish` part carries
`cost` and `tokens{input,output,reasoning,cache{read,write}}` (harness `_parse_usage`
already parses exactly this). Note a **subagent's** child-session tokens do **not** appear
in the parent's `--format json` stream — they must be recovered per-session via
`opencode export <session_id>` (harness `_all_sessions_usage` already does this, and the
session tree from `client.session.children` is the native equivalent).

Refs: takopi.dev/reference/runners/opencode/stream-json-cheatsheet, sst/opencode CLI docs.

---

## Part 2 — Migration design, topology by topology

**Grading seam is sacred.** Every cell must still emit the same trajectory JSON
(`problem_id / agent_answer / ideal_answer / question_format` + the notebook). Any native
migration must still (a) get an `<answer>` out and (b) surface the produced `notebook.ipynb`.
The cleanest native pattern preserves the Python **thin wrapper** that launches ONE
`opencode run` and does answer/notebook extraction + trajectory emission (harness stays);
what moves native is the *orchestration between agents*.

**Native mapping of rig roles:**
- orchestrator (T3/T7 decomposer) → **primary agent** that calls `task`
- worker/solver → **subagent** (`mode: subagent`) invoked via `task`
- critic (T1c/P3v gate) → **subagent** `critic`
- aggregator → **subagent** `aggregator`, invoked as the final `task` call
- board (P2/P3) → **MCP `stdio` server** or plugin custom tools (`board_post`/`board_read`)
- round barriers / atomic queue claims / provenance gating between rounds → **Python
  orchestration must stay** (no native primitive guarantees these).

| Topology | Native feasibility | Native primitive mapping | Verdict |
|---|---|---|---|
| **T0 single** | Full | one primary agent, no `task` | **Fully native** — already essentially is; just re-enable nothing. |
| **T1 chain** | Partial | primary calls `task(worker)` N times sequentially, passing prior handoff | Native-capable but **sequencing/handoff-cap not guaranteed** → keep Python for the fixed N + CU cap, or accept model-mediated. |
| **T1c loop** | Strong | primary = generator; `task(critic)` then revise; loop | **Best native candidate** (see §2.1) — but early-stop on `all_clear` and fixed R are model-mediated. |
| **T2 parallel** | Partial | primary fans out `task(worker)`×k, then `task(aggregator)` | k-way parallelism + isolation is model-mediated, **not guaranteed**; P0 doable natively, P2/P3 need a board. |
| **T3 star** | Strong | primary=orchestrator, `task(worker)`×k, `task(aggregator)` | **Maps most naturally to the task tool** (see §2.2). Decompose→delegate→synthesize is exactly what `task` is for. P0/P1 native; P2/P3 need board. |
| **T5 MoA** | Weak | layered proposers with per-layer barriers | Layer barriers + "see prior layer" injection are **not** native → **stays Python** (or MCP board + heavy prompt scaffolding). |
| **T6 debate** | Weak | all-to-all rounds, anonymized answer exchange | Round barriers + anonymity + unanimity stop are **not** native → **stays Python**. |
| **T7 DeLM** | No | atomic task-queue claims, between-round provenance gate, dead-end constraints, scheduler-simulated async | Requires atomic queue + gated board + supervisor loop → **stays Python** (its whole point is the supervisor protocol). An MCP board could expose the queue to live agents, but the claim-atomicity + gate barrier remain Python. |

### Why P2/P3v and T7 must stay Python (provenance protocols)

- **P3v gate** runs the fixed `critic` **between rounds** on **pending** gists and promotes/rejects
  before the next round reads the board. Native `task` gives no "pause all workers, gate, resume"
  barrier. The gate is a *supervisor* act.
- **Board provenance** (pending→verified→rejected, dead-end constraints) is a stateful protocol
  the supervisor enforces; an MCP board can store it but cannot enforce the *gating order*.
- **T7 queue** claims are **atomic renames done by the supervisor only** (board.py:199) — the
  design explicitly forbids agents from claiming. That is inherently orchestrator-side.
- Conclusion: **P3v, T7, T5, T6 remain Python-orchestrated.** T0/T1c/T3 (and T1, T2-P0) are the
  native-migration surface.

### 2.1 Native T1c (feedback loop) — recommended primitives

Primary `build` generates a draft; `permission.task` lets it call only `critic`. Config:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "tools": { "task": true },
  "agent": {
    "build": {
      "mode": "primary",
      "permission": { "edit": "allow", "bash": "allow",
        "task": { "*": "deny", "critic": "allow" } }
    },
    "critic": {
      "mode": "subagent",
      "description": "Provenance critic: checks each claim is entailed by an executed notebook cell. Returns all_clear:yes|no plus a <critique>.",
      "permission": { "edit": "deny", "bash": "deny", "write": "deny" },
      "prompt": "{file:./prompts/critic.txt}"
    }
  }
}
```

The `build` system prompt (AGENTS.md) instructs: draft → call `task` with agent `critic` →
revise on the critique → repeat up to R → emit final `<answer>`. Loses the Python-guaranteed
early-stop and exact R, but is a genuine single-`opencode run` native cell.

### 2.2 Native T3 (star) — recommended primitives

```json
{
  "tools": { "task": true },
  "agent": {
    "orchestrator": {
      "mode": "primary",
      "description": "Decompose the question into independent subtasks, delegate each to a worker, then delegate synthesis to the aggregator.",
      "permission": { "edit": "deny", "bash": "allow",
        "task": { "*": "deny", "worker": "allow", "aggregator": "allow" } }
    },
    "worker":     { "mode": "subagent", "description": "Solve one assigned subtask against the staged data; return a concise finding + <answer>." },
    "aggregator": { "mode": "subagent", "description": "Synthesize worker findings into one final <answer>. No new data access.", "permission": { "bash": "deny", "edit": "deny" } }
  }
}
```

`opencode run --agent orchestrator "<task>"`. The orchestrator's `task(worker)` calls give
each worker an isolated child session (native context isolation ≈ our isolated workdirs),
and `task(aggregator)` finalizes. Caveats: worker count/parallelism and clean-aggregator
isolation are model-mediated, not guaranteed like the Python `_agg_dir` sibling trick.

### 2.3 A/B honesty caveat

Going native changes *mechanism* (context isolation via child sessions vs. per-workdir
`XDG_DATA_HOME` + staged data copies; delegation via model `task` calls vs. Python barriers).
Per MEMORY (topology-grid note), mechanism must not silently confound the protocol axis. So a
native cell is a **different treatment**, not a drop-in — validate it against the Python cell
on the same capsules before trusting cross-comparisons.

---

## Part 3 — Recommended incremental migration path

Gate everything behind a config flag so nothing existing regresses.

1. **Flag.** Add `--native` (or `execution: native|python`) to the study runner. Default `python`
   (current, validated). Native path selects `opencode_native.json` (task tool ON) instead of
   `opencode_multiagent.json`.

2. **Prototype T1c first.** Lowest-risk: one primary + one `critic` subagent, single
   `opencode run`. Reuses existing `critic.txt`. Compare native-T1c vs Python-T1c on the k=3
   spine capsules; check answer rate, provenance behavior, and that child-session tokens are
   captured via `session.children`/`opencode export`.

3. **Then T3.** Highest payoff (decompose→delegate→synthesize is the canonical `task` use case).
   Add `orchestrator`+`worker`+`aggregator` as native agents; keep the Python T3 for P2/P3v.
   Validate native-T3-P0/P1 vs Python-T3-P0/P1.

4. **Optionally T1 / T2-P0.** Chain and isolated ensemble are native-expressible but lose the
   fixed-N / fixed-k and CU cap guarantees; only adopt if the prototypes above show native
   delegation is reliable with the pinned model (DeepSeek V4 Flash tool-calling is a known weak
   spot per MEMORY — the board.py rationale for avoiding tool-dependent delivery).

5. **Board as MCP (later, optional).** For P2/P3 cells that stay Python-orchestrated, expose
   `board.py`'s API as an MCP `stdio` server so *live* agents can read/write during a run
   (replacing prompt-injected digests). Adopt uniformly across board cells so mechanism doesn't
   confound the protocol axis. The atomic-claim + gate barrier logic stays in Python regardless.

6. **Never migrate T5/T6/T7 to pure-native.** Their defining mechanics (layer/round barriers,
   anonymity, atomic queue claims, between-round provenance gate) have no native equivalent.
   Keep them Python-orchestrated; at most give them an MCP board.

### Priority summary
- **Migrate now (native):** T0 (already), T1c, T3-P0/P1.
- **Migrate maybe (validate first):** T1, T2-P0.
- **Keep Python:** T2-P2/P3, T3-P2/P3, T5, T6, T7, and all P3v gates.

---

## Doc URL index
- Agents / subagents / task tool: https://opencode.ai/docs/agents/
- Plugins & hooks: https://opencode.ai/docs/plugins/
- Config schema: https://opencode.ai/docs/config/
- CLI (`opencode run`): https://opencode.ai/docs/cli/
- SDK / server: https://opencode.ai/docs/sdk/
- Repo: https://github.com/sst/opencode
- JSON stream reference (community): https://takopi.dev/reference/runners/opencode/stream-json-cheatsheet/