"""Prompt assembly for the OpenCode BixBench harness.

Text is copied from fhda.prompts (the upstream BixBench prompts) so this module is
self-contained inside the Modal image, which does NOT install fhda. Two adaptations
for the OpenCode native-tools path:

  1. There is no `submit_answer` tool, so the "submit" instruction is rewritten to
     "end your FINAL message with <answer>...</answer>" — the same XML the grader's
     `_extract_answer` regex looks for (scratch_results/grade_study.py:32).
  2. The generic notebook guidelines are rewritten for an agent that builds a real
     notebook.ipynb with its own file/bash tools (vs. an edit_cell tool).

Only OPEN mode is implemented — every prior run used capsule.mode: "open" (the agent
answers open-ended; grading picks open vs mcq per-question from the dataset eval_mode).
"""
from __future__ import annotations

# --- verbatim from fhda.prompts ---------------------------------------------
CAPSULE_SYSTEM_PROMPT_OPEN = """
You are an expert bioinformatician and seasoned biological data scientist.
Your task is to create a comprehensive Jupyter notebook named 'notebook.ipynb' that analyzes data to answer an open-ended question.
The notebook should contain all necessary artifacts (plots, tables, print outputs) to fully answer this question, structured in a way that another model could use to derive the answer.
"""

CHAIN_OF_THOUGHT_AGNOSTIC = """
Follow these steps to create your notebook, using chain-of-thought reasoning at each stage:

1. Load Data and Perform Descriptive Statistics:
- Identify which data files are most relevant to resolving the task.
- Plan how to load these files efficiently in {language}.
- Perform descriptive statistics (e.g., summary(), str(), head()).
- Consider potential issues like missing data or unexpected formats and handle them.

2. Develop Analysis Plan:
- Break down the task into testable components.
- For each component, choose appropriate statistical tests or visualizations and justify them.
- Identify potential confounding factors and how to address them.
- Write out your analysis plan as comments in the notebook.

3. Execute Analysis Plan:
- Implement each step, structuring code for readability.
- Present results clearly, using tables or print outputs where appropriate.
- Interpret each result in relation to the original task.

4. Conclude and Submit Answer:
- Reflect on how your results relate to the original task and note any limitations.
- Ensure the notebook contains all necessary information to derive the answer.
"""

R_SPECIFIC_GUIDELINES = """Guidelines for using the R programming language:
1. Load packages quietly:
   if (!requireNamespace("pkg", quietly = TRUE)) install.packages("pkg")
   suppressPackageStartupMessages(library(pkg))
2. Use the tidyverse where possible and make all plots with ggplot2.
3. Use explicit namespace qualification (e.g., dplyr::select()).
"""

AVOID_IMAGES = """
AVOID USING PLOTS/IMAGES. USE TABLES AND PRINT OUTPUTS INSTEAD AS MUCH AS POSSIBLE.
"""

# --- adapted for OpenCode (native file/bash tools + real notebook, no submit tool) ---
NOTEBOOK_GUIDELINES_OPENCODE = """
General Guidelines:
- Build your analysis as a Jupyter notebook at ./notebook.ipynb in the current working directory.
- The capsule data files are already in the working directory.
- Add code cells and EXECUTE the notebook so outputs are saved inline. For example:
    jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
  (or use nbclient / jupytext). Re-run after edits so the saved notebook reflects final outputs.
- Write small to medium cells for easier debugging; check dataframe shapes; use head() for large frames.
- Packages are pre-installed; only install (pip or mamba) if you hit an ImportError.
- The default analysis language is {language}; you may also use bash.
- Use only code cells (no markdown cells).
- Do not ask the user questions; work autonomously until you can answer.
"""

SUBMIT_ANSWER_OPEN_OPENCODE = """
When you have fully answered the question, end your FINAL message with your concise answer
wrapped in XML tags: <answer> </answer>.
IMPORTANT: the <answer>...</answer> tags MUST appear verbatim in your final message text.
Example: <answer>Your concise answer to the question</answer>
Remember: notebook.ipynb must contain all artifacts (tables, print outputs, plots) supporting your answer.
"""

# --- closed-book / no-data baseline -----------------------------------------
# Measures how much of the score comes from the model *knowing* the answer (memorization
# / benchmark contamination) rather than from analyzing the capsule data. The agent gets
# ONLY the question — no data files are staged — and must answer from its own knowledge.
CLOSED_BOOK_SYSTEM_PROMPT = """
You are an expert bioinformatician and seasoned biological data scientist.
You will be asked an open-ended question that normally accompanies a dataset.
NO DATA FILES ARE AVAILABLE to you — the working directory is empty of any capsule data.
Answer the question as best you can using ONLY your own domain knowledge and reasoning.
Do NOT attempt to download, search for, or fabricate the missing data. Do not stall
looking for files that do not exist.
"""

SUBMIT_ANSWER_CLOSED_BOOK = """
Give your single best answer to the question from your own knowledge. If you genuinely
cannot answer without the data, still give your most likely answer rather than refusing.
End your FINAL message with your concise answer wrapped in XML tags: <answer> </answer>.
IMPORTANT: the <answer>...</answer> tags MUST appear verbatim in your final message text.
Example: <answer>Your concise answer to the question</answer>
"""


def build_system_prompt(language: str = "python", avoid_images: bool = True,
                        no_data: bool = False) -> str:
    """AGENTS.md content — the persistent system-level instructions for the run."""
    if no_data:
        return CLOSED_BOOK_SYSTEM_PROMPT.strip()
    parts = [
        CAPSULE_SYSTEM_PROMPT_OPEN.strip(),
        NOTEBOOK_GUIDELINES_OPENCODE.format(language=language).strip(),
    ]
    if language == "r":
        parts.append(R_SPECIFIC_GUIDELINES.strip())
    if avoid_images:
        parts.append(AVOID_IMAGES.strip())
    return "\n\n".join(parts)


def build_task_prompt(question: str, language: str = "python",
                      no_data: bool = False) -> str:
    """The per-question message passed to `opencode run`."""
    if no_data:
        return "\n".join([
            "Here is the question you need to address:",
            "",
            "<question>",
            question.strip(),
            "</question>",
            "",
            "Reminder: NO data files are available. Answer from your own knowledge only.",
            "",
            SUBMIT_ANSWER_CLOSED_BOOK.strip(),
        ])
    return "\n".join([
        "Here is the question you need to address:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        CHAIN_OF_THOUGHT_AGNOSTIC.format(language=language).strip(),
        "",
        SUBMIT_ANSWER_OPEN_OPENCODE.strip(),
    ])


# ============================================================================
# Topology × Protocol prompts (see modal_app/topologies.py and the implementation
# reference doc). Global invariant: what crosses an edge is the ONLY thing that
# changes across a protocol column — so the "communication unit" for a chain is a
# COMPACT structured summary (<handoff> block), not the full transcript. The fixed
# aggregator's and provenance critic's persona/instructions live authoritatively in
# opencode_multiagent.json (their `prompt` fields); the builders here only assemble
# the per-call TASK payload (candidates / draft / critique) fed to those agents.
# ============================================================================

# --- T1 Chain (= Chain-of-Agents) worker ------------------------------------
# Each worker sees the prior worker's compact <handoff> (the communication unit)
# plus the shared notebook.ipynb on disk (notebook-ON). Fresh session per worker so
# the handoff is the only thing that crosses the edge — NOT the raw transcript
# (that would collapse P1 structured-summary -> P1 full-transcript, a different cell).
CHAIN_WORKER_GUIDELINES = """
You are one analyst in a relay of {n} working on ONE shared analysis. You share the
working directory and a single notebook.ipynb with the other analysts.
- Continue the analysis where the previous analyst left off; do NOT restart from scratch.
- The capsule data files are already in the working directory.
- Extend notebook.ipynb with new code cells and EXECUTE it so outputs are saved inline,
  e.g. `jupyter nbconvert --to notebook --execute --inplace notebook.ipynb`.
- Use only code cells (no markdown cells). The analysis language is {language}; bash is allowed.
- Work autonomously; do not ask questions.
"""

HANDOFF_INSTRUCTION = """
End your message with a COMPACT structured summary wrapped verbatim in <handoff> tags,
with exactly these three sections (a summary, not a transcript — keep it under ~250 words):
<handoff>
FINDINGS: what is now established, with the key numbers/values from executed cells.
OPEN: what is still uncertain, unchecked, or not yet computed.
NEXT: the single most important next step for the following analyst.
</handoff>
"""

FINAL_WORKER_INSTRUCTION = """
You are the LAST analyst in the relay. In addition to the <handoff> block, produce the
final answer to the question, derived from the notebook's executed outputs, wrapped
verbatim in XML tags: <answer>...</answer>.
IMPORTANT: the <answer>...</answer> tags MUST appear verbatim in your final message.
"""

# Non-final workers also emit a current-best <answer>. It is NOT injected into the next
# worker (only the <handoff> crosses the edge — the protocol is unchanged); it is a pure
# CAPTURE FALLBACK so that if the last worker forgets its <answer> tag, an earlier worker's
# answer is still recoverable instead of the whole chain grading as no_answer.
INTERIM_ANSWER_INSTRUCTION = """
Also end your message with your CURRENT BEST answer so far — a later analyst may refine it —
wrapped verbatim in XML tags: <answer>...</answer>. If you cannot answer yet, give your best
provisional estimate rather than omitting the tags.
"""


def build_chain_worker_prompt(question: str, i: int, n: int, cu: str = "",
                              language: str = "python", no_data: bool = False) -> str:
    """Task message for worker i of n in a T1 chain (P1 structured-summary, notebook-ON)."""
    parts = [
        f"You are analyst {i} of {n} in a sequential analysis relay.",
        "",
        "Here is the question the relay must answer:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
    ]
    if cu:
        parts += [
            "Here is the running handoff from the previous analyst(s). Build directly on it:",
            "",
            "<handoff_in>",
            cu.strip(),
            "</handoff_in>",
            "",
        ]
    else:
        parts.append("You are the FIRST analyst: begin the analysis (load data, descriptive stats, plan).")
        parts.append("")
    parts.append(CHAIN_WORKER_GUIDELINES.format(n=n, language=language).strip())
    parts.append("")
    parts.append(HANDOFF_INSTRUCTION.strip())
    parts.append("")
    parts.append((FINAL_WORKER_INSTRUCTION if i >= n else INTERIM_ANSWER_INSTRUCTION).strip())
    return "\n".join(parts)


# --- Fixed aggregator (T2/T5/T6 final synthesis; optional finalizer elsewhere) ---
def build_aggregator_task(question: str, candidates: list[str]) -> str:
    """TASK payload for the fixed `aggregator` agent (persona fixed in config).

    Runs in a CLEAN workdir (no capsule data, no AGENTS.md) so its behavior is fixed
    across every cell and uncontaminated by capsule context — it synthesizes purely
    from the candidate answer texts (Self-MoA aggregate-and-synthesize, single model).
    """
    lines = [
        "Here is the question that was posed:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        f"You are given {len(candidates)} candidate answer(s). Some may be wrong or incomplete.",
        "Do NOT merely copy one: evaluate them critically, resolve disagreements by biological",
        "and statistical plausibility, and produce a single improved final answer.",
        "",
    ]
    for j, c in enumerate(candidates, 1):
        lines += [f"<candidate id=\"{j}\">", (c or "").strip(), "</candidate>", ""]
    lines.append("End your final message with the single best answer wrapped verbatim in <answer>...</answer>.")
    return "\n".join(lines)


# --- Fixed provenance critic + revise loop (T1c; reused in T7 P3-verified) -------
def build_critic_task(question: str, draft: str) -> str:
    """TASK payload for the fixed `critic` agent (persona fixed in config).

    The critic reads notebook.ipynb from the shared workdir with its own read/bash
    tools; here we only hand it the question + the draft answer to check.
    """
    return "\n".join([
        "The question under analysis is:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "Here is the current draft answer to provenance-check against notebook.ipynb:",
        "",
        "<draft>",
        (draft or "").strip(),
        "</draft>",
        "",
        "Inspect notebook.ipynb in the working directory and report your verdict.",
    ])


# ============================================================================
# Concurrent-cell prompts (T3 star / T5 MoA / T6 debate / T7 DeLM + P2/P3 board
# columns). Same convention as above: personas live in opencode_multiagent.json;
# these builders assemble only the per-call TASK payload. The board is delivered
# hybrid: its digest is INJECTED here (guaranteed the model sees it) and its
# directory path is mentioned so an agent may also browse it with its own tools.
# ============================================================================

# What crosses a P2/P3 edge: ONE compact finding, structured like the <handoff>
# discipline. Deliberately no confidence statement (anti-conformity: majority
# pressure suppresses correct minority answers — Wu et al. 2025).
GIST_INSTRUCTION = """
Also end your message with your single most shareable finding wrapped verbatim in
<gist> tags, in exactly this form (compact — under ~120 words; do NOT state how
confident you are):
<gist>
FINDING: the most important result you established, with its key number/value.
EVIDENCE: the executed notebook cell / printed output it rests on.
CAVEAT: what is still uncertain or unchecked about it.
</gist>
"""

ANSWER_INSTRUCTION = """
End your final message with your concise answer wrapped verbatim in XML tags:
<answer>your concise answer</answer>. The <answer>...</answer> tags MUST appear
verbatim in your final message text.
"""


def build_candidate_block(candidates: list[str], tag: str = "peer") -> str:
    """Anonymous, order-only attribution of peer texts (no names, no confidence,
    no vote counts) — the injection unit shared by T5 layers and T6 debate rounds."""
    lines: list[str] = []
    for j, c in enumerate(candidates, 1):
        lines += [f'<{tag} id="{j}">', (c or "").strip(), f"</{tag}>", ""]
    return "\n".join(lines).strip()


def build_board_section(digest: str, board_dir: str | None = None, verified: bool = False) -> str:
    """The injected view of the shared board (P2 unfiltered / P3 gist store)."""
    if not digest:
        return ""
    head = ("Findings on the shared board below PASSED a provenance check against their "
            "author's executed notebook (entries marked DEAD END are approaches that "
            "failed the check — do not re-explore them):" if verified else
            "Other analysts working on this same question have posted the findings below "
            "(unverified — treat with appropriate caution):")
    parts = [head, "", "<board>", digest.strip(), "</board>"]
    if board_dir:
        parts += ["", f"(The full board lives at {board_dir} if you want to inspect it with your tools.)"]
    return "\n".join(parts)


# --- T3 star (= orchestrator-workers) ----------------------------------------
def build_decompose_task(question: str, k: int, language: str = "python") -> str:
    """TASK payload for the fixed `orchestrator` agent (persona fixed in config):
    inspect the data (read-only) and split the question into independent subtasks."""
    return "\n".join([
        "Here is the question a team of analysts must answer:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "The capsule data files are in the working directory. Inspect them ONLY enough to",
        "understand their structure (ls, head, file sizes, column names) — do NOT run the",
        f"analysis or answer the question. Then decompose the analysis into 2 to {k}",
        "INDEPENDENT, NON-OVERLAPPING subtasks that together suffice to answer the question.",
        f"Each subtask must be self-contained and executable in {language} by an analyst who",
        "sees only that subtask, so include the relevant file names in each.",
        "",
        "End your message with the decomposition wrapped verbatim in tags, one <subtask>",
        "per line item:",
        '<subtasks><subtask id="1">...</subtask><subtask id="2">...</subtask></subtasks>',
    ])


def build_star_worker_prompt(question: str, subtask: str, j: int, k: int, *,
                             briefing: str = "", board_section: str = "",
                             want_gist: bool = False, language: str = "python") -> str:
    """Task for star worker j of k. Protocol columns differ ONLY in the extras:
    p0 = question + own subtask; p1 adds the orchestrator briefing (the full plan);
    p2/p3 additionally carry the board section on the relay pass."""
    parts = [
        f"You are analyst {j} of {k}, each assigned one subtask of a decomposed analysis.",
        "",
        "The overall question the team must answer:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "YOUR subtask:",
        "",
        "<subtask>",
        subtask.strip(),
        "</subtask>",
        "",
    ]
    if briefing:
        parts += ["The coordinator's plan (what the other analysts are covering):", "",
                  "<plan>", briefing.strip(), "</plan>", ""]
    if board_section:
        parts += [board_section, ""]
    parts += [
        "The capsule data files are already in your working directory. Build and EXECUTE",
        "your analysis in ./notebook.ipynb (code cells only; e.g. `jupyter nbconvert --to",
        "notebook --execute --inplace notebook.ipynb`). Work autonomously; do not ask",
        f"questions. The analysis language is {language}; bash is allowed.",
        "",
        "End your final message with your subtask's conclusion — the key findings and",
        "values from your executed cells, stated so the coordinator can combine them —",
        "wrapped verbatim in <answer>...</answer> tags.",
    ]
    if want_gist:
        parts += ["", GIST_INSTRUCTION.strip()]
    return "\n".join(parts)


# --- T5 layered (= Mixture-of-Agents, homogeneous / Self-MoA) -----------------
def build_moa_layer_prompt(question: str, prior_block: str, layer: int, n_layers: int, *,
                           board_mode: bool = False, want_gist: bool = False,
                           language: str = "python") -> str:
    """Layer >= 2 proposer task: aggregate-and-synthesize over the prior layer's
    responses (critique, correct, extend — do not copy). Layer 1 uses the plain
    build_task_prompt, identical to a T2 solver. board_mode=True means prior_block is
    a self-describing board section (P3 columns) rather than raw candidate responses."""
    parts = [
        f"You are one proposer in layer {layer} of {n_layers} of a layered analysis.",
        "You previously worked on this question in this same working directory — your",
        "notebook.ipynb and data files are still here.",
        "",
        "The question:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
    ]
    if board_mode:
        parts += [
            prior_block.strip(),
            "",
            "Do NOT merely adopt a board finding: evaluate it critically against your own",
            "executed results, run additional notebook cells where needed to check or",
            "extend it, correct errors, and produce a single improved response.",
            "",
        ]
    else:
        parts += [
            "Here are the candidate responses produced by the previous layer. Some may be",
            "wrong or incomplete. Do NOT merely copy any one of them: evaluate them critically",
            "against your own executed results, run additional notebook cells where needed to",
            "check or extend them, correct errors, and produce a single improved response.",
            "",
            prior_block.strip(),
            "",
        ]
    parts += [
        f"Extend and re-execute ./notebook.ipynb (code cells only, {language}) for any new",
        "checks you run.",
        "",
        ANSWER_INSTRUCTION.strip(),
    ]
    if want_gist:
        parts += ["", GIST_INSTRUCTION.strip()]
    return "\n".join(parts)


# --- T6 mesh (= multi-agent debate, defensive homogeneous variant) ------------
def build_debate_revise_prompt(question: str, peer_block: str, round_i: int, rounds: int,
                               language: str = "python") -> str:
    """Debate round task. Defensive design for a single-model group (Wu et al. 2025:
    majority pressure suppresses correct minority answers): peers' answers are shown
    anonymously with no confidence and no vote counts, and the agent is explicitly
    told that agreement is not evidence."""
    return "\n".join([
        f"This is revision round {round_i} of {rounds}. You previously analyzed this",
        "question in this working directory — your notebook.ipynb is still here.",
        "",
        "The question:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "Other analysts answered the same question independently. Their current answers:",
        "",
        peer_block.strip(),
        "",
        "Consider whether their answers expose an error or omission in yours. VERIFY",
        "against your own executed notebook outputs — run additional cells if needed.",
        "Do not change your answer just because others disagree: several analysts can",
        "share the same mistake, so agreement is not evidence. Update ONLY if your",
        f"notebook's outputs support the change (language: {language}).",
        "",
        ANSWER_INSTRUCTION.strip(),
    ])


# --- T7 peer (= DeLM: task queue + verified shared context) -------------------
def build_delm_peer_prompt(question: str, task: str, board_section: str, *,
                           max_new_tasks: int = 1, language: str = "python") -> str:
    """One claimed task for one DeLM peer turn. The peer works in its own persistent
    workdir/notebook, reads the verified board (injected), and reports one gist; the
    supervisor gates it. Peers may propose follow-up tasks (capped by the supervisor)."""
    parts = [
        "You are one peer in a decentralized team analyzing this question. There is no",
        "coordinator: the team shares a task queue and a board of VERIFIED findings.",
        "",
        "The overall question:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "The task you have claimed from the queue:",
        "",
        "<task>",
        task.strip(),
        "</task>",
        "",
    ]
    if board_section:
        parts += [board_section, ""]
    parts += [
        "Work ONLY on your claimed task (the board tells you what is already established —",
        "build on it, do not redo it). The capsule data files are in your working directory;",
        "your notebook.ipynb persists across your turns. Extend and EXECUTE it (code cells",
        f"only, {language}; bash allowed). Work autonomously.",
        "",
        GIST_INSTRUCTION.strip(),
        "",
        # Peers must ALSO give a current-best answer to the OVERALL question, not just a
        # finding — otherwise the final aggregator receives board *findings* (gists) with
        # no answer-shaped candidate and returns "no valid answer". Captured per peer; the
        # <gist> remains what crosses onto the board.
        "In addition, end your message with your CURRENT BEST answer to the OVERALL question",
        "above (not just your subtask), wrapped verbatim in <answer>...</answer> — a later peer",
        "may refine it. Give your best estimate even if your task is only one piece.",
        "",
        f"If completing your task reveals that at most {max_new_tasks} genuinely NEW",
        "sub-analysis is needed (not already on the board and not your own task restated),",
        "you may also propose it wrapped verbatim in <new_task>...</new_task> tags.",
    ]
    return "\n".join(parts)


# --- T2 cooperative-k refine pass (P2/P3 columns on the parallel row) ----------
def build_coop_refine_prompt(question: str, board_section: str, language: str = "python") -> str:
    """Second pass for a T2×{P2,P3} solver: same workdir/notebook as its first pass,
    now shown the shared board, asked for a final (possibly revised) answer."""
    return "\n".join([
        "You previously analyzed this question in this working directory — your",
        "notebook.ipynb and data files are still here.",
        "",
        "The question:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        board_section.strip(),
        "",
        "Reconsider your analysis in light of the board. VERIFY anything you adopt against",
        "your own executed notebook outputs — run additional cells if needed; do not accept",
        f"a board claim your notebook contradicts (language: {language}).",
        "",
        ANSWER_INSTRUCTION.strip(),
    ])


def build_revise_prompt(question: str, critique: str, language: str = "python") -> str:
    """Task message asking the generator to revise its draft given the critic's feedback."""
    return "\n".join([
        "A provenance check of your draft found the issues below. Each claim in your answer",
        "must trace to an EXECUTED cell output in notebook.ipynb.",
        "",
        "<critique>",
        (critique or "").strip(),
        "</critique>",
        "",
        "Revise your analysis: add/execute any missing cells so every claim is backed by a real",
        f"output, correct claims that contradict outputs, and re-run the notebook (in {language}).",
        "",
        "The question is:",
        "",
        "<question>",
        question.strip(),
        "</question>",
        "",
        "End your final message with your updated answer wrapped verbatim in <answer>...</answer>.",
    ])
