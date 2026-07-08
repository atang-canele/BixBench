"""File-based context bus ("the board") for topology × protocol cells.

DECISIONS.md §9 resolution: the shared store behind the P2/P3 protocol columns and
T7 (DeLM) is a plain directory of files, NOT an MCP server. Rationale: MCP delivery
depends on the model making structured tool calls — a known weak point of the pinned
DeepSeek V4 Flash on long agentic rollouts — while this design depends on neither
tool-calling nor file-convention compliance:

  * WRITES: agents end their message with a compact <gist> block; the Python
    supervisor (topologies.py) extracts it from stdout and files it here via post().
    The agent never has to write board files itself.
  * READS: the supervisor injects a bounded digest() into the next round's prompt
    (guaranteed delivery). Prompts also mention the board directory path, so a
    concurrently-running agent MAY browse the full store with its own tools.

The API is deliberately the exact tool surface a future MCP server would expose
(post / digest / claim_open / ...), so if smoke runs show peers failing to use the
board, an MCP layer can replace the delivery mechanism without touching topology code
(and must then be used uniformly across board cells, so mechanism doesn't confound
the protocol axis).

Layout — a SIBLING of the capsule workdirs (same rationale as topologies._agg_dir:
no capsule AGENTS.md on its ancestor path, and it survives per-solver isolation):

    <work_root>/<run_name>/<qid>__board/
      broadcast.log                  # P2: append-only JSONL, one record per post
      gists/pending/<peer>-<seq>.md  # P3v: posted, awaiting the provenance gate
      gists/verified/<peer>-<seq>.md # promoted by the gate; P3raw posts land here directly
      gists/rejected/<peer>-<seq>.md # failed the gate (kept for the audit trail)
      constraints/<peer>-<seq>.md    # failed-approach notes ("dead end, don't re-explore")
      queue/{open,claimed,done}/     # T7 task queue; claims are atomic renames done by
                                     # the SUPERVISOR only, never by an agent

One Board instance per capsule per run, owned by the single supervisor process — the
threading.Lock covers the supervisor's own worker threads (ThreadPoolExecutor rounds),
which is the only concurrency that touches these files.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

# Caps: a gist is smaller than the T1 chain's communication unit (CU_MAX_CHARS=4000)
# because many gists accumulate on one board; the digest is what gets pasted into
# prompts, so it is bounded independently of how much the board holds.
GIST_MAX_CHARS = 2000
DIGEST_MAX_CHARS = 3000

BOARD_PROTOCOLS = ("p2", "p3raw", "p3v")

_SUBDIRS = (
    "gists/pending", "gists/verified", "gists/rejected",
    "constraints", "queue/open", "queue/claimed", "queue/done",
)


@dataclass
class Gist:
    path: Path
    peer: str
    text: str


class Board:
    def __init__(self, root: Path, protocol: str):
        if protocol not in BOARD_PROTOCOLS:
            raise ValueError(f"board protocol must be one of {BOARD_PROTOCOLS}, got {protocol!r}")
        self.root = Path(root)
        self.protocol = protocol
        for d in _SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0
        self._digests_built = 0

    # ------------------------------------------------------------------ posts
    def post(self, peer: str, text: str) -> Path | None:
        """File one shareable finding, routed by protocol: P2 appends to the unfiltered
        broadcast log; P3raw goes straight to verified/ (no gate); P3v lands in pending/
        until the provenance gate promotes or rejects it."""
        text = (text or "").strip()[:GIST_MAX_CHARS]
        if not text:
            return None
        if self.protocol == "p2":
            line = json.dumps({"peer": peer, "text": text})
            with self._lock:
                with open(self.root / "broadcast.log", "a") as f:
                    f.write(line + "\n")
            return self.root / "broadcast.log"
        dest = "gists/pending" if self.protocol == "p3v" else "gists/verified"
        return self._write(dest, peer, text)

    def post_constraint(self, peer: str, text: str) -> Path | None:
        """A failed-approach note: visible in every digest so later agents don't
        re-explore the dead end (the DeLM mechanism for negative results)."""
        text = (text or "").strip()[:GIST_MAX_CHARS]
        if not text:
            return None
        return self._write("constraints", peer, text)

    def _write(self, subdir: str, peer: str, text: str) -> Path:
        with self._lock:
            self._seq += 1
            path = self.root / subdir / f"{peer}-{self._seq:03d}.md"
        path.write_text(text)
        return path

    # ------------------------------------------------------------------- gate
    def pending(self) -> list[Gist]:
        return self._read_gists("gists/pending")

    def promote(self, gist: Gist) -> None:
        gist.path.rename(self.root / "gists/verified" / gist.path.name)

    def reject(self, gist: Gist) -> None:
        gist.path.rename(self.root / "gists/rejected" / gist.path.name)

    def read_verified(self) -> list[Gist]:
        return self._read_gists("gists/verified")

    def read_posted(self) -> list[Gist]:
        """Everything ever posted as a gist, regardless of gate outcome — the explicit
        fallback when the gate rejected all findings (recorded as gate_fallback)."""
        return (self._read_gists("gists/verified") + self._read_gists("gists/pending")
                + self._read_gists("gists/rejected"))

    def _read_gists(self, subdir: str) -> list[Gist]:
        # order by post sequence (the zero-padded suffix), NOT by full filename —
        # a lexical sort orders by peer name first, which corrupts the newest-kept
        # digest truncation.
        def _seq(p: Path) -> int:
            tail = p.stem.rsplit("-", 1)[-1]
            return int(tail) if tail.isdigit() else 0

        out = []
        for p in sorted((self.root / subdir).glob("*.md"), key=_seq):
            peer = p.stem.rsplit("-", 1)[0]
            out.append(Gist(path=p, peer=peer, text=p.read_text().strip()))
        return out

    # ----------------------------------------------------------------- digest
    def digest(self, limit_chars: int = DIGEST_MAX_CHARS) -> str:
        """A bounded, newest-preserved rendering of the board for prompt injection.
        P2 renders the raw broadcast log; P3raw/P3v render verified gists (for P3raw
        everything posted is 'verified' by construction) plus dead-end constraints."""
        entries: list[str] = []
        if self.protocol == "p2":
            log = self.root / "broadcast.log"
            if log.exists():
                for line in log.read_text().splitlines():
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    entries.append(f"[{d.get('peer', '?')}]\n{d.get('text', '')}")
        else:
            entries.extend(f"[{g.peer}]\n{g.text}" for g in self.read_verified())
            entries.extend(f"[{g.peer}] DEAD END — do not re-explore:\n{g.text}"
                           for g in self._read_gists("constraints"))
        # keep the newest entries when over budget (oldest drop first)
        kept: list[str] = []
        total = 0
        for e in reversed(entries):
            total += len(e) + 6
            if total > limit_chars and kept:
                break
            kept.append(e)
        self._digests_built += 1
        return "\n\n---\n\n".join(reversed(kept))

    # ------------------------------------------------------------------ queue
    def seed_queue(self, tasks: list[str]) -> list[str]:
        ids = []
        with self._lock:
            for t in tasks:
                t = (t or "").strip()
                if not t:
                    continue
                tid = f"task{self._task_count_locked() + 1:02d}"
                (self.root / "queue/open" / f"{tid}.md").write_text(t)
                ids.append(tid)
        return ids

    def push_task(self, text: str, max_total: int) -> str | None:
        """Add a follow-up task (T7 peers may propose them); refused past max_total so
        a chatty peer can't grow the queue unboundedly."""
        text = (text or "").strip()[:GIST_MAX_CHARS]
        if not text:
            return None
        with self._lock:
            if self._task_count_locked() >= max_total:
                return None
            tid = f"task{self._task_count_locked() + 1:02d}"
            (self.root / "queue/open" / f"{tid}.md").write_text(text)
        return tid

    def claim_open(self, peer: str) -> tuple[str, str] | None:
        """Atomically claim the oldest open task for `peer` (supervisor-only; the rename
        is the claim, so two supervisor threads can never grab the same task)."""
        with self._lock:
            opens = sorted((self.root / "queue/open").glob("*.md"))
            if not opens:
                return None
            src = opens[0]
            tid = src.stem
            dst = self.root / "queue/claimed" / f"{peer}--{tid}.md"
            src.rename(dst)
        return tid, dst.read_text()

    def mark_done(self, peer: str, task_id: str) -> None:
        src = self.root / "queue/claimed" / f"{peer}--{task_id}.md"
        if src.exists():
            src.rename(self.root / "queue/done" / src.name)

    def open_count(self) -> int:
        return len(list((self.root / "queue/open").glob("*.md")))

    def _task_count_locked(self) -> int:
        return sum(len(list((self.root / f"queue/{d}").glob("*.md")))
                   for d in ("open", "claimed", "done"))

    # --------------------------------------------------------------- counters
    def counters(self) -> dict[str, int]:
        """Filesystem-derived counts for trajectory metadata (matched-compute analysis)."""
        n = lambda sub: len(list((self.root / sub).glob("*.md")))  # noqa: E731
        log = self.root / "broadcast.log"
        broadcasts = len(log.read_text().splitlines()) if log.exists() else 0
        return {
            "board_gists_posted": n("gists/pending") + n("gists/verified") + n("gists/rejected") + broadcasts,
            "verified_count": n("gists/verified"),
            "rejected_count": n("gists/rejected"),
            "pending_count": n("gists/pending"),
            "constraints_count": n("constraints"),
            "broadcasts": broadcasts,
            "tasks_open": n("queue/open"),
            "tasks_claimed": n("queue/claimed"),
            "tasks_done": n("queue/done"),
            "board_digests_built": self._digests_built,
        }
