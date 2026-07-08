"""Diagnostic: stage one capsule and run OpenCode with LIVE streamed logs.

Run inside the arm64 bio container. Streams `opencode run --print-logs` to
/work/diag_stream.log (visible on the host via the bind mount) so we can watch, in
real time, whether the agent is progressing, looping, or emitting a final <answer>.
"""
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/work/modal_app")
from harness import resolve_capsule, _stage_workdir, MODEL  # noqa: E402
from prompts import build_system_prompt, build_task_prompt  # noqa: E402

QID = os.environ.get("QID", "bix-1-q1")
cap = resolve_capsule(QID, Path("/work/data/capsules"))
wd = Path(f"/tmp/diag/{QID}")
_stage_workdir(wd, cap["local_dir"], build_system_prompt())
task = build_task_prompt(cap["question"])

env = dict(os.environ)
env.setdefault("OPENCODE_CONFIG", "/work/modal_app/opencode.json")
logf = open("/work/diag_stream.log", "w", buffering=1)
print(f"staging {QID} -> {wd}; streaming to /work/diag_stream.log", flush=True)
p = subprocess.Popen(
    ["opencode", "run", "--auto", "--print-logs", "-m", MODEL, task],
    cwd=str(wd), env=env, stdout=logf, stderr=subprocess.STDOUT, text=True,
)
print("opencode PID", p.pid, flush=True)
rc = p.wait()
print("opencode exit", rc, flush=True)
# did a notebook get produced/executed?
nb = wd / "notebook.ipynb"
print("notebook exists:", nb.exists(), "size:", nb.stat().st_size if nb.exists() else 0, flush=True)
