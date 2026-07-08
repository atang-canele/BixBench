#!/usr/bin/env bash
# In-container smoke: run one BixBench capsule through the OpenCode harness inside the
# arm64 notebook image (which has the full R/DESeq2/scanpy bio stack). Faithful local
# validation of the happy path before the Modal x86 run.
set -e
echo "=== installing opencode in container ==="
curl -fsSL https://opencode.ai/install 2>/dev/null | bash >/dev/null 2>&1 || true
export PATH="$HOME/.opencode/bin:$PATH"
opencode --version || { echo "opencode install FAILED"; exit 1; }
echo "=== pip deps (datasets/hf) ==="
pip install -q datasets huggingface-hub >/dev/null 2>&1 || pip install datasets huggingface-hub 2>&1 | tail -2
export OPENCODE_CONFIG=/work/modal_app/opencode.json
cd /work
echo "=== running capsule ${QID:-bix-1-q1} (arm64 bio stack) ==="
python modal_app/run_local.py --question_ids "${QID:-bix-1-q1}" --run_id incontainer-smoke --timeout 780
