#!/usr/bin/env bash
set -e
export PATH="$HOME/.opencode/bin:$PATH"
opencode --version >/dev/null 2>&1 || curl -fsSL https://opencode.ai/install 2>/dev/null | bash >/dev/null 2>&1
export PATH="$HOME/.opencode/bin:$PATH"
pip install -q datasets huggingface_hub >/dev/null 2>&1 || true
cd /work
python modal_app/diag_stream.py
