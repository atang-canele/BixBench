"""Modal x86 image reproducing the BixBench notebook-execution environment.

The upstream sandbox image `futurehouse/bixbench:aviary-notebook-env` is arm64-only
and Modal runs x86-64 only, so we cannot use it directly. Instead we rebuild the
same conda scientific stack (Python + R + bioinformatics) on linux-64 from the
`--from-history` export captured off the arm64 image (modal_app/environment.from-history.yml),
letting conda re-solve dependencies for x86. We also bake in the OpenCode CLI, which
is the agent harness that runs *inside* this image.
"""
from __future__ import annotations

from pathlib import Path

import modal
import yaml

_HERE = Path(__file__).parent
_SPEC = _HERE / "environment.from-history.yml"

# conda-infrastructure / env-management packages that micromamba provides itself
# or that our execution image doesn't need. Everything else (the science + R + bio
# stack) is reproduced.
_DROP = {
    "conda", "conda-content-trust", "conda-libmamba-solver", "conda-anaconda-tos",
    "menuinst", "anaconda-anon-usage", "mamba", "udocker", "archspec",
}


def _packages() -> list[str]:
    spec = yaml.safe_load(_SPEC.read_text())
    pkgs: list[str] = []
    for dep in spec["dependencies"]:
        if not isinstance(dep, str):
            continue  # skip a nested pip: block if present
        name = dep.split("=", 1)[0].strip().lower()
        if name in _DROP:
            continue
        pkgs.append(dep.replace("==", "=").strip())  # normalize pip-style pins
    return pkgs


# conda-forge + bioconda cover the bioconductor-*/gseapy/pydeseq2/CLI-tool packages;
# the from-history channel list (anaconda defaults) does not, so we set channels here.
CHANNELS = ["conda-forge", "bioconda"]

image = (
    modal.Image.micromamba(python_version="3.12")
    .micromamba_install(*_packages(), channels=CHANNELS)
    # OpenCode CLI (the agent harness). Install script drops a binary on PATH.
    .apt_install("curl", "git", "unzip")
    .run_commands(
        "curl -fsSL https://opencode.ai/install | bash",
        # install script targets ~/.opencode/bin; expose it on PATH for all users
        "ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode || true",
    )
    # python-side helpers the in-container harness needs (capsule download + notebook IO).
    # Install via micromamba (NOT pip): the micromamba base env python has no pip module,
    # and this is a separate layer so the big install above stays cache-hit on rebuild.
    # (also (re)assert pip so the agent can pip-install at runtime if it needs to.)
    .micromamba_install("datasets", "huggingface_hub", "pip", channels=CHANNELS)
    # NOTE: the modal_app dir (harness.py, prompts.py, emit_trajectory.py, opencode.json)
    # is mounted at /root/app by app.py via add_local_dir; harness._run_opencode defaults
    # OPENCODE_CONFIG to its own dir, so no separate config file-add is needed here.
)

if __name__ == "__main__":
    # `python modal_app/image.py` prints the resolved package list for inspection.
    for p in _packages():
        print(p)
