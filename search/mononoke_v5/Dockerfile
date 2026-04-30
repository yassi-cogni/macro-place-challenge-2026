# Dockerfile for mononoke_v1 — runs OpenEvolve + our evaluator inside a
# container so the host is isolated from anything our LLM-generated code
# might do (filesystem writes, runaway processes, etc.).
#
# Scope: ONE container for the whole evolution run (not per-candidate).
# Candidate isolation is handled by runner.py spawning a subprocess with
# resource.setrlimit caps, INSIDE this container.
#
# Build (from repo root):
#   docker build -t mononoke-v1 -f search/mononoke_v1/Dockerfile .
#
# Run via wrapper:
#   ./search/mononoke_v1/run.sh

# Reuse the same base image the challenge ships, so the macro_place stack
# is exactly compatible with what judges will run.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install the macro_place package + scientific deps from the challenge image.
# We do this BEFORE COPYing source so layer caches survive code edits.
COPY pyproject.toml /tmp/pp/pyproject.toml
COPY requirements.txt /tmp/pp/requirements.txt
RUN pip install \
    "torch>=2.0.0" "numpy>=1.20.0" "matplotlib>=3.5.0" \
    "tqdm>=4.65.0" "absl-py>=1.0.0" \
    "scipy>=1.10.0" \
    "openai>=1.0.0" "pyyaml>=6.0" "dacite>=1.9.2" "flask"

# Workdir is mounted at runtime; no COPY of source code into image.
# This means a new commit doesn't require a rebuild — cheaper iteration.
WORKDIR /work

# Default to bash so the wrapper script can drive the container.
CMD ["bash"]
