#!/usr/bin/env bash
# Create the environment used by the paper's experiments (Linux, CUDA GPU).
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python3 -m venv envs/nonsense
envs/nonsense/bin/python -m pip install --upgrade pip
envs/nonsense/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
envs/nonsense/bin/python -m pip install -r requirements.txt -e .
