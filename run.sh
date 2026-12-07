#!/usr/bin/env bash
# One command: ./run.sh        (Windows: use Git Bash or WSL, or run the python lines inside by hand)
# Default 12 min training per model: 2 scenarios x 2 models = about 50 min total on an RTX 4050 laptop.
# Quick smoke test: ./run.sh 1
set -e
MIN=${1:-12}
python -m venv .venv 2>/dev/null || true
. .venv/bin/activate 2>/dev/null || . .venv/Scripts/activate
pip install -q numpy matplotlib
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
mkdir -p results
python ofdm_ce.py --scenario dense  --minutes "$MIN" --seeds 3 2>&1 | tee results/dense_log.txt
python ofdm_ce.py --scenario sparse --minutes "$MIN" --seeds 3 2>&1 | tee results/sparse_log.txt
nvidia-smi > results/gpu_info.txt 2>&1 || true
echo "DONE. Send back: results/dense/ber_plot.png, results/sparse/ber_plot.png, results/*/results.json, results/*_log.txt, results/gpu_info.txt"
