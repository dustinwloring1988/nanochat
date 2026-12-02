#!/bin/bash
set -e

# Single-GPU experiment script (derived from runs/speedrun.sh) for fast iteration.
# Runs 1000 pretraining steps, 500 SFT steps, then evaluations on one GPU.

# 1) Example launch (simplest):
# bash runs/experiment.sh
# NANOCHAT_DEPTH=16 NANOCHAT_DEVICE_BATCH_SIZE=8 bash runs/experiment.sh
# 2) Example launch in a screen session:
# screen -L -Logfile runs/experiment.log -S experiment bash runs/experiment.sh
# 3) Example launch with wandb logging:
# WANDB_RUN=exp1 screen -L -Logfile runs/experiment.log -S experiment bash runs/experiment.sh

# Default intermediate artifacts directory is in ~/.cache/nanochat
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_FLASH_ATTN="${NANOCHAT_FLASH_ATTN:-fa2}"
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p "$NANOCHAT_BASE_DIR"

DEPTH="${NANOCHAT_DEPTH:-12}"
DEVICE_BATCH_SIZE="${NANOCHAT_DEVICE_BATCH_SIZE:-16}"
MODEL_TAG="d${DEPTH}"

# Compiled unchunked cross-entropy is faster at the tested d16 microbatch size.
DEFAULT_CE_CHUNK_SIZE=4096
if [[ "$DEPTH" == 16 && "$DEVICE_BATCH_SIZE" == 8 ]]; then
    DEFAULT_CE_CHUNK_SIZE=0
fi
CE_CHUNK_SIZE="${NANOCHAT_CE_CHUNK_SIZE:-$DEFAULT_CE_CHUNK_SIZE}"

# -----------------------------------------------------------------------------
# Python venv setup with uv

# install uv (if not already installed)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# create a Linux virtual environment (avoid Windows .venv collisions and slow /mnt/c venvs on WSL)
if [ -n "$UV_PROJECT_ENVIRONMENT" ]; then
    VENV_DIR="$UV_PROJECT_ENVIRONMENT"
elif [ -d ".venv/Scripts" ] || grep -qi microsoft /proc/version 2>/dev/null; then
    VENV_DIR="$NANOCHAT_BASE_DIR/venvs/nanochat-gpu"
    export UV_PROJECT_ENVIRONMENT="$VENV_DIR"
else
    VENV_DIR=".venv"
fi
[ -f "$VENV_DIR/bin/activate" ] || uv venv "$VENV_DIR"
# install the repo dependencies
uv sync --extra gpu --frozen
# activate venv so that `python` uses the project's venv instead of system python
source "$VENV_DIR/bin/activate"

# -----------------------------------------------------------------------------
# wandb setup
if [ -z "$WANDB_RUN" ]; then
    # by default use "dummy" : it's handled as a special case, skips logging to wandb
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Tokenizer

# Download the first ~2B characters of pretraining dataset (8 shards * ~250M chars)
python -m nanochat.dataset -n 8
# Kick off downloading up to 16 shards in the background (~4B chars, plenty for 1000 d12 steps + val)
python -m nanochat.dataset -n 16 &
DATASET_DOWNLOAD_PID=$!
# train the tokenizer with vocab size 2**15 = 32768 on ~2B characters of data
python -m scripts.tok_train
# evaluate the tokenizer (report compression ratio etc.)
python -m scripts.tok_eval

# -----------------------------------------------------------------------------
# Base model (pretraining)
echo "Waiting for dataset download to complete..."
wait $DATASET_DOWNLOAD_PID

# Pretrain on 1 GPU for 1000 steps
python -m scripts.base_train --depth="$DEPTH" --num-iterations=1000 --device-batch-size="$DEVICE_BATCH_SIZE" --fp8 --ce-chunk-size="$CE_CHUNK_SIZE" --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --model-tag="$MODEL_TAG" --run="$WANDB_RUN"

# -----------------------------------------------------------------------------
# SFT (teach the model conversation special tokens, tool use, multiple choice)

# run SFT for 500 steps and eval at the end
python -m scripts.chat_sft --model-tag="$MODEL_TAG" --num-iterations=500 --eval-every=-1 --chatcore-every=-1 --run="$WANDB_RUN"

# Evaluate both checkpoints after training
# evaluate the base model: CORE metric, BPB on train/val, and draw samples
python -m scripts.base_eval --model-tag="$MODEL_TAG" --device-batch-size="$DEVICE_BATCH_SIZE"
python -m scripts.chat_eval -i sft --model-tag="$MODEL_TAG"

# chat with the model over CLI! Leave out the -p to chat interactively
# python -m scripts.chat_cli -p "Why is the sky blue?"
