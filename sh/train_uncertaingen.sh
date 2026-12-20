#!/usr/bin/env bash
# Train the model as the UncertainGen paper does (arXiv:2509.26116), on the DNABERT-S training pairs: the mean
# encoder alone for 50 epochs, then the covariance encoder for 25 more epochs, starting from the mean checkpoint.
# These are the settings of sh/train_model.sh of https://github.com/abdcelikkanat/uncertaingen, which are the
# defaults of our training script, so only the ones that differ from the defaults are given below.
# Run it from the repo root.
#
# The #SBATCH lines hold only options that work on any Slurm cluster. Pass the cluster-specific ones
# (partition, account, time limit) to sbatch, since command-line options override these lines:
#     sbatch --partition=<name> sh/train_uncertaingen.sh PAIRS.fasta MODEL_DIR SEED
#     bash sh/train_uncertaingen.sh PAIRS.fasta MODEL_DIR SEED            # without Slurm
#
# Arguments:
#     1: training pairs (fasta, written by sh/sample_dnaberts_pairs.py: a pair is one contig, its two sequences
#        one after the other)
#     2: directory the models are written to
#     3: seed (optional, default 1)
# Environment variables (optional):
#     PYTHON: Python interpreter to use (default: python)
#     DEVICE: cpu, gpu or mps (default: cpu)
#     MEAN_EPOCH, COV_EPOCH: epochs of the two phases (default: 50 and 25)
#
# The model of the covariance phase is the one to evaluate (the k-mer settings and the distance are read from it):
#     python -m evaluation.evaluate --task dnaberts --model_path MODEL_DIR/cov_seed=SEED.model \
#         --data_dir DATA_DIR --species reference,plant,marine --sample_ids 5,6 --output RESULTS
#
#SBATCH --job-name=train_uncertaingen
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G

set -eu

if [ $# -lt 2 ]; then
    echo "Usage: $0 PAIRS.fasta MODEL_DIR [SEED]" >&2
    exit 1
fi
pairs=$1
model_dir=$2
seed=${3:-1}
python=${PYTHON:-python}
device=${DEVICE:-cpu}
mean_epoch=${MEAN_EPOCH:-50}
cov_epoch=${COV_EPOCH:-25}

# Slurm runs a copy of this script, so resolve relative paths from the submit folder
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ ! -f "$pairs" ]; then
    echo "Training pair file '$pairs' not found in $PWD." >&2
    exit 1
fi
mkdir -p "$model_dir"

mean_model="${model_dir}/mean_seed=${seed}.model"
cov_model="${model_dir}/cov_seed=${seed}.model"

# The settings shared by the two phases. The pairs are already sampled, so every contig of the file is used
# (--max_seq_num 0) and each one is split into its two halves, as UncertainGen does.
common_args=(
    --input "$pairs"
    --device "$device"
    --seed "$seed"
    --max_seq_num 0
    --k 4
    --tokenizer_method uncanonical
    --kmer_pseudocount 0
    --out_dim 256
    --num_layers 1
    --hidden_dim 512
    --activation sigmoid
    --neg_sample_per_pos 200
    --loss_name mahalanobis
    --loss_threshold 1.0
    --sampling default
    --batch_size 100000
    --lr 0.001
    --save_every 5
)

# Phase 1: the mean encoder alone
if [ -f "$mean_model" ]; then
    echo "+ The mean model '$mean_model' exists already, so the first phase is skipped."
else
    echo "+ Phase 1/2: training the mean encoder for ${mean_epoch} epochs (seed ${seed})"
    "$python" -m src.model "${common_args[@]}" \
        --output "$mean_model" \
        --strategy mean_only \
        --epoch "$mean_epoch"
fi

# Phase 2: the covariance encoder, starting from the mean encoder of the first phase
echo "+ Phase 2/2: training the covariance encoder for ${cov_epoch} epochs (seed ${seed})"
"$python" -m src.model "${common_args[@]}" \
    --output "$cov_model" \
    --strategy cov_only \
    --epoch "$cov_epoch" \
    --checkpoint "$mean_model"
