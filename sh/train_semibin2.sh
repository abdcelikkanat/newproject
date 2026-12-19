#!/usr/bin/env bash
# Train the model as SemiBin2 trains its self-supervised model for long reads
# (SemiBin/self_supervised_model.py:train_self). Run it from the repo root.
#
# The #SBATCH lines hold only options that work on any Slurm cluster. Pass the cluster-specific ones
# (partition, account, time limit) to sbatch, since command-line options override these lines:
#     sbatch --partition=<name> sh/train_semibin2.sh CONTIGS.fasta MODEL_PATH
#     bash sh/train_semibin2.sh CONTIGS.fasta MODEL_PATH            # without Slurm
#
# Arguments:
#     1: contigs (fasta)
#     2: output model path
#     3: minimum contig length (optional). By default, SemiBin2's --min-len rule: 2500 bp if the contigs of
#        1000-2500 bp make up at least 5% of the assembly, 1000 bp otherwise.
# Environment variables (optional):
#     PYTHON: Python interpreter to use (default: python)
#     DEVICE: cpu, gpu or mps (default: cpu)
#
# Evaluate the model (the k-mer settings and the distance are read from the model file):
#     python -m evaluation.evaluate --model_path MODEL_PATH --contig_file_path CONTIGS.fasta --bam_file_path BAM \
#         --output_dir OUTPUT_DIR --min_contig_len MIN_LEN
#
#SBATCH --job-name=train_semibin2
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G

set -eu

if [ $# -lt 2 ]; then
    echo "Usage: $0 CONTIGS.fasta MODEL_PATH [MIN_CONTIG_LEN]" >&2
    exit 1
fi
contigs=$1
model_path=$2
python=${PYTHON:-python}
device=${DEVICE:-cpu}

# Slurm runs a copy of this script, so resolve relative paths from the submit folder
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ ! -f "$contigs" ]; then
    echo "Contig file '$contigs' not found in $PWD." >&2
    exit 1
fi

# SemiBin2's minimum contig length (SemiBin/utils.py), unless it is given
if [ $# -ge 3 ]; then
    min_contig_len=$3
else
    min_contig_len=$(awk '
        /^>/ { if (len) add(len); len = 0; next }
        { len += length($0) }
        END { if (len) add(len); print (short / total < 0.05) ? 1000 : 2500 }
        function add(l) { total += l; if (l >= 1000 && l <= 2500) short += l }
    ' "$contigs")
fi
echo "Minimum contig length: $min_contig_len bp"

"$python" -m src.model \
    --input "$contigs" \
    --output "$model_path" \
    --device "$device" \
    --sampling semibin2 \
    --min_contig_len "$min_contig_len" \
    --max_seq_num 0 \
    --k 4 \
    --tokenizer_method canonical \
    --kmer_pseudocount 1e-5 \
    --out_dim 100 \
    --num_layers 2 \
    --hidden_dim 512 \
    --activation leaky_relu \
    --loss_name bern_hinge_squared \
    --strategy mean_only \
    --epoch 15 \
    --batch_size 2048 \
    --drop_last_batch 1 \
    --lr 0.001 \
    --lr_decay 0.9 \
    --workers 0
