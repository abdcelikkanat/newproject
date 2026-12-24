#!/usr/bin/env bash
# Train the spectral or the Fourier encoder on one sample, saving a checkpoint every 'save_every' epochs. Both read
# the k-mers of a window in their order and pool over the windows of a contig half, so they take the same arguments;
# --band_num is read only by the Fourier one. Submitted by
# sh/reproduce_spectral.sh from the repo root; see that script for the arguments, and
# notes/attention_model.tex and the notes of the papers repository for the model.
#
#SBATCH --job-name=SPECTRAL_TRAIN
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -eu

if [ $# -ne 11 ]; then
    echo "Usage: $0 CONTIGS OUTPUT_DIR MIN_CONTIG_LEN EPOCHS SAVE_EVERY BATCH_SIZE NEG_PER_POS WINDOW_LEN" \
         "PYTHON_ENV_DIR ARCHITECTURE BAND_NUM" >&2
    exit 1
fi
contigs=$1
output_dir=$2
min_contig_len=$3
epochs=$4
save_every=$5
batch_size=$6
neg_per_pos=$7
window_len=$8
python_env_dir=$9
architecture=${10}
band_num=${11}

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p "$output_dir"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}

echo "+ $(date) Training ($output_dir/model.pt)"
# --architecture spectral turns on --pairing half and --in_batch_negatives: the positive pair is the two halves of a
# contig, each read through its windows, and the negative pairs are built out of the embeddings of the batch, so
# --neg_sample_per_pos costs rows in the loss rather than fragments to encode. It is capped at --batch_size minus one.
# -u so the per-epoch loss reaches the log while the job runs: block-buffered, a cancelled job loses it all
"$python_env_dir/bin/python" -u -m src.model \
    --input "$contigs" \
    --output "$output_dir/model.pt" \
    --architecture "$architecture" \
    --tokenizer_method uncanonical \
    --strategy mean_only \
    --window_len "$window_len" \
    ${band_num:+--band_num "$band_num"} \
    --windows_per_half 32 \
    --d_model 128 \
    --out_dim 256 \
    --neg_sample_per_pos "$neg_per_pos" \
    --batch_size "$batch_size" \
    --epoch "$epochs" \
    --save_every "$save_every" \
    --min_contig_len "$min_contig_len" \
    --max_seq_num 0 \
    --device cpu

echo "+ $(date) Completed"
