#!/usr/bin/env bash
# Bin one checkpoint of a spectral run and assess the bins with CheckM2, so that the bin quality can be followed over
# the epochs. Submitted by sh/reproduce_spectral.sh as a job array whose index is the epoch of the checkpoint, after
# the training job it depends on.
#
#SBATCH --job-name=SPECTRAL_EVAL
#SBATCH --nodes=1
#SBATCH --ntasks=1

set -eu

if [ $# -ne 8 ]; then
    echo "Usage: $0 CONTIGS BAM OUTPUT_DIR MIN_CONTIG_LEN PROCESSES_NUM PYTHON_ENV_DIR CHECKM2_ENV_DIR:CHECKM2_DB" \
         "SHARED_DIR" >&2
    exit 1
fi
contigs=$1
bam=$2
output_dir=$3
min_contig_len=$4
processes_num=$5
python_env_dir=$6
checkm2_env_dir=${7%%:*}
checkm2_db=${7#*:}
shared_dir=$8

# The array index is the epoch of the checkpoint to bin
epoch=${SLURM_ARRAY_TASK_ID:?This script is submitted as a job array over the epochs}
checkpoint="$output_dir/model.pt.epoch_${epoch}.checkpoint"
epoch_dir="$output_dir/epoch_${epoch}"

cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [ ! -f "$checkpoint" ]; then
    echo "$checkpoint not found: the training saved no checkpoint for epoch $epoch." >&2
    exit 1
fi
mkdir -p "$epoch_dir"

# bedtools, prodigal and hmmsearch are taken from the Python environment
export PATH="$python_env_dir/bin:$PATH"
export OMP_NUM_THREADS=$processes_num MKL_NUM_THREADS=$processes_num

# The coverage values and the marker genes are the same for every epoch of this sample, and for every architecture
# trained on it, so they are kept in one directory and computed by whichever task runs first. evaluate.py refuses to
# read them back unless the contigs, the bam file and the settings they were computed from are the same. Two tasks that both found it empty would
# compute and write them at the same time, so the submitter runs one task alone before the rest.
echo "+ $(date) Binning epoch $epoch ($epoch_dir/eval)"
"$python_env_dir/bin/python" -m evaluation.evaluate \
    --model_path "$checkpoint" \
    --contig_file_path "$contigs" \
    --bam_file_path "$bam" \
    --output_dir "$epoch_dir/eval" \
    --shared_dir "$shared_dir" \
    --num_process "$processes_num" \
    --min_contig_len "$min_contig_len"

echo "+ $(date) CheckM2 epoch $epoch ($epoch_dir/checkm2)"
PATH="$checkm2_env_dir/bin:$PATH" "$checkm2_env_dir/bin/checkm2" predict \
    -i "$epoch_dir/eval/bins" -o "$epoch_dir/checkm2" -x .fa -t "$processes_num" \
    --database_path "$checkm2_db" --force

echo "+ $(date) Completed epoch $epoch"
