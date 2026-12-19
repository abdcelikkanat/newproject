#!/usr/bin/env bash
# One sample of sh/reproduce_semibin2.sh: train the model as SemiBin2 does, bin the contigs as SemiBin2's bin_long
# does, and assess the bins with CheckM2. Submitted by sh/reproduce_semibin2.sh from the repo root; see that script for
# the arguments.
#
#SBATCH --job-name=REPRODUCE_SEMIBIN2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=99G
#SBATCH --time=5-00:00:00

set -eu

if [ $# -ne 8 ]; then
    echo "Usage: $0 CONTIGS BAM OUTPUT_DIR MIN_CONTIG_LEN PROCESSES_NUM PYTHON_ENV_DIR CHECKM2_ENV_DIR CHECKM2_DB" >&2
    exit 1
fi
contigs=$1
bam=$2
output_dir=$3
min_contig_len=$4
processes_num=$5
python_env_dir=$6
checkm2_env_dir=$7
checkm2_db=$8

# The repo root: sh/reproduce_semibin2.sh submits this job from there
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p "$output_dir"

# bedtools, prodigal and hmmsearch are taken from the Python environment
export PATH="$python_env_dir/bin:$PATH"
# Keep torch and numpy within the cores of the job
export OMP_NUM_THREADS=$processes_num MKL_NUM_THREADS=$processes_num

echo "+ $(date) Training ($output_dir/model.pt)"
PYTHON="$python_env_dir/bin/python" bash sh/train_semibin2.sh "$contigs" "$output_dir/model.pt" "$min_contig_len"

echo "+ $(date) Binning ($output_dir/eval)"
"$python_env_dir/bin/python" -m evaluation.evaluate \
    --model_path "$output_dir/model.pt" \
    --contig_file_path "$contigs" \
    --bam_file_path "$bam" \
    --output_dir "$output_dir/eval" \
    --min_contig_len "$min_contig_len"

echo "+ $(date) CheckM2 ($output_dir/checkm2)"
# CheckM2 calls diamond and prodigal from its own environment
PATH="$checkm2_env_dir/bin:$PATH" "$checkm2_env_dir/bin/checkm2" predict \
    -i "$output_dir/eval/bins" -o "$output_dir/checkm2" -x .fa -t "$processes_num" \
    --database_path "$checkm2_db" --force

echo "+ $(date) Completed"
