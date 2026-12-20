#!/usr/bin/env bash
# One seed of sh/reproduce_uncertaingen.sh: train the model as the UncertainGen paper does (the mean encoder, then
# the covariance encoder) and bin the DNABERT-S samples into species with it. Submitted by
# sh/reproduce_uncertaingen.sh from the repo root; see that script for the arguments.
#
#SBATCH --job-name=REPRODUCE_UNCERTAINGEN
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00

set -eu

if [ $# -ne 7 ]; then
    echo "Usage: $0 PAIRS_FASTA MODEL_DIR RESULTS_FILE DATA_DIR SPECIES SAMPLE_IDS PYTHON" >&2
    exit 1
fi
pairs=$1
model_dir=$2
results_file=$3
data_dir=$4
species=$5
sample_ids=$6
python=$7

# The seed is in the name of the pair file (train_seed=N.fasta)
seed=$(basename "$pairs" .fasta)
seed=${seed#train_seed=}

# The repo root: sh/reproduce_uncertaingen.sh submits this job from there
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p "$model_dir" "$(dirname "$results_file")"

# Keep torch and numpy within the cores of the job
threads=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads

echo "+ $(date) Training (seed $seed, $model_dir)"
PYTHON="$python" bash sh/train_uncertaingen.sh "$pairs" "$model_dir" "$seed"

echo "+ $(date) Binning the DNABERT-S samples into species ($results_file)"
"$python" -m evaluation.evaluate \
    --task dnaberts \
    --model_path "$model_dir/cov_seed=${seed}.model" \
    --data_dir "$data_dir" \
    --species "$species" \
    --sample_ids "$sample_ids" \
    --output "$results_file"

echo "+ $(date) Completed"
