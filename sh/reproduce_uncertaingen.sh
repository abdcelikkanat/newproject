#!/usr/bin/env bash
# Check that our code reproduces the UncertainGen paper (arXiv:2509.26116) on the DNABERT-S data: sample the training
# pairs of each seed, then submit one Slurm job per seed, which trains the model with the paper's settings
# (sh/train_uncertaingen.sh) and bins the samples into species (evaluation.evaluate --task dnaberts). Compare the
# results with sh/compare_uncertaingen.sh afterwards.
#
# Run it on the login node from anywhere; the jobs run from the repo root:
#     bash sh/reproduce_uncertaingen.sh               # the seeds below
#     bash sh/reproduce_uncertaingen.sh 1 2           # only these seeds
#     DRY_RUN=1 bash sh/reproduce_uncertaingen.sh     # print the jobs without submitting them
#
# The training pairs of a seed are sampled from the DNABERT-S training file exactly as UncertainGen samples them,
# in one job over that file (sh/sample_dnaberts_pairs.py); the seed jobs wait for it. They are kept, so a later run
# reuses them. Each setting can be overridden as an environment variable, e.g.
# PARTITION=rome bash sh/reproduce_uncertaingen.sh

set -eu

# The DNABERT-S data: train_2m.csv and one folder per species
DATA_DIR=${DATA_DIR:-$HOME/kadir/dataset}
TRAIN_PAIRS_FILE=${TRAIN_PAIRS_FILE:-$DATA_DIR/train_2m.csv}
OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs/uncertaingen}
PAIRS_DIR=${PAIRS_DIR:-$OUTPUT_ROOT/pairs}
# The number of pairs UncertainGen samples out of the two million
MAX_SEQ_NUM=${MAX_SEQ_NUM:-100000}
SPECIES=${SPECIES:-reference,plant,marine}
SAMPLE_IDS=${SAMPLE_IDS:-5,6}
PARTITION=${PARTITION:-naples}
CPUS=${CPUS:-8}
PYTHON=${PYTHON:-$HOME/miniconda3/envs/kum/bin/python}
DRY_RUN=${DRY_RUN:-0}

# The five seeds the paper averages over (Table 2)
DEFAULT_SEEDS=(1 2 3 4 5)
if [ $# -gt 0 ]; then
    SEEDS=( "$@" )
else
    SEEDS=( "${DEFAULT_SEEDS[@]}" )
fi

# Submit from the repo root, which the jobs use as their working folder
cd "$(dirname "$0")/.."

if [ ! -x "$PYTHON" ]; then
    echo "Python interpreter '$PYTHON' not found (set PYTHON)." >&2
    exit 1
fi
if [ ! -f "$TRAIN_PAIRS_FILE" ]; then
    echo "Training pair file '$TRAIN_PAIRS_FILE' not found (set TRAIN_PAIRS_FILE)." >&2
    exit 1
fi
for species in ${SPECIES//,/ }; do
    if [ ! -d "$DATA_DIR/$species" ]; then
        echo "Species folder '$DATA_DIR/$species' not found (set DATA_DIR)." >&2
        exit 1
    fi
done

# The pairs of the seeds that do not have them yet are sampled first, in one pass over the training file
missing_seeds=()
for seed in "${SEEDS[@]}"; do
    if [ ! -f "$PAIRS_DIR/train_seed=${seed}.fasta" ]; then
        missing_seeds+=( "$seed" )
    fi
done

sampling_job=""
if [ ${#missing_seeds[@]} -gt 0 ]; then
    seeds_arg=$(IFS=,; echo "${missing_seeds[*]}")
    cmd=(sbatch --parsable --partition="$PARTITION" --cpus-per-task=2 --mem=16G --time=12:00:00
         --job-name="SAMPLE_DNABERTS_PAIRS" --output="$OUTPUT_ROOT/sample_pairs_%j.out"
         --error="$OUTPUT_ROOT/sample_pairs_%j.err"
         --wrap="cd \"\$SLURM_SUBMIT_DIR\" && $PYTHON sh/sample_dnaberts_pairs.py --input '$TRAIN_PAIRS_FILE' \
--output_dir '$PAIRS_DIR' --seeds '$seeds_arg' --max_seq_num $MAX_SEQ_NUM")

    if [ "$DRY_RUN" = 1 ]; then
        echo "${cmd[*]}"
        sampling_job="SAMPLING_JOB_ID"
    else
        mkdir -p "$OUTPUT_ROOT" "$PAIRS_DIR"
        sampling_job=$("${cmd[@]}")
        echo "Sampling the pairs of the seeds ${seeds_arg}: submitted job $sampling_job"
    fi
else
    echo "The training pairs of every seed are in $PAIRS_DIR already."
fi

for seed in "${SEEDS[@]}"; do

    pairs=$PAIRS_DIR/train_seed=${seed}.fasta
    model_dir=$OUTPUT_ROOT/models
    results_file=$OUTPUT_ROOT/results/seed=${seed}.results

    cmd=(sbatch --parsable --partition="$PARTITION" --cpus-per-task="$CPUS"
         --job-name="REPRODUCE_UNCERTAINGEN_seed=$seed"
         --output="$OUTPUT_ROOT/slurm_seed=${seed}_%j.out" --error="$OUTPUT_ROOT/slurm_seed=${seed}_%j.err")
    # Wait for the pairs of this seed, if they are being sampled
    if [ -n "$sampling_job" ]; then
        cmd+=( --dependency="afterok:$sampling_job" )
    fi
    cmd+=( sh/reproduce_uncertaingen_seed.sh "$pairs" "$model_dir" "$results_file" "$DATA_DIR" "$SPECIES"
           "$SAMPLE_IDS" "$PYTHON" )

    if [ "$DRY_RUN" = 1 ]; then
        echo "${cmd[*]}"
    else
        mkdir -p "$OUTPUT_ROOT" "$model_dir" "$OUTPUT_ROOT/results"
        echo "seed $seed: submitted job $("${cmd[@]}")"
    fi
done
