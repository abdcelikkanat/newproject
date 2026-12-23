#!/usr/bin/env bash
# Train the spectral encoder on a sample and follow the bin quality over the epochs: one training job that saves a
# checkpoint every SAVE_EVERY epochs, then a job array that bins each checkpoint and runs CheckM2 on its bins. The
# results of epoch N land in OUTPUT_ROOT/<sample>/epoch_N/checkm2/quality_report.tsv, which
# sh/collect_spectral.sh reads.
#
# Run it on the login node from anywhere; the jobs run from the repo root:
#     bash sh/reproduce_spectral.sh                       # the samples below
#     bash sh/reproduce_spectral.sh ZymoFecal             # only this sample
#     DRY_RUN=1 bash sh/reproduce_spectral.sh             # print the jobs without submitting them
#
# The settings match the SemiBin2 runs of sh/reproduce_semibin2.sh where they can be compared (--min-len 3000, 200
# negative pairs per positive), so that the bin quality is comparable with sh/outputs/<sample>/checkm2. Each of them
# can be overridden as an environment variable.
#
# MEMORY: this cluster caps the memory of all of a user's running jobs together (QOSMaxMemoryPerUser, 64G at the time
# of writing), so the evaluation array runs ARRAY_CONCURRENCY task at a time and every job stays under it. Raising
# MEM_PER_JOB above the cap has the jobs refused at submission rather than queued.

set -eu

DATA_DIR=${DATA_DIR:-/projects/dark_science/cs/samples}
OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs_spectral}
MIN_CONTIG_LEN=${MIN_CONTIG_LEN:-3000}
EPOCHS=${EPOCHS:-50}
SAVE_EVERY=${SAVE_EVERY:-5}
# In-batch negative pairs are capped at the batch size minus one, so reaching SemiBin2's 200 needs a batch above 201
BATCH_SIZE=${BATCH_SIZE:-208}
NEG_PER_POS=${NEG_PER_POS:-200}
WINDOW_LEN=${WINDOW_LEN:-512}
PROCESSES_NUM=${PROCESSES_NUM:-16}
PARTITION=${PARTITION:-zen3}
MEM_PER_JOB=${MEM_PER_JOB:-60G}
ARRAY_CONCURRENCY=${ARRAY_CONCURRENCY:-1}
TRAIN_TIME=${TRAIN_TIME:-1-00:00:00}
EVAL_TIME=${EVAL_TIME:-12:00:00}
PYTHON_ENV_DIR=${PYTHON_ENV_DIR:-$HOME/.conda/envs/newrepo}
CHECKM2_ENV_DIR=${CHECKM2_ENV_DIR:-$HOME/.conda/envs/checkm2_v1.1.0}
CHECKM2_DB=${CHECKM2_DB:-/databases/checkm2/CheckM2_database/uniref100.KO.1.dmnd}
DRY_RUN=${DRY_RUN:-0}

DEFAULT_SAMPLES=( "ZymoFecal" )
if [ $# -gt 0 ]; then
    SAMPLES=( "$@" )
else
    SAMPLES=( "${DEFAULT_SAMPLES[@]}" )
fi

cd "$(dirname "$0")/.."

for tool in python bedtools hmmsearch; do
    if [ ! -x "$PYTHON_ENV_DIR/bin/$tool" ]; then
        echo "$tool not found in $PYTHON_ENV_DIR/bin (set PYTHON_ENV_DIR)." >&2
        exit 1
    fi
done
if [ ! -x "$CHECKM2_ENV_DIR/bin/checkm2" ]; then
    echo "checkm2 not found in $CHECKM2_ENV_DIR/bin (set CHECKM2_ENV_DIR)." >&2
    exit 1
fi

for sample in "${SAMPLES[@]}"; do

    contigs=$DATA_DIR/$sample/contigs.fasta
    bam=$DATA_DIR/$sample/1-NP.bam
    output_dir=$OUTPUT_ROOT/$sample
    for f in "$contigs" "$bam"; do
        if [ ! -f "$f" ]; then
            echo "$f not found, skipping $sample." >&2
            continue 2
        fi
    done

    train_cmd=(sbatch --parsable --partition="$PARTITION" --qos=normal --cpus-per-task="$PROCESSES_NUM"
        --mem="$MEM_PER_JOB" --time="$TRAIN_TIME" --job-name="SPECTRAL_TRAIN_$sample"
        --output="$output_dir/train_%j.out" --error="$output_dir/train_%j.err"
        sh/reproduce_spectral_train.sh "$contigs" "$output_dir" "$MIN_CONTIG_LEN" "$EPOCHS" "$SAVE_EVERY"
        "$BATCH_SIZE" "$NEG_PER_POS" "$WINDOW_LEN" "$PYTHON_ENV_DIR")

    # One task per checkpoint, the index being its epoch, run after the training and a few at a time
    eval_cmd=(sbatch --parsable --partition="$PARTITION" --qos=normal --cpus-per-task="$PROCESSES_NUM"
        --mem="$MEM_PER_JOB" --time="$EVAL_TIME" --job-name="SPECTRAL_EVAL_$sample"
        --array="${SAVE_EVERY}-${EPOCHS}:${SAVE_EVERY}%${ARRAY_CONCURRENCY}"
        --output="$output_dir/eval_%A_%a.out" --error="$output_dir/eval_%A_%a.err"
        sh/reproduce_spectral_eval.sh "$contigs" "$bam" "$output_dir" "$MIN_CONTIG_LEN" "$PROCESSES_NUM"
        "$PYTHON_ENV_DIR" "$CHECKM2_ENV_DIR:$CHECKM2_DB")

    if [ "$DRY_RUN" = 1 ]; then
        echo "${train_cmd[*]}"
        echo "${eval_cmd[*]} (--dependency=afterok:<training job>)"
    else
        mkdir -p "$output_dir"
        train_job=$("${train_cmd[@]}")
        eval_job=$("${eval_cmd[@]:0:1}" --dependency=afterok:"$train_job" "${eval_cmd[@]:1}")
        echo "$sample: training job $train_job, evaluation array $eval_job (epochs ${SAVE_EVERY} to ${EPOCHS})"
    fi
done
