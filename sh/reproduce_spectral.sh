#!/usr/bin/env bash
# Train the spectral encoder on a sample and follow the bin quality over the epochs: one training job that saves a
# checkpoint every SAVE_EVERY epochs, then a job array that bins each checkpoint and runs CheckM2 on its bins. The
# results of epoch N land in OUTPUT_ROOT/<sample>/epoch_N/checkm2/quality_report.tsv, which
# sh/collect_spectral.sh reads.
#
# Run it on the login node from anywhere; the jobs run from the repo root:
#     bash sh/reproduce_spectral.sh                       # the samples below
#     SKIP_EVALUATION=1 bash sh/reproduce_spectral.sh      # the training alone
#     ARCHITECTURE=fourier bash sh/reproduce_spectral.sh  # the Fourier encoder instead, into sh/outputs_fourier
#     bash sh/reproduce_spectral.sh ZymoFecal             # only this sample
#     DRY_RUN=1 bash sh/reproduce_spectral.sh             # print the jobs without submitting them
#
# The settings match the SemiBin2 runs of sh/reproduce_semibin2.sh where they can be compared (--min-len 3000, 200
# negative pairs per positive), so that the bin quality is comparable with sh/outputs/<sample>/checkm2. Each of them
# can be overridden as an environment variable.
#
# SKIP_TRAINING=1 submits only the evaluation, for checkpoints that are already on disk, and SKIP_EVALUATION=1 only
# the training. Prefer them to chaining the stages: a queue full of jobs waiting on each other for hours is a nuisance
# to the other people on the cluster, and every stage here can be submitted once the one before it has finished.
#
# MEMORY: the evaluation of a sample the size of ZymoFecal peaks near 100 GB, almost all of it in the coverage step,
# so MEM_PER_JOB has to stay well above that: a task given 55G was killed after an hour with 57.6 GB resident, having
# reached the coverage step and no further. The normal QOS limits a user to cpu=864 and no memory at all, so there is
# no aggregate cap to stay under; ARRAY_CONCURRENCY only keeps the queue short for the other people on the cluster.
#
# The first epoch is evaluated on its own, before the others, because it is the one that computes the coverage values
# and the marker genes into OUTPUT_ROOT/<sample>/shared: those read the contigs and the bam file but not the model, so
# the rest of the epochs read them back instead of spending about three hours each computing them again. Two tasks
# that both started before they were there would compute and write them at the same time, which is why the first one
# does not run beside the others. It is given FIRST_MEM, the others MEM_PER_JOB.

set -eu

ARCHITECTURE=${ARCHITECTURE:-spectral}
DATA_DIR=${DATA_DIR:-/projects/dark_science/cs/samples}
OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs_$ARCHITECTURE}
# Read only by --architecture fourier: the bands the power spectrum is pooled into
BAND_NUM=${BAND_NUM:-}
MIN_CONTIG_LEN=${MIN_CONTIG_LEN:-3000}
EPOCHS=${EPOCHS:-50}
SAVE_EVERY=${SAVE_EVERY:-5}
# In-batch negative pairs are capped at the batch size minus one, so reaching SemiBin2's 200 needs a batch above 201
BATCH_SIZE=${BATCH_SIZE:-208}
NEG_PER_POS=${NEG_PER_POS:-200}
WINDOW_LEN=${WINDOW_LEN:-512}
PROCESSES_NUM=${PROCESSES_NUM:-16}
PARTITION=${PARTITION:-zen3}
MEM_PER_JOB=${MEM_PER_JOB:-120G}
TRAIN_MEM=${TRAIN_MEM:-60G}
FIRST_MEM=${FIRST_MEM:-120G}
ARRAY_CONCURRENCY=${ARRAY_CONCURRENCY:-1}
SKIP_TRAINING=${SKIP_TRAINING:-0}
# Submit the training alone, leaving the evaluation to be submitted when the checkpoints are there. The training
# reads a FASTA and writes checkpoints, so it depends on nothing and belongs in a job of its own.
SKIP_EVALUATION=${SKIP_EVALUATION:-0}
# Submit the first epoch alone and leave the rest for later, which is the way to follow the epochs without a queue
# full of waiting jobs: submit the next one yourself once this has finished and written the shared directory.
SKIP_REST=${SKIP_REST:-0}
# The coverage values and the marker genes are read off the contigs and the bam file, never off the model, so the runs
# of different architectures over one sample can share them: point SHARED_ROOT at the directory holding them, for
# instance SHARED_ROOT=sh/outputs_spectral to have a Fourier run read back what the spectral run computed. By default
# each output root keeps its own copy. evaluate.py refuses to read back artefacts computed from anything else.
SHARED_ROOT=${SHARED_ROOT:-}
# A job id to wait for before the training starts, for the rare case where one run really must follow another.
# Leave it empty: chaining jobs fills the queue for everybody else, and nothing here needs it.
DEPENDENCY=${DEPENDENCY:-}
# The Fourier encoder takes about 32 min an epoch against the spectral encoder's 3.7, so 50 epochs need some
# 27 hours: a one-day limit killed a run at about epoch 41. The partitions allow 14 days.
TRAIN_TIME=${TRAIN_TIME:-3-00:00:00}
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
        --mem="$TRAIN_MEM" --time="$TRAIN_TIME" --job-name="${ARCHITECTURE^^}_TRAIN_$sample"
        --output="$output_dir/train_%j.out" --error="$output_dir/train_%j.err"
        sh/reproduce_spectral_train.sh "$contigs" "$output_dir" "$MIN_CONTIG_LEN" "$EPOCHS" "$SAVE_EVERY"
        "$BATCH_SIZE" "$NEG_PER_POS" "$WINDOW_LEN" "$PYTHON_ENV_DIR" "$ARCHITECTURE" "$BAND_NUM")

    if [ -n "$SHARED_ROOT" ]; then
        shared_dir="$SHARED_ROOT/$sample/shared"
    else
        shared_dir="$output_dir/shared"
    fi

    eval_args=(sh/reproduce_spectral_eval.sh "$contigs" "$bam" "$output_dir" "$MIN_CONTIG_LEN" "$PROCESSES_NUM"
        "$PYTHON_ENV_DIR" "$CHECKM2_ENV_DIR:$CHECKM2_DB"
        "$shared_dir")

    # The first epoch alone, computing the shared coverage values and marker genes
    first_cmd=(sbatch --parsable --partition="$PARTITION" --qos=normal --cpus-per-task="$PROCESSES_NUM"
        --mem="$FIRST_MEM" --time="$EVAL_TIME" --job-name="${ARCHITECTURE^^}_EVAL1_$sample"
        --array="${SAVE_EVERY}-${SAVE_EVERY}"
        --output="$output_dir/eval_%A_%a.out" --error="$output_dir/eval_%A_%a.err" "${eval_args[@]}")

    # Then one task per remaining checkpoint, the index being its epoch, a few at a time
    rest_cmd=(sbatch --parsable --partition="$PARTITION" --qos=normal --cpus-per-task="$PROCESSES_NUM"
        --mem="$MEM_PER_JOB" --time="$EVAL_TIME" --job-name="${ARCHITECTURE^^}_EVAL_$sample"
        --array="$((SAVE_EVERY * 2))-${EPOCHS}:${SAVE_EVERY}%${ARRAY_CONCURRENCY}"
        --output="$output_dir/eval_%A_%a.out" --error="$output_dir/eval_%A_%a.err" "${eval_args[@]}")

    if [ "$DRY_RUN" = 1 ]; then
        [ "$SKIP_TRAINING" = 1 ] || echo "${train_cmd[*]}"
        if [ "$SKIP_EVALUATION" != 1 ]; then
            echo "${first_cmd[*]}"
            [ "$SKIP_REST" = 1 ] || echo "${rest_cmd[*]} (--dependency=afterok:<first epoch>)"
        fi
    elif [ "$SKIP_EVALUATION" = 1 ]; then
        mkdir -p "$output_dir"
        train_job=$("${train_cmd[@]}")
        echo "$sample: training job $train_job (evaluation not submitted)"
    else
        mkdir -p "$output_dir"
        if [ -n "$DEPENDENCY" ]; then
            train_cmd=("${train_cmd[@]:0:1}" --dependency=afterany:"$DEPENDENCY" "${train_cmd[@]:1}")
        fi
        if [ "$SKIP_TRAINING" = 1 ]; then
            first_job=$("${first_cmd[@]}")
            echo "$sample: epoch ${SAVE_EVERY} job $first_job (training skipped)"
        else
            train_job=$("${train_cmd[@]}")
            first_job=$("${first_cmd[@]:0:1}" --dependency=afterok:"$train_job" "${first_cmd[@]:1}")
            echo "$sample: training job $train_job, epoch ${SAVE_EVERY} job $first_job"
        fi
        if [ "$SKIP_REST" = 1 ]; then
            echo "$sample: epochs $((SAVE_EVERY * 2)) to ${EPOCHS} not submitted (SKIP_REST)"
        else
            rest_job=$("${rest_cmd[@]:0:1}" --dependency=afterok:"$first_job" "${rest_cmd[@]:1}")
            echo "$sample: evaluation array $rest_job (epochs $((SAVE_EVERY * 2)) to ${EPOCHS}, "\
                 "${ARRAY_CONCURRENCY} at a time)"
        fi
    fi
done
