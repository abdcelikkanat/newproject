#!/usr/bin/env bash
# Check that our code reproduces SemiBin2 (version 2.2.1) on real samples: submit one Slurm job per sample, which trains
# the model with SemiBin2's settings (sh/train_semibin2.sh), bins the contigs as SemiBin2's bin_long does
# (evaluation.evaluate) and runs CheckM2 on the bins. Compare the results with sh/compare_semibin2.sh afterwards.
#
# Run it on the login node from anywhere; the jobs run from the repo root:
#     bash sh/reproduce_semibin2.sh                          # the samples below
#     bash sh/reproduce_semibin2.sh ZymoFecal wwtp_NL-09     # only these samples
#     DRY_RUN=1 bash sh/reproduce_semibin2.sh                # print the jobs without submitting them
#
# The settings below match the SemiBin2 runs in ~/workspace/SemiBin_v2.2.1/sh (run_multiple_samples.sh), which used
# --min-len 3000 for the features, so training and binning only saw contigs of at least 3000 bp. Each of them can be
# overridden as an environment variable, e.g. PARTITION=zen5 bash sh/reproduce_semibin2.sh

set -eu

DATA_DIR=${DATA_DIR:-/projects/dark_science/cs/samples}
OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs}
MIN_CONTIG_LEN=${MIN_CONTIG_LEN:-3000}
PROCESSES_NUM=${PROCESSES_NUM:-16}
PARTITION=${PARTITION:-zen3}
PYTHON_ENV_DIR=${PYTHON_ENV_DIR:-$HOME/.conda/envs/newrepo}
CHECKM2_ENV_DIR=${CHECKM2_ENV_DIR:-$HOME/.conda/envs/checkm2_v1.1.0}
CHECKM2_DB=${CHECKM2_DB:-/databases/checkm2/CheckM2_database/uniref100.KO.1.dmnd}
DRY_RUN=${DRY_RUN:-0}

# ZymoFecal, human gut and wastewater samples with SemiBin2 results in ~/workspace/SemiBin_v2.2.1/sh/outputs
DEFAULT_SAMPLES=(
    "ZymoFecal"
    "RASK00000027MP" "RASK00000062MP" "ASYM00000026MP"
    "wwtp_NL-09" "wwtp_IL-01" "wwtp_US2-26" "wwtp_IN-06" "wwtp_US1-124"
)
if [ $# -gt 0 ]; then
    SAMPLES=( "$@" )
else
    SAMPLES=( "${DEFAULT_SAMPLES[@]}" )
fi

# Submit from the repo root, which the jobs use as their working folder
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

    cmd=(sbatch --parsable --partition="$PARTITION" --cpus-per-task="$PROCESSES_NUM"
         --job-name="REPRODUCE_SEMIBIN2_$sample" --output="$output_dir/slurm_%j.out" --error="$output_dir/slurm_%j.err"
         sh/reproduce_semibin2_sample.sh "$contigs" "$bam" "$output_dir" "$MIN_CONTIG_LEN" "$PROCESSES_NUM"
         "$PYTHON_ENV_DIR" "$CHECKM2_ENV_DIR" "$CHECKM2_DB")

    if [ "$DRY_RUN" = 1 ]; then
        echo "${cmd[*]}"
    else
        mkdir -p "$output_dir"
        echo "$sample: submitted job $("${cmd[@]}")"
    fi
done
