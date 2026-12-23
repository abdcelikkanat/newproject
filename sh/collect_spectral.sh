#!/usr/bin/env bash
# Read the CheckM2 reports of a spectral run and print the bin quality of each epoch, so that it can be followed over
# the training. Run it on the login node from anywhere, while the evaluation array is still going or after it:
#     bash sh/collect_spectral.sh                     # the samples under OUTPUT_ROOT
#     bash sh/collect_spectral.sh ZymoFecal
#
# HQ: completeness above 90% and contamination below 5%. MQ: completeness of at least 50% and contamination below
# 10%, and not HQ (the definitions used for the other reports of this project).

set -eu

OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs_spectral}

cd "$(dirname "$0")/.."

if [ $# -gt 0 ]; then
    SAMPLES=( "$@" )
else
    SAMPLES=()
    for d in "$OUTPUT_ROOT"/*/; do
        [ -d "$d" ] && SAMPLES+=( "$(basename "$d")" )
    done
fi

for sample in "${SAMPLES[@]}"; do
    echo "== $sample"
    printf "%8s  %5s  %5s  %6s\n" "epoch" "HQ" "MQ" "bins"
    found=0
    for report in $(ls -d "$OUTPUT_ROOT/$sample"/epoch_*/checkm2/quality_report.tsv 2>/dev/null | sort -t_ -k2 -n); do
        epoch=$(echo "$report" | sed 's|.*/epoch_\([0-9]*\)/.*|\1|')
        awk -F'\t' -v epoch="$epoch" '
            NR > 1 {
                completeness = $2 + 0; contamination = $3 + 0
                if (completeness > 90 && contamination < 5) hq++
                else if (completeness >= 50 && contamination < 10) mq++
            }
            END { printf "%8s  %5d  %5d  %6d\n", epoch, hq, mq, NR - 1 }
        ' "$report"
        found=1
    done
    [ "$found" = 0 ] && echo "   (no CheckM2 report yet)"
done
