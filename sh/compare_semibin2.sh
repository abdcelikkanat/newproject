#!/usr/bin/env bash
# Compare the results of sh/reproduce_semibin2.sh with SemiBin2's: the number of must-link (positive) pairs used in
# training, and the number of bins, high-quality (HQ) and medium-quality (MQ) bins according to CheckM2.
#     HQ: completeness > 90% and contamination < 5%
#     MQ: completeness >= 50% and contamination < 10%, and not HQ
#
#     bash sh/compare_semibin2.sh                       # every sample in sh/outputs
#     bash sh/compare_semibin2.sh ZymoFecal wwtp_NL-09  # only these samples
#
# Environment variables (optional):
#     OUTPUT_ROOT:   outputs of sh/reproduce_semibin2.sh (default: sh/outputs)
#     SEMIBIN2_ROOT: outputs of SemiBin2 (default: ~/workspace/SemiBin_v2.2.1/sh/outputs)

set -eu

cd "$(dirname "$0")/.."
OUTPUT_ROOT=${OUTPUT_ROOT:-sh/outputs}
SEMIBIN2_ROOT=${SEMIBIN2_ROOT:-$HOME/workspace/SemiBin_v2.2.1/sh/outputs}

if [ $# -gt 0 ]; then
    SAMPLES=( "$@" )
else
    SAMPLES=()
    for d in "$OUTPUT_ROOT"/*/; do
        [ -d "$d" ] && SAMPLES+=( "$(basename "$d")" )
    done
fi

# Print "bins HQ MQ" for a CheckM2 quality report, or "- - -" if it does not exist
count_bins() {
    if [ ! -f "$1" ]; then
        echo "- - -"
        return
    fi
    awk -F'\t' '
        NR == 1 { for (i = 1; i <= NF; i++) { if ($i == "Completeness") c = i; if ($i == "Contamination") x = i }; next }
        { n++; if ($c > 90 && $x < 5) hq++; else if ($c >= 50 && $x < 10) mq++ }
        END { print n + 0, hq + 0, mq + 0 }
    ' "$1"
}

# Print the last number of the last line matching a pattern in the given files, or "-"
last_number() {
    local pattern=$1
    shift
    local value
    value=$(cat "$@" 2>/dev/null | grep -E "$pattern" | tail -1 | grep -oE '[0-9]+' | tail -1 || true)
    echo "${value:--}"
}

printf "%-16s | %10s %10s | %6s %6s | %5s %5s | %5s %5s\n" \
    "" "must-link" "" "bins" "" "HQ" "" "MQ" ""
printf "%-16s | %10s %10s | %6s %6s | %5s %5s | %5s %5s\n" \
    "sample" "SemiBin2" "ours" "SB2" "ours" "SB2" "ours" "SB2" "ours"
for sample in "${SAMPLES[@]}"; do
    read -r sb_bins sb_hq sb_mq <<< "$(count_bins "$SEMIBIN2_ROOT/$sample/checkm2/quality_report.tsv")"
    read -r our_bins our_hq our_mq <<< "$(count_bins "$OUTPUT_ROOT/$sample/checkm2/quality_report.tsv")"
    sb_ml=$(last_number "Number of must-link pairs" "$SEMIBIN2_ROOT/$sample/train/SemiBinRun.log")
    our_ml=$(last_number "positive pairs were constructed" "$OUTPUT_ROOT/$sample"/slurm_*.out)
    printf "%-16s | %10s %10s | %6s %6s | %5s %5s | %5s %5s\n" \
        "$sample" "$sb_ml" "$our_ml" "$sb_bins" "$our_bins" "$sb_hq" "$our_hq" "$sb_mq" "$our_mq"
done
