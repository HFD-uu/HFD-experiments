#!/bin/bash

DATASETS=(noise blur erosion dilation rotation overtext)

GPU_MODELS=(
    inceptionv3 dinov3 hwd
    trocr-base trocr-large trocr-riksarkivet
    attnHTR-general attnHTR-general-sensitive
    attnHTR-iam attnHTR-iam-sensitive
    attnHTR-imgur5k attnHTR-imgur5k-sensitive
)
CPU_MODELS=(pixel)
ALL_MODELS=("${GPU_MODELS[@]}" "${CPU_MODELS[@]}")

H5_DIR="/proj/berzelius-vll/shared/HFD-dev/data/degraded_SaintGall"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

is_cpu_model() {
    for m in "${CPU_MODELS[@]}"; do [[ "$m" == "$1" ]] && return 0; done
    return 1
}

submit() {
    local MODEL=$1 DATASET=$2
    local SCRIPT
    is_cpu_model "$MODEL" && SCRIPT="${SCRIPT_DIR}/run_eval_cpu.sh" || SCRIPT="${SCRIPT_DIR}/run_eval_gpu.sh"
    mkdir -p "logs/${DATASET}" "output/${DATASET}"
    OUTPUT=$(sbatch \
        --output="logs/${DATASET}/%j_${MODEL}.log" \
        --export=ALL,MODEL="${MODEL}",DATASET="${DATASET}",H5_DIR="${H5_DIR}" \
        "${SCRIPT}" 2>&1)
    if [[ $? -eq 0 ]]; then
        printf "  %-45s on %-10s → job %s\n" "$MODEL" "$DATASET" "${OUTPUT##* }"
    else
        printf "  %-45s on %-10s → FAILED: %s\n" "$MODEL" "$DATASET" "$OUTPUT"
    fi
}

PS3=$'\n> '

echo ""
echo "Mode:"
select MODE in "dataset → backend" "backend → dataset"; do
    [[ -n "$MODE" ]] && break
done

echo ""
if [[ "$MODE" == "dataset → backend" ]]; then
    echo "Dataset:"
    select CHOICE in "all" "${DATASETS[@]}"; do
        [[ -n "$CHOICE" ]] && break
    done
    [[ "$CHOICE" == "all" ]] && SELECTED_DATASETS=("${DATASETS[@]}") || SELECTED_DATASETS=("$CHOICE")

    echo ""
    echo "Backend:"
    select CHOICE in "all" "${ALL_MODELS[@]}"; do
        [[ -n "$CHOICE" ]] && break
    done
    [[ "$CHOICE" == "all" ]] && SELECTED_MODELS=("${ALL_MODELS[@]}") || SELECTED_MODELS=("$CHOICE")
else
    echo "Backend:"
    select CHOICE in "all" "${ALL_MODELS[@]}"; do
        [[ -n "$CHOICE" ]] && break
    done
    [[ "$CHOICE" == "all" ]] && SELECTED_MODELS=("${ALL_MODELS[@]}") || SELECTED_MODELS=("$CHOICE")

    echo ""
    echo "Dataset:"
    select CHOICE in "all" "${DATASETS[@]}"; do
        [[ -n "$CHOICE" ]] && break
    done
    [[ "$CHOICE" == "all" ]] && SELECTED_DATASETS=("${DATASETS[@]}") || SELECTED_DATASETS=("$CHOICE")
fi

N=$(( ${#SELECTED_DATASETS[@]} * ${#SELECTED_MODELS[@]} ))
echo ""
echo "Submitting ${N} job(s)..."

for DATASET in "${SELECTED_DATASETS[@]}"; do
    for MODEL in "${SELECTED_MODELS[@]}"; do
        submit "$MODEL" "$DATASET"
    done
done
