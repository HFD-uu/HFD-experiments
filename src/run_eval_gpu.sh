#!/bin/bash
#SBATCH -A berzelius-2026-127
#SBATCH --gpus=1
#SBATCH -C "thin"
#SBATCH -t 1-00:00:00
#SBATCH --output=logs/%j_default.log

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate mfid

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1
export TRANSFORMERS_NO_PROGRESS_BAR=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=/proj/berzelius-vll/shared/model_cache/torch
export HF_HOME=/proj/berzelius-vll/shared/model_cache/huggingface
: "${HUGGING_FACE_HUB_TOKEN:?Set HUGGING_FACE_HUB_TOKEN before running this job}"

echo "Job ID:   $SLURM_JOB_ID"
echo "Node:     $SLURM_NODELIST"
echo "Started:  $(date)"
echo "Model:    $MODEL"
echo "Dataset:  $DATASET"

cd /proj/berzelius-vll/shared/HFD-dev/src
mkdir -p "logs/${DATASET}" "output/${DATASET}"

python -u eval.py \
  --backends "${MODEL}" \
  --h5 "${H5_DIR}/${DATASET}.h5" \
  --device cuda \
  --batch-size 8 \
  --max-images 0 \
  --output-json "output/${DATASET}/${MODEL}.json"

echo "Done: $(date)"
