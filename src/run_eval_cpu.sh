#!/bin/bash
#SBATCH -A berzelius-2026-127
#SBATCH -p berzelius-cpu
#SBATCH -t 0-04:00:00
#SBATCH --output=logs/%j_default.log

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate mfid

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TORCH_HOME=/proj/berzelius-vll/shared/model_cache/torch
export HF_HOME=/proj/berzelius-vll/shared/model_cache/huggingface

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
  --device cpu \
  --max-images 0 \
  --output-json "output/${DATASET}/${MODEL}.json"

echo "Done: $(date)"
