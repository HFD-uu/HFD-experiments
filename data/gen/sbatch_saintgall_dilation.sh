#!/bin/bash
#SBATCH -A berzelius-2026-127
#SBATCH --partition=berzelius-cpu
#SBATCH -t 1-00:00:00
#SBATCH --output=../logs/saintgall_%j_dilation.log

module load Miniforge3/24.7.1-2-hpc1-bdist
mamba activate mfid

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Started: $(date)"

python -u dataset_gen.py --type dilation

echo "Done: $(date)"
