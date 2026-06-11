#!/bin/bash
#SBATCH --job-name=get_data_from_WSI
#SBATCH --account=PDE0022
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --partition=nextgen
#SBATCH --array=1-763%40
#SBATCH --output=osc_output/report_%A_%a.out
#SBATCH --error=osc_output/report_%A_%a.err

set -euo pipefail

cd /fs/ess/PDE0022/jiaxiang/MIL

mkdir -p osc_output

PATIENT_ID=$(printf "%03d" "${SLURM_ARRAY_TASK_ID}")

echo "SLURM_JOB_ID: ${SLURM_JOB_ID}"
echo "SLURM_ARRAY_JOB_ID: ${SLURM_ARRAY_JOB_ID}"
echo "SLURM_ARRAY_TASK_ID: ${SLURM_ARRAY_TASK_ID}"
echo "PATIENT_ID: ${PATIENT_ID}"

uv run get_data_from_WSI.py --patient_id "${PATIENT_ID}"