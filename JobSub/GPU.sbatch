#!/bin/bash

#SBATCH --job-name=JAXNS         # Your task name
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --ntasks=1
#SBATCH --mem=32000MB
#SBATCH --time=02:00:00          # walltime (Max=24hr for GPU)
#SBATCH --account=aero_research_rigas
#SBATCH --mail-type=ALL
#SBATCH --mail-user=adm226@ic.ac.uk
#SBATCH --output=%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate jax

WORKDIR="$HOME/Projects/BLout"
PROGRAM="$WORKDIR/BlasiusBL_NS_optimistix2.py"
export BLASIUS_DATA_DIR="$HOME/Repo/NNs_Hypersonics/BlasiusBL/Data"

cd "$WORKDIR"

nvidia-smi
python -u "$PROGRAM"


