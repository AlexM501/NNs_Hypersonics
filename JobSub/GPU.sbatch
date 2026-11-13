#!/bin/bash

#SBATCH --job-name=JAXTest         # Your task name
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_a40:1
#SBATCH --ntasks=1
#SBATCH --mem=8000MB
#SBATCH --time=00:30:00          # walltime (Max=24hr for GPU)
#SBATCH --account=aero_research_rigas
#SBATCH --mail-type=ALL
#SBATCH --mail-user=adm226@ic.ac.uk
#SBATCH --output=JAXTest_%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate jax

nvidia-smi
python -c "import jax, jax.numpy as jnp; print(jax.devices()); print(jnp.ones((1000,1000)).sum())"
