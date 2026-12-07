#!/bin/bash

#SBATCH --job-name robyol_c10_and_c100
#SBATCH --time=00-19:59:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --constraint a100
#SBATCH --account haj@a100
#SBATCH --output robyol_cifar10_and_cifar100.txt

module purge # purge modules inherited by default
conda deactivate # deactivate environments inherited by default
module load miniforge/24.9.0
conda activate py39
export WANDB_MODE=offline
srun python3 main_pretrain.py --config-path scripts/pretrain/cifar/ --config-name robyol.yaml
srun python3 main_pretrain.py --config-path scripts/pretrain/cifar/ --config-name robyol_c100.yaml