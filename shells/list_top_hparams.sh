#! /bin/bash
#SBATCH -J list_top_hparams
#SBATCH -o ./results/list_top_hparams.out               
#SBATCH -p test                  
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:3060:1

python3 -u -m domainbed.scripts.list_top_hparams \
    --input_dir ./sweep/output/ \
    --algorithm ERM \
    --dataset PACS \
    --test_env 0\
