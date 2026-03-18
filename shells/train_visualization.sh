#! /bin/bash
#SBATCH -J train_PTG
#SBATCH -o ./results/train_visualization.out               
#SBATCH -p compute1       
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1

python3 -u -m domainbed.scripts.train_for_visualization\
       --data_dir=./data_domainbed/\
       --dataset PACS\
       --algorithm PTG\
       --hparams_seed 0\
       --trial_seed 0\
       --seed 0\
       --test_envs 3\