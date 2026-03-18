#! /bin/bash
#SBATCH -J train_PTG_sim
#SBATCH -o ./results/train_PTG_sim.out               
#SBATCH -p compute1       
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1

python3 -u -m domainbed.scripts.train\
       --data_dir=./data_domainbed/\
       --dataset PACS\
       --algorithm PTG_sim\
       --hparams_seed 0\
       --trial_seed 0\
       --seed 0\
       --test_envs 0\
