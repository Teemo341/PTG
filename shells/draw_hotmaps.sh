#! /bin/bash
#SBATCH -J hotmaps_0
#SBATCH -o ./results/draw_hotmaps_0.out               
#SBATCH -p compute1       
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1

python3 -u -m visualization.draw\
       --algorithm PTG\
       --test_envs 0\
