#! /bin/bash
#SBATCH -J transfer_priors
#SBATCH -o ./results/transfer_priors.out               
#SBATCH -p compute2                  
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

python3 -u -m domainbed.transfer_priors\
       --input_dir=./sweep/output/0469270f1c8f3096a62466e487321461/