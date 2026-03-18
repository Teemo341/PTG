#! /bin/bash
#SBATCH -J sweep_OfficeHome
#SBATCH -o ./results/sweep_PTG/OfficeHome.out               
#SBATCH -p compute1                  
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1

python -u -m domainbed.scripts.sweep launch\
       --data_dir=./data_domainbed/\
       --output_dir=./sweep/output/\
       --command_launcher local\
       --seed 3407\
       --skip_confirmation \
       --algorithms PTG\
       --datasets OfficeHome\
       --n_hparams_from 0\
       --n_hparams 1\
       --n_trials 3\
