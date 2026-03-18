#! /bin/bash
#SBATCH -J download
#SBATCH -o ./results/download.out               
#SBATCH -p compute                  
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00 

python3 -m domainbed.scripts.download \
       --data_dir=./data_domainbed