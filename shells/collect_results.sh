#! /bin/bash
#SBATCH -J collect
#SBATCH -o ./results/collect_results.out               
#SBATCH -p compute2                
#SBATCH --qos=normal               
#SBATCH -N 1               
#SBATCH --ntasks-per-node=1                    
#SBATCH --cpus-per-task=2

python3 -u -m domainbed.scripts.collect_results\
       --input_dir=./sweep/output/\
       --latex