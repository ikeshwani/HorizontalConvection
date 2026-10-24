#!/bin/bash
#SBATCH --job-name=envtest
#SBATCH --partition=cpu
#SBATCH --account=bfxn-delta-cpu
#SBATCH --time=00:05:00
#SBATCH --output="/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/scratch/logs/ENV-TEST%j.out"
#SBATCH --mail-user=ikeshwan@uci.edu
#SBATCH --mail-type="BEGIN,END"

julia -e 'using NCDatasets; println("NCDatasets works")'