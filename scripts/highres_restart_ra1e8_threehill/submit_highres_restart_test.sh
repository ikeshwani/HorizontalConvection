#!/bin/bash
# Short (50-step) GPU test of the Ra=1e8 3-hill high-resolution (2x in x,z) restart
# from t=1000.0. Copied from scripts/job_scripts/submit_4xRa8.sh with the job name,
# output log path, and script path changed -- nothing else.

#SBATCH --job-name="HIGHRES-3hill-test"
#SBATCH --output="/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_threehill_HIGHRES_2xz_restart1000/logs/test_output_message.%j.out"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=36G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bfxn-delta-gpu
#SBATCH --mail-user=ikeshwan@uci.edu
#SBATCH --mail-type="BEGIN,END"
#SBATCH -t 02:30:00
#SBATCH --signal=USR1@120

module purge
module load cudatoolkit

cd /work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts
julia --project=../ highres_restart_ra1e8_threehill/test_highres_restart_50steps.jl
