#!/bin/bash
# FULL run, one segment: Ra=1e8 3-hill high-resolution (2x in x,z) restart.
# Takes SEGMENT and STOPTIME as environment variables (set via `sbatch
# --export=ALL,SEGMENT=..,STOPTIME=..`); job-name/output log are also
# overridden per-segment at the `sbatch` command line by submit_all_segments.sh,
# which is what actually queues the full chain -- see README.md.
#
# Copied from scripts/job_scripts/submit_4xRa8.sh with the job name, output log
# path, and script path/args changed -- nothing else.

#SBATCH --job-name="HIGHRES-3hill"
#SBATCH --output="/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_threehill_HIGHRES_2xz_restart1000/logs/output_message.%j.out"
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
#SBATCH -t 48:00:00
#SBATCH --signal=USR1@120

module purge
module load cudatoolkit

cd /work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts
julia --project=../ highres_restart_ra1e8_threehill/run_highres_restart.jl "$SEGMENT" "$STOPTIME"
