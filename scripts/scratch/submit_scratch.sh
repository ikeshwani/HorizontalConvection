#!/bin/bash
#SBATCH --job-name="brydencheck"
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --account=bfxn-delta-cpu
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --output="/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/scratch/logs/BN_methodcomp_%j.out"
#SBATCH --mail-user=ikeshwan@uci.edu
#SBATCH --mail-type="BEGIN,END"


module purge

cd /work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts
julia --project=../ scratch/BN_method2.jl