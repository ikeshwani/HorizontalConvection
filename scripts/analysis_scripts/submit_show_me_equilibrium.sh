#!/bin/bash
#SBATCH --job-name="show_me_equilibrium"
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --account=bfxn-delta-cpu
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output="analysis_scripts/output_message/show_me_equilibrium_%j.out"
#SBATCH --mail-user=ikeshwan@uci.edu
#SBATCH --mail-type="BEGIN,END"

module purge

cd /work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts
julia --project=../ analysis_scripts/show_me_equilibrium.jl
