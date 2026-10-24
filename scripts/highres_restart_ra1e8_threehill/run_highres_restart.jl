# Full-run driver for one segment of the Ra=1e8 3-hill high-resolution (2x in
# x,z) restart from t=1000.0 -> 1060.0. Takes `segment` and `stop_time` as
# command-line args so a chain of 48h-capped SLURM jobs can each cover a
# conservative slice of simulation time (see README.md, "Segmented full-run
# chain"). segment=1 builds the model from the interpolated t=1000 state;
# segment>1 restores from this run's own fine-grid checkpoint via
# run!(simulation, pickup=true), exactly like the original run's own
# multi-segment convention (scripts/job_scripts/run_3hill_4xRa8.jl).
#
# Usage: julia --project=../ run_highres_restart.jl <segment::Int> <stop_time::Float64>

segment   = parse(Int, ARGS[1])
stop_time = parse(Float64, ARGS[2])
pickup    = segment > 1

println(">>> Ra=1e8 3-hill high-resolution (2x in x,z) restart: segment $segment, stop_time=$stop_time, pickup=$pickup <<<")

using CUDA
using Oceananigans

include(joinpath(@__DIR__, "setup_highres_restart.jl"))

simulation, div_field, max_div_before = build_highres_restart_simulation(
    architecture = GPU(), segment = segment, stop_time = stop_time, pickup = pickup)

run!(simulation, pickup = pickup)
