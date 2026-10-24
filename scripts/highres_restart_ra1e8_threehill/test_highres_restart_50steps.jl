println(">>> Step 6: short test (50 time steps) of the Ra=1e8 3-hill high-res (2x) restart from t=1000.0 <<<")

using CUDA
using Oceananigans
using Printf

include(joinpath(@__DIR__, "setup_highres_restart.jl"))

simulation, div_field, max_div_before = build_highres_restart_simulation(architecture = GPU())

println()
println("GPU memory status BEFORE time stepping:")
CUDA.memory_status()
println()

# ---- run exactly 1 step first, so we can report max|∇·u| right after the
# pressure projection corrects the interpolated (not-quite-divergence-free)
# velocity field, as requested ----
simulation.stop_iteration = 1
t0 = time_ns()
run!(simulation)
t1 = time_ns()
first_step_wall_s = (t1 - t0) / 1e9

compute!(div_field)
max_div_after_first = maximum(abs, interior(div_field))
@printf("max |∇·u| AFTER first step:  %.6e\n", max_div_after_first)
@printf("first step wall time: %.3f s   (Δt = %.6f)\n", first_step_wall_s, simulation.Δt)

# ---- continue to 50 total steps, timing the remainder ----
simulation.stop_iteration = 50
t2 = time_ns()
run!(simulation)
t3 = time_ns()
remaining_wall_s = (t3 - t2) / 1e9
n_remaining = 50 - 1

println()
@printf("remaining %d steps: %.3f s total -> %.3f s/step average\n",
        n_remaining, remaining_wall_s, remaining_wall_s / n_remaining)
@printf("Δt at end of test: %.6f\n", simulation.Δt)
@printf("sim time reached: %.4f\n", time(simulation))

println()
println("GPU memory status AFTER 50 steps:")
CUDA.memory_status()

# ---- projection to the full run (t=1000 -> 1060, i.e. 60 time units) ----
avg_step_wall_s = remaining_wall_s / n_remaining
Δt_end = simulation.Δt
remaining_time_units = 1060.0 - time(simulation)
projected_remaining_steps = remaining_time_units / Δt_end
projected_remaining_wall_s = projected_remaining_steps * avg_step_wall_s
projected_total_wall_s = first_step_wall_s + remaining_wall_s + projected_remaining_wall_s

println()
println("==================== PROJECTION TO FULL RUN (t=1000 -> 1060) ====================")
@printf("steps so far: 50  (sim time %.4f -> %.4f)\n", 1000.0, time(simulation))
@printf("avg wall time / step (steps 2-50): %.4f s\n", avg_step_wall_s)
@printf("Δt at step 50: %.6f\n", Δt_end)
@printf("projected additional steps to reach t=1060: %.0f\n", projected_remaining_steps)
@printf("projected additional wall time: %.2f hours\n", projected_remaining_wall_s / 3600)
@printf("projected TOTAL wall time (t=1000->1060): %.2f hours\n", projected_total_wall_s / 3600)
@printf("projected GPU-hours (1 GPU): %.2f\n", projected_total_wall_s / 3600)
println("====================================================================================")
