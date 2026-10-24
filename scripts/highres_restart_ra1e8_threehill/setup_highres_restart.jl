# Shared setup for the Ra=1e8 three-hill resolution-convergence restart.
# Builds the fine-grid model, loads the t=1000.0 interpolated state (produced by
# interpolate_restart_state.jl), and wires up output writers identical to the
# original run (src/simulation.jl) except where noted below. Reuses the module's
# own domain/grid/physics/forcing/output-writer functions unmodified; nothing in
# src/ is copied or edited. See README.md for the full list of differences.

using CUDA
using Oceananigans
using Oceananigans.AbstractOperations: KernelFunctionOperation, Integral
using Oceananigans.Operators: divᶜᶜᶜ
using Oceananigans.Solvers: ConjugateGradientPoissonSolver
using Oceanostics
using TopographicHorizontalConvection
using JLD2
using Printf

const THC = TopographicHorizontalConvection

const H  = 1.0
const Lx = 4.0
const Ly = 0.25
const x_stretch = 4.0
const z_stretch = 4.0
const h₀_frac = 0.5
const numhill = 3
const Ra, Pr, b★ = 1e8, 1.0, 1.0
const Nx_f, Ny_f, Nz_f = 1024, 32, 256

const ORIG_OUTDIR  = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/"
const NEW_PREFIX    = "ra1e8_threehill_HIGHRES_2xz_restart1000"
const INTERP_STATE  = joinpath(@__DIR__, "interpolated_state_t1000.jld2")

# last stable Δt of the coarse run right at the restart time (t=1000.006,
# iteration 181360, segment-34 log output_message.20837448.out) -- NOT the
# checkpoint's Δt (that checkpoint is from t=1019, a different point in the run).
const Δt_ORIGINAL_AT_RESTART = 0.0065

function build_highres_restart_simulation(; architecture=GPU(), segment::Int=1,
                                             stop_time::Float64=1060.0, pickup::Bool=false)
    domain = THC.DomainConfig(H, Lx, Ly, Nx_f, Ny_f, Nz_f, x_stretch, z_stretch)
    seafloor = THC.make_seafloor(domain, h₀_frac, numhill)
    grid = THC.make_grid(domain, seafloor, architecture, numhill)

    physics = THC.PhysicsParams(Ra=Ra, Pr=Pr, b★=b★, H=H, advection=true)

    forcing = THC.BuoyancyForcing(b★=b★, Lx=domain.Lx, winter_amplitude=0.0,
                                   summer_amplitude=0.0, seasonal_period=0.0)
    surface_buoyancy_func = THC.make_surface_buoyancy(forcing, domain.Ny)
    b_bcs = FieldBoundaryConditions(
        top = ValueBoundaryCondition(surface_buoyancy_func,
            parameters = (; b★=forcing.b★, Lx=domain.Lx,
                            winter_amplitude=0.0, summer_amplitude=0.0, seasonal_period=0.0))
    )
    boundary_conditions = (; b = b_bcs)

    pressure_solver = ConjugateGradientPoissonSolver(grid)
    model = NonhydrostaticModel(
        grid = grid,
        advection = physics.advection_scheme,
        timestepper = :RungeKutta3,
        tracers = :b,
        buoyancy = BuoyancyTracer(),
        closure = ScalarDiffusivity(; physics.ν, physics.κ),
        hydrostatic_pressure_anomaly = CenterField(grid),
        pressure_solver = pressure_solver,
        boundary_conditions = boundary_conditions
    )

    div_field = nothing
    max_div_before = NaN

    if !pickup
        # ---- segment 1 only: load the interpolated t=1000 state and inject it
        # into the fresh model. Segments 2+ instead restore state via
        # run!(simulation, pickup=true) after this function returns, using the
        # fine-grid Oceananigans checkpoint written by the previous segment --
        # same mechanism, and same reason for skipping this block, as the
        # original run's own multi-segment convention. ----
        state = load(INTERP_STATE)
        @assert state["Nx_f"] == Nx_f && state["Ny_f"] == Ny_f && state["Nz_f"] == Nz_f
        set!(model, b = state["b_fine"], u = state["u_fine"], v = state["v_fine"], w = state["w_fine"])
        model.clock.time = state["t_restart"]
        model.clock.iteration = 0

        # ---- divergence check on the just-injected (pre-timestep) state ----
        div_op = KernelFunctionOperation{Center, Center, Center}(divᶜᶜᶜ, grid,
                                                                   model.velocities.u, model.velocities.v, model.velocities.w)
        div_field = Field(div_op)
        compute!(div_field)
        max_div_before = maximum(abs, interior(div_field))
        @printf("max |∇·u| BEFORE first step: %.6e\n", max_div_before)
    end

    # ---- timestepper: same fixed starting Δt guess every segment (matching
    # the original run's own convention of a formula-derived starting Δt,
    # independent of segment number, that the TimeStepWizard then adapts) ----
    Δt0 = Δt_ORIGINAL_AT_RESTART / 2
    simulation = Simulation(model, Δt = Δt0, stop_time = stop_time + Δt0 * 10)

    wizard = TimeStepWizard(cfl = physics.cfl, diffusive_cfl = 0.2)
    simulation.callbacks[:wizard] = Callback(wizard, IterationInterval(50))

    progress(sim) = begin
        adv_cfl  = AdvectiveCFL(sim.Δt)(sim.model)
        diff_cfl = DiffusiveCFL(sim.Δt)(sim.model)
        adv_cfl  = adv_cfl  === nothing ? 0.0 : adv_cfl
        diff_cfl = diff_cfl === nothing ? 0.0 : diff_cfl
        @printf("i: %6d, sim time: %1.4f, wall_time: %10s, Δt: %1.6f, advective CFL: %.2e, diffusive CFL: %.2e\n",
                iteration(sim), time(sim), prettytime(sim.run_wall_time), sim.Δt, adv_cfl, diff_cfl)
        flush(stdout)
    end
    simulation.callbacks[:progress] = Callback(progress, IterationInterval(1))

    # ---- output writers: reuse the module's own writer setup verbatim, just
    # pointed at the new output dir/prefix (segment=1: this is a fresh experiment,
    # not a continuation of the original run's segment numbering) ----
    output_config = THC.OutputConfig(enabled = true, base_dir = ORIG_OUTDIR, time_interval_fraction = 6000.0)
    THC.setup_output_writers!(simulation, domain, physics, forcing, output_config,
                               NEW_PREFIX, numhill, h₀_frac, 0.0, segment)

    project_dir = joinpath(ORIG_OUTDIR, NEW_PREFIX)

    # the shared setup_output_writers! hard-codes a 1.0-time-unit checkpoint
    # cadence (src/simulation.jl:761) -- which is exactly what we want here, so
    # we'd have no need to touch this at all except that its `dir`/`prefix`
    # need to stay fixed across segments (same growing-checkpoint-file
    # convention as the original run) regardless of our own `segment` kwarg,
    # so we still overwrite the :checkpointer entry it installed, just with
    # the same 1.0 cadence it already used.
    simulation.output_writers[:checkpointer] = Checkpointer(
        model, schedule = TimeInterval(1.0), dir = project_dir,
        prefix = string(NEW_PREFIX, "_checkpoint"), cleanup = true
    )

    # extra: cheap high-cadence (0.1 time unit) domain-integrated KE and ε time
    # series, requested in Step 5 (not part of the original run's writers)
    ke_op = KineticEnergyEquation.KineticEnergy(model)
    ε_op  = KineticEnergyEquation.DissipationRate(model)
    KE_int = Field(Integral(ke_op))
    ε_int  = Field(Integral(ε_op))
    simulation.output_writers[:fast_diagnostics] = NetCDFWriter(
        model, (; KE = KE_int, ε = ε_int);
        filename = joinpath(project_dir, "fast_diagnostics_seg$(segment).nc"),
        schedule = TimeInterval(0.1),
        with_halos = false,
        overwrite_existing = true
    )

    return simulation, div_field, max_div_before
end
