# show_me_equilibrium.jl
#
# Evidence for the "statistically steady state" claim in the paper draft:
# the boundary layer, plume, and overturning circulation reach quasi-equilibrium
# well before the end of the run, even for Ra=1e8 where the run only covers
# 0.1·τ_κ (one diffusive adjustment time is τ_κ = H²/κ, nondimensionally
# τ_κ = sqrt(Ra); both control runs are integrated to nondim t ≈ 1000, which is
# 1·τ_κ at Ra=1e6 and 0.1·τ_κ at Ra=1e8).
#
# Three diagnostics, each tied to one of the three claims:
#   ⟨KE⟩  — volume-averaged kinetic energy      → overturning circulation
#   ⟨χ⟩   — volume-averaged buoyancy variance
#           dissipation (from buoyancy_seg)      → boundary layer / plume mixing
#   Nu(t) — area-averaged top-surface buoyancy
#           gradient, normalized by the no-flow
#           diffusive reference gradient 2b★/H   → boundary layer / surface coupling
#
# χ and KE both come from buoyancy_seg*.nc / velocities_seg*.nc (0.1 time-unit
# cadence) rather than oceanostics_seg*.nc (5 time-unit cadence, midplane-only
# slice) — the equilibrium window below is only 10 time units long, so the
# coarser oceanostics cadence would give just ~2 points to judge variability
# with. ε (only available in oceanostics) is dropped for the same reason.
#
# The argument: plot both Ra runs on a shared t/τ_κ axis. Ra=1e6 covers the
# FULL diffusive time, so if its curves plateau by t/τ_κ ≈ 0.1 and then stay
# flat for the remaining 0.9τ_κ, that's direct evidence (not an assumption)
# that Ra=1e8 plateauing at the same t/τ_κ will hold for ITS remaining 0.9τ_κ
# too, even though that part was never run.
#
# Nu assumes a time-independent top buoyancy BC (true for the "baseforcing"
# runs used here: seasonal forcing off) and relies on the default Oceananigans
# impermeable top (w=0 at z=0), so the top-surface buoyancy flux is purely
# diffusive -- no advective term needed in the Nu numerator.
#
# Run from scripts/ with:  julia --project=../ analysis_scripts/show_me_equilibrium.jl
#
# NOTE: computing ⟨KE⟩(t) over the full run (via calc_kinetic_energies) reads
# the full velocity field one time step (plus a trailing window) at a time —
# for a ~1000-time-unit, ~2000-step run this can take a while on a login node.
# Results are cached to equilibrium_series.nc in each run's data_dir; delete
# that file (or set recompute=true below) to force a redo.

using TopographicHorizontalConvection   # physics: calc_kinetic_energies, mask_land!
using NCDatasets
using NaNStatistics
using CairoMakie
using Statistics
using Printf
using LaTeXStrings

# ================= config =================
GRC = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC"

runs = [
    (label = "Ra = 10⁶", tag = "RA1e6",
     data_dir = joinpath(GRC, "ra1e6_4xstretch_flat_baseforcing_zerostart"),
     seg_range = 1:19, color = :steelblue),
    (label = "Ra = 10⁸", tag = "RA1e8",
     data_dir = joinpath(GRC, "ra1e8_4xstretch_flat_baseforcing_zerostart"),
     seg_range = 1:28, color = :firebrick),
]

eq_window = 10.0     # trailing nondim time units treated as the "equilibrium" window
recompute = false    # set true to ignore the equilibrium_series.nc cache

plot_dir = joinpath(GRC, "equilibrium_figures")
mkpath(plot_dir)

# ================= lazy multi-segment velocity accessor =================
# (same pattern as kinetic_energetics.jl: indexes like [Nx,Ny,Nz,Nt] but reads
# only the requested slice from the right segment file)
struct SegTimeVar
    datasets::Vector{NCDataset}
    varname::String
    seg::Vector{Int}
    loc::Vector{Int}
end
Base.getindex(s::SegTimeVar, xr, yr, zr, t::Integer) =
    s.datasets[s.seg[t]][s.varname][xr, yr, zr, s.loc[t]]
Base.getindex(s::SegTimeVar, xr, yr, zr, ts::AbstractVector{<:Integer}) =
    cat((s[xr, yr, zr, t] for t in ts)...; dims=4)

# top-surface buoyancy BC, matching surface_buoyancy_2d/3d in src/simulation.jl
# with no seasonal forcing (true for the "baseforcing" runs used here)
surface_buoyancy_profile(x, Lx, b★) = b★ .* tanh.(3 .* (x .+ Lx / 3))

# ================= per-run time series =================
function compute_series(run)
    data_dir, seg_range = run.data_dir, run.seg_range
    println("== $(run.label) ($(run.tag)) ==")

    ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
    x  = Float64.(ds1["x_caa"][:])
    Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
    Lx = Float64(ds1.attrib["Lx"])
    H  = Float64(ds1.attrib["H"])
    b★ = Float64(ds1.attrib["b★"])
    Ra = Float64(ds1.attrib["Ra"])

    Δx_vec = Float64.(ds1["Δx_caa"][:])
    Δy_vec = Float64.(ds1["Δy_aca"][:])
    Δz_vec = Float64.(ds1["Δz_aac"][:])
    Δx = reshape(Δx_vec, Nx, 1, 1)
    Δy = reshape(Δy_vec, 1, Ny, 1)
    Δz = reshape(Δz_vec, 1, 1, Nz)
    ΔV = Δx .* Δy .* Δz
    Δz_top = Δz_vec[end]   # z_aac ascends bottom→top, so z≈0 (top) is the last index

    wet = Array(ds1["b"][:, :, :, 2]) .!= 0   # wet mask from the 2nd step (per CLAUDE.md convention)
    wet_Vol = nansum(wet .* ΔV, dims=(1, 2, 3))[1, 1, 1]
    close(ds1)

    b_top_analytic = surface_buoyancy_profile(x, Lx, b★)   # [Nx]

    # ---- χ(t), Nu(t) from buoyancy_seg*.nc ----
    t_b, χ_t, Nu_t = Float64[], Float64[], Float64[]
    t_last = -Inf
    for s in seg_range
        f = joinpath(data_dir, "buoyancy_seg$(s).nc")
        isfile(f) || continue
        ds = NCDataset(f)
        t_seg = Float64.(ds["time"][:])
        valid = findall(t_seg .> t_last)
        if isempty(valid)
            close(ds)
            continue
        end
        t_range = valid[1]:length(t_seg)
        t_last  = t_seg[end]

        b_chunk = Float64.(ds["b"][:, :, :, t_range])     # [Nx,Ny,Nz,n]
        χ_chunk = Float64.(ds["chi"][:, :, :, t_range])

        χ_masked = ifelse.(wet, χ_chunk, NaN)
        χ_seg = dropdims(nansum(χ_masked .* ΔV, dims=(1, 2, 3)), dims=(1, 2, 3)) ./ wet_Vol

        b_top_cell = b_chunk[:, :, end, :]                        # [Nx,Ny,n]
        grad    = (b_top_analytic .- b_top_cell) ./ (Δz_top / 2)  # ∂b/∂z at the z=0 face
        Nu_seg  = -(H / (2b★)) .* dropdims(nanmean(grad, dims=(1, 2)), dims=(1, 2))

        append!(t_b, t_seg[t_range])
        append!(χ_t, χ_seg)
        append!(Nu_t, Nu_seg)
        close(ds)
    end

    # ---- KE(t) from velocities_seg*.nc (lazy multi-segment read) ----
    vel_ds, seg, loc, t_v = NCDataset[], Int[], Int[], Float64[]
    t_last = -Inf
    for s in seg_range
        f = joinpath(data_dir, "velocities_seg$(s).nc")
        isfile(f) || continue
        ds = NCDataset(f, "r")
        t_seg = Float64.(ds["time"][:])
        valid = findall(t_seg .> t_last)
        if isempty(valid)
            close(ds)
            continue
        end
        push!(vel_ds, ds)
        di = length(vel_ds)
        for k in valid[1]:length(t_seg)
            push!(seg, di)
            push!(loc, k)
            push!(t_v, t_seg[k])
        end
        t_last = t_seg[end]
    end
    Nt_v = length(t_v)
    u = SegTimeVar(vel_ds, "u", seg, loc)
    v = SegTimeVar(vel_ds, "v", seg, loc)
    w = SegTimeVar(vel_ds, "w", seg, loc)
    println("  computing ⟨KE⟩(t) over $Nt_v steps (this is the slow part)...")
    _, _, KE_t, _, _ = calc_kinetic_energies(u, v, w, wet, ΔV, wet_Vol, Nx, Ny, Nz, Nt_v; Nt_window=1)
    foreach(close, vel_ds)

    @assert length(t_b) == Nt_v "buoyancy ($(length(t_b))) and velocity ($Nt_v) time axes disagree for $(run.tag) -- segment layouts differ unexpectedly"

    return (t=t_b, KE=KE_t, χ=χ_t, Nu=Nu_t, Ra=Ra, H=H)
end

# ================= cache load/save =================
function cache_file(run)
    joinpath(run.data_dir, "equilibrium_series.nc")
end

function load_series(run)
    cfile = cache_file(run)
    if !recompute && isfile(cfile)
        println("== $(run.label) ($(run.tag)): loading cached $cfile ==")
        ds = NCDataset(cfile)
        s = (t=Float64.(ds["time"][:]), KE=Float64.(ds["KE"][:]), χ=Float64.(ds["chi"][:]),
             Nu=Float64.(ds["Nu"][:]), Ra=Float64(ds.attrib["Ra"]), H=Float64(ds.attrib["H"]))
        close(ds)
        return s
    end

    s = compute_series(run)

    NCDataset(cfile, "c") do ds
        defDim(ds, "time", length(s.t))
        defVar(ds, "time", s.t, ("time",))
        defVar(ds, "KE", s.KE, ("time",))
        defVar(ds, "chi", s.χ, ("time",))
        defVar(ds, "Nu", s.Nu, ("time",))
        ds.attrib["Ra"] = s.Ra
        ds.attrib["H"] = s.H
        ds["KE"].attrib["long_name"] = "volume-averaged kinetic energy ⟨0.5(u²+v²+w²)⟩"
        ds["chi"].attrib["long_name"] = "volume-averaged tracer variance dissipation ⟨χ⟩"
        ds["Nu"].attrib["long_name"] = "Nusselt number: top-surface ⟨∂b/∂z⟩ / (2b★/H)"
    end
    println("  cached → $cfile")
    return s
end

series = [load_series(run) for run in runs]

# ================= equilibrium-window statistics =================
# coefficient of variation (std/mean, %) over the final `eq_window` time units
function cv_stats(t, y, eq_window)
    t_end = t[end]
    idx   = findall(t .>= t_end - eq_window)
    y_win = y[idx]
    μ, σ  = mean(y_win), std(y_win)
    cv    = 100 * σ / abs(μ)
    pp    = 100 * (maximum(y_win) - minimum(y_win)) / abs(μ)   # peak-to-peak, %
    return (μ=μ, cv=cv, pp=pp, t_start=t_end - eq_window, t_end=t_end)
end

println("\n==== equilibrium-window statistics (final $(eq_window) time units) ====")
stats = Dict{String, Any}()
for (run, s) in zip(runs, series)
    τ_eq = sqrt(s.Ra)
    ke_s = cv_stats(s.t, s.KE, eq_window)
    χ_s  = cv_stats(s.t, s.χ,  eq_window)
    nu_s = cv_stats(s.t, s.Nu, eq_window)
    stats[run.tag] = (τ_eq=τ_eq, KE=ke_s, χ=χ_s, Nu=nu_s)
    @printf("%s (τ_κ = %.0f, window t = %.1f → %.1f, i.e. t/τ_κ = %.3f → %.3f)\n",
            run.label, τ_eq, ke_s.t_start, ke_s.t_end, ke_s.t_start/τ_eq, ke_s.t_end/τ_eq)
    @printf("  ⟨KE⟩: mean=%.4e  CV=%.2f%%  peak-to-peak=%.2f%%\n", ke_s.μ, ke_s.cv, ke_s.pp)
    @printf("  ⟨χ⟩ : mean=%.4e  CV=%.2f%%  peak-to-peak=%.2f%%\n", χ_s.μ, χ_s.cv, χ_s.pp)
    @printf("  Nu  : mean=%.4e  CV=%.2f%%  peak-to-peak=%.2f%%\n", nu_s.μ, nu_s.cv, nu_s.pp)
end

# ================= figure =================
fig = Figure(size=(900, 950))

ax_KE = Axis(fig[1, 1], ylabel=L"\langle KE \rangle",
             title="Steady-state diagnostics vs. diffusive-adjustment time, control (flat bottom)")
ax_χ  = Axis(fig[2, 1], ylabel=L"\langle \chi \rangle")
ax_Nu = Axis(fig[3, 1], ylabel="Nu", xlabel=L"t / \tau_\kappa")

for (run, s) in zip(runs, series)
    τ_eq = sqrt(s.Ra)
    t̂ = s.t ./ τ_eq
    st = stats[run.tag]

    lines!(ax_KE, t̂, s.KE, color=run.color, linewidth=1.5, label=run.label)
    lines!(ax_χ,  t̂, s.χ,  color=run.color, linewidth=1.5, label=run.label)
    lines!(ax_Nu, t̂, s.Nu, color=run.color, linewidth=1.5, label=run.label)

    for ax in (ax_KE, ax_χ, ax_Nu)
        vspan!(ax, st.KE.t_start / τ_eq, st.KE.t_end / τ_eq, color=(run.color, 0.15))
    end

    text!(ax_KE, st.KE.t_end / τ_eq, st.KE.μ, text=@sprintf("CV=%.1f%%", st.KE.cv),
          color=run.color, align=(:right, :bottom), fontsize=11)
    text!(ax_χ, st.χ.t_end / τ_eq, st.χ.μ, text=@sprintf("CV=%.1f%%", st.χ.cv),
          color=run.color, align=(:right, :bottom), fontsize=11)
    text!(ax_Nu, st.Nu.t_end / τ_eq, st.Nu.μ, text=@sprintf("CV=%.1f%%", st.Nu.cv),
          color=run.color, align=(:right, :bottom), fontsize=11)
end

axislegend(ax_KE, position=:rt)
linkxaxes!(ax_KE, ax_χ, ax_Nu)

outfile = joinpath(plot_dir, "show_me_equilibrium_control.png")
save(outfile, fig)
println("\nsaved figure → $outfile")
