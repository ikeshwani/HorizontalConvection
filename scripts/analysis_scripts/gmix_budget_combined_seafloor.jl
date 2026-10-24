# gmix_budget_combined_seafloor.jl
#
# Seafloor (3-hill) counterpart to gmix_budget_combined_control.jl -- see that
# file for the full rationale on the explicit shared [990, 1000] averaging
# window (recomputed from per-snapshot fields, not the file's own precomputed
# interval bins, which are phase-offset differently per experiment) and the
# axis-gap empty-bin NaN masking (a point is flagged only when its gap to the
# next point is a LOCAL spike relative to its own immediate neighbor gap --
# not an axis-wide median comparison, which also caught the smooth, legitimate
# widening near the surface along with the actual isolated deep-water tail).

using TopographicHorizontalConvection   # physics: nearest_xi
using NCDatasets
using CairoMakie
using Printf
using NaNStatistics
using Statistics

data_dir  = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
plot_dir  = joinpath(data_dir, "figures")
mkpath(plot_dir)
gmix_file = joinpath(data_dir, "Gmix_quantile_regions_CODF_3hill_RA1e8_seg1to34_rebinned_nbins101_rebin10.0.nc")

t_lo, t_hi = 990.0, 1000.0   # shared averaging window across Control and Seafloor
occ_tol    = 10.0             # local spike factor: gap vs. its immediate neighbor, above which a point is flagged sparse
close_Δb   = 0.02             # synthetic zero-closing point sits this far below each region's real b_min

ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
x  = ds1["x_caa"][:]
ν  = Float64(ds1.attrib["ν"])       # actual run value, not recomputed from Ra
Pr = Float64(ds1.attrib["Pr"])
b★ = Float64(ds1.attrib["b★"])
Ly = sum(Float64.(ds1["Δy_aca"][:]))
close(ds1)
κ = ν / Pr
@printf("nondimensionalizing: ν=%.4e  Pr=%.4e  κ=%.4e  Ly=%.4e  κ·Ly=%.4e  b★=%.4e\n", ν, Pr, κ, Ly, κ*Ly, b★)

# spatial (x) order, left to right -- same column bounds as Control (col_bounds
# in gmix_CODF_full_rebinned.jl are generic x-index ranges, independent of topography)
regions = [
    (L"\text{Hill 1}",  "hill1",  -1.35, -0.65),
    (L"\text{Basin 1}", "basin1", -0.65, -0.35),
    (L"\text{Hill 2}",  "hill2",  -0.35,  0.35),
    (L"\text{Basin 2}", "basin2",  0.35,  0.65),
    (L"\text{Hill 3}",  "hill3",   0.65,  1.35),
    (L"\text{Basin 3}", "basin3",  1.35,  x[end]),
]

# Axis-gap occupancy mask, shared by every region in this file (see the
# fuller comment at the top of this file): flags a leading/trailing run of
# points whose gap to their next neighbor is a LOCAL spike (>factor times
# that neighboring gap) -- catches the abrupt, isolated deep-water tail
# without also catching the smooth, legitimate widening near the surface.
function occupancy_from_axis(b; factor=10.0)
    n = length(b)
    gaps = diff(b)                # gaps[k] = b[k+1] - b[k], length n-1
    m = length(gaps)
    is_spike = falses(m)
    for k in 1:m
        neighbors = Float64[]
        k > 1 && push!(neighbors, gaps[k - 1])
        k < m && push!(neighbors, gaps[k + 1])
        isempty(neighbors) && continue
        is_spike[k] = gaps[k] > factor * minimum(neighbors)
    end

    occ = trues(n)
    k = 1                                   # peel off an isolated LEADING run
    while k <= m && is_spike[k]
        occ[k] = false
        k += 1
    end
    k = m                                   # peel off an isolated TRAILING run
    while k >= 1 && is_spike[k]
        occ[k + 1] = false
        k -= 1
    end
    return occ
end

function region_budget(ds_g, region_key, region_in, region_out, t_lo, t_hi, occ, close_Δb)
    b    = Float64.(ds_g["b"][:])
    time = Float64.(ds_g["time"][:])
    i_lo = nearest_xi(time, t_lo)
    i_hi = nearest_xi(time, t_hi)
    rng  = i_lo:i_hi

    Gmix_col = Float64.(ds_g["Gmix_col_$region_key"][:, rng])
    Gsurf    = Float64.(ds_g["Gsurf_$region_key"][:, rng])
    psi_col  = Float64.(ds_g["psi_col_$region_key"][:, rng])
    M_col    = Float64.(ds_g["M_$region_key"][:, rng]) .+ Float64.(ds_g["M_bl_$region_key"][:, rng])

    gmix      = vec(mean(Gmix_col, dims=2))
    gBF       = vec(mean(Gsurf,    dims=2))
    transport = vec(mean(psi_col,  dims=2))
    dMdt      = (M_col[:, end] .- M_col[:, 1]) ./ (time[i_hi] - time[i_lo])
    R         = dMdt .- gmix .- gBF .- transport

    index_in  = nearest_xi(x, region_in)
    index_out = nearest_xi(x, region_out)
    ψ = nanmean(Float64.(ds_g["psi_b"][:, :, rng]), dims=3)[:, :]
    ψ_in_left  = -ψ[index_in, :]
    ψ_in_right =  ψ[index_out, :]

    n_masked = count(!, occ)

    # keep only the real (unmasked) points, then close the budget with one
    # synthetic point at b_min - Δb where every term is exactly 0 -- this is
    # also the correct physical boundary condition (nothing exists below a
    # column's true buoyancy minimum, so there's no mass, no flux, and no
    # transport there either), not just a cosmetic closer.
    b_real = b[occ]
    b_close = b_real[1] - close_Δb
    close!(arr) = vcat(0.0, arr[occ])
    b         = vcat(b_close, b_real)
    gmix      = close!(gmix)
    gBF       = close!(gBF)
    transport = close!(transport)
    dMdt      = close!(dMdt)
    R         = close!(R)
    ψ_in_left  = close!(ψ_in_left)
    ψ_in_right = close!(ψ_in_right)

    return (; b, gmix, gBF, transport, dMdt, R, ψ_in_left, ψ_in_right,
             tstart=time[i_lo], tend=time[i_hi], n_masked)
end

ds_g = NCDataset(gmix_file)
occ = occupancy_from_axis(Float64.(ds_g["b"][:]); factor=occ_tol)
@printf("  axis-gap mask: %d / %d bins flagged sparse (shared across all regions)\n", count(!, occ), length(occ))
cases = Any[]
for (title, key, xin, xout) in regions
    d = region_budget(ds_g, key, xin, xout, t_lo, t_hi, occ, close_Δb)
    @printf("  %-10s masked %3d / %d empty bins  (t = %.1f → %.1f)\n", key, d.n_masked, length(d.b), d.tstart, d.tend)
    push!(cases, (title, d))
end
close(ds_g)
tstart, tend = cases[1][2].tstart, cases[1][2].tend

# ---- nondimensionalize: b̂ = b/b★, and every volume-flux term / (κ·Ly) -----
# ∂M/∂t = G_mix + Ψ + G_surface + R is one linear balance and every term
# here is a volume flux (same units) -- dividing all of them by the same
# κ·Ly preserves that balance exactly, so the nondimensional budget still
# closes. See figuresGRC_Control.jl's ψ nondimensionalization for the full
# reasoning (Ra here was varied by shrinking ν at fixed b★, so raw-
# dimensional volume fluxes conflate the shrinking diffusivity scale with
# the actual forcing-driven strength).
cases = [(title, (; b         = d.b ./ b★,
                    gmix      = d.gmix      ./ (κ * Ly),
                    gBF       = d.gBF       ./ (κ * Ly),
                    transport = d.transport ./ (κ * Ly),
                    dMdt      = d.dMdt      ./ (κ * Ly),
                    R         = d.R         ./ (κ * Ly),
                    ψ_in_left  = d.ψ_in_left  ./ (κ * Ly),
                    ψ_in_right = d.ψ_in_right ./ (κ * Ly),
                    tstart=d.tstart, tend=d.tend, n_masked=d.n_masked))
         for (title, d) in cases]

# shared x-range: symmetric about 0, shared with gmix_budget_combined_control.jl
# (Seafloor's own max|volume flux| = 85.24, Control's = 142.72 -- both nondim,
# same κ·Ly=2.5e-5 since both are Ra=1e8)
xmax = 143.0
xlims_shared = (-1.05xmax, 1.05xmax)

# paper-sized fonts (this figure goes straight into the manuscript)
fs_title       = 64   # overall figure title
fs_panel_title = 50   # per-region panel title (Hill 1, Basin 1, ...)
fs_axislabel   = 52   # shared x/y axis labels
fs_ticklabel   = 40   # tick labels
fs_legend      = 46   # legend entries

fig = Figure(size=(560 * length(cases) + 480, 1020))
axes = Axis[]
plt = Any[]   # keep one set of plot handles for the shared legend (mutated via push!, not reassigned)

for (i, (title, d)) in enumerate(cases)
    ax = Axis(fig[1, i], xlabel="", ylabel="",
              title=title, titlesize=fs_panel_title,
              xticklabelsize=fs_ticklabel, yticklabelsize=fs_ticklabel,
              xticklabelrotation=π/4)
    push!(axes, ax)

    p1 = lines!(ax, d.gmix .+ d.gBF, d.b, color=:green, linestyle=:dot, linewidth=3)
    p2 = lines!(ax, d.transport,     d.b, color=:purple, linestyle=:dot, linewidth=3)
    p3 = lines!(ax, d.dMdt,          d.b, color=:pink, linewidth=3)
    p4 = lines!(ax, d.R,             d.b, color=:navyblue, linestyle=:dash, linewidth=3)
    p5 = lines!(ax, d.ψ_in_right,    d.b, color=:red, linewidth=3)
    p6 = lines!(ax, d.ψ_in_left,     d.b, color=:dodgerblue, linewidth=3)
    i == 1 && append!(plt, (p1, p2, p3, p4, p5, p6))

    xlims!(ax, xlims_shared)
    i > 1 && hideydecorations!(ax; ticks=false, grid=false)
end
linkyaxes!(axes...)

# shared axis labels, nondimensional: b/b★, volume flux / (κ·Ly)
Label(fig[2, 1:length(cases)], L"\text{Volume flux} \;/\; (\kappa L_y)", fontsize=fs_axislabel)
Label(fig[1, 0], L"b \;/\; b^\star", fontsize=fs_axislabel, rotation=π/2, tellheight=false)

labels = [L"\mathcal{G}_{mix} + \mathcal{G}^{bf}", L"\text{transport in}", L"\frac{dM}{dt}",
          L"\text{residual}", L"\psi_{in, right}", L"\psi_{in, left}"]
Legend(fig[1, length(cases)+1], collect(plt), labels; labelsize=fs_legend)

tstart_str, tend_str = @sprintf("%.1f", tstart), @sprintf("%.1f", tend)
Label(fig[0, 1:length(cases)],
      L"\text{Seafloor } Ra = 10^8 \text{ — per-region volume budget, } t = %$tstart_str \text{ to } %$tend_str",
      fontsize=fs_title, font=:bold, tellwidth=false)

outpath = joinpath(plot_dir, "gmix_budget_combined_seafloor.png")
save(outpath, fig; px_per_unit=2)
println("saved → $outpath")
