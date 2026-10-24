# gmix_budget_panels_control.jl
#
# Regenerates the six per-region volume-budget panels (gmix_budget_<region>_
# intervalmean.png) for the Control (flat-bottom) Ra=1e8 experiment, now
# pointed at the actively-rebinned CODF file (gmix_CODF_full_rebinned.jl
# output) instead of the older frozen-axis file gmix_budget_variable_bbins.jl
# used.  Same regions, same interval convention (second-to-last interval --
# the last full steps_per_interval window; the very last interval is a short
# leftover, see gmix_CODF_full_rebinned.jl), same plot content/style as the
# original load_interval_case in gmix_budget_variable_bbins.jl.  Only fix:
# the title no longer hardcodes "hill experiment" for a Control-file plot.

using TopographicHorizontalConvection   # physics: nearest_xi
using NCDatasets
using CairoMakie
using Printf
using NaNStatistics

data_dir = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_flat_baseforcing_zerostart/"
plot_dir = joinpath(data_dir, "figures")
mkpath(plot_dir)

gmix_file = joinpath(data_dir, "Gmix_quantile_regions_CODF_Control_RA1e8_seg1to28_rebinned_nbins101_rebin10.0.nc")

ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
x = ds1["x_caa"][:]
close(ds1)

# same six regions as gmix_budget_variable_bbins.jl (basin0 and plume excluded)
regions = [
    ("Hill 1",   "hill1",  -1.35, -0.65),
    ("Basin 1",  "basin1", -0.65, -0.35),
    ("Hill 2",   "hill2",  -0.35,  0.35),
    ("Basin 2",  "basin2",  0.35,  0.65),
    ("Hill 3",   "hill3",   0.65,  1.35),
    ("Basin 3",  "basin3",  1.35,  x[end]),
]

function load_interval_case(ds_g, regiontitle, region_key, region_in, region_out; kk = length(ds_g["t_start"]) - 1)
    b = Float64.(ds_g["b"][:])

    gmix      = ds_g["Gmix_int_$region_key"][:, kk]
    gBF       = ds_g["Gsurf_int_$region_key"][:, kk]
    transport = ds_g["psi_int_$region_key"][:, kk]
    dMdt      = ds_g["dMdt_$region_key"][:, kk]
    R         = ds_g["R_$region_key"][:, kk]

    time   = ds_g["time"][:]
    tstart = ds_g["t_start"][kk]
    tend   = ds_g["t_end"][kk]

    index_tstart = nearest_xi(time, tstart)
    index_tend   = nearest_xi(time, tend)

    index_in  = nearest_xi(x, region_in)
    index_out = nearest_xi(x, region_out)

    ψ = nanmean(ds_g["psi_b"][:, :, index_tstart:index_tend], dims=3)[:, :]
    ψ_in_left  = -ψ[index_in, :]
    ψ_in_right =  ψ[index_out, :]

    fig = Figure(size=(600, 600))
    ax = Axis(fig[1, 1], xlabel="transport and gmix", ylabel="buoyancy",
              title="$regiontitle volume budget, Control Ra=1e8, t = $(round(tstart,digits=1)) to $(round(tend,digits=1))")
    lines!(gmix .+ gBF, b, label=L"\mathcal{G}_{mix} + \mathcal{G}^{bf}", color=:green, linestyle=:dot)
    lines!(transport, b, color=:purple, linestyle=:dot, label=L"\text{transport in}")
    lines!(dMdt, b, color=:pink, label=L"\frac{dM}{dt}")
    lines!(R, b, color=:navyblue, label=L"\text{residual}", linestyle=:dash)
    lines!(ψ_in_right, b, color=:red, label=L"\psi_{in, right}")
    lines!(ψ_in_left, b, color=:dodgerblue, label=L"\psi_{in, left}")
    Legend(fig[1, 2], ax)

    outpath = joinpath(plot_dir, "gmix_budget_$(region_key)_intervalmean.png")
    save(outpath, fig)
    println("saved → $outpath")

    return fig, (; b, gmix, gBF, transport, dMdt, R, ψ_in_left, ψ_in_right, tstart, tend)
end

ds_g = NCDataset(gmix_file)
kk   = length(ds_g["t_start"]) - 1
@printf("using interval %d of %d: t = %.1f → %.1f\n", kk, length(ds_g["t_start"]), ds_g["t_start"][kk], ds_g["t_end"][kk])

cases = Dict{String,Any}()
for (title, key, xin, xout) in regions
    _, data = load_interval_case(ds_g, title, key, xin, xout; kk=kk)
    cases[key] = data
end
close(ds_g)
