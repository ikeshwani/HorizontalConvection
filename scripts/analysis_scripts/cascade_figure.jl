# cascade_figure.jl
#
# Presentation figure: turns region_contours.jl's three separate per-hill
# "shell" plots (basin0 | hill1 | basin1 -- shell [...]) into one full-domain
# panel showing the b_in(n)/b_out(n) bottom-water shell for each of the three
# hills, in a sequential palette that lightens left to right -- "bottom water
# gets lighter at each sill." (The 4th, basin3-bottom-water band was dropped
# per feedback: it had no downstream-sill-derived threshold to justify it and
# its own message -- "nothing denser than b_out(hill3) gets past sill 3" -- is
# already fully carried by the 3 real bands.)
#
# The b_in/b_out THRESHOLDS AND THE PHYSICS BEHIND THEM ARE NOT RECOMPUTED
# HERE -- this reuses region_contours.jl's own boundary_threshold function
# and chaining logic verbatim (same buoyancy_seg<last_seg>.nc scan, same
# conservative min-over-time-in-the-segment convention), so the four values
# are read out of that code path, not typed in. Confirmed to reproduce
# (-0.3632, -0.3534, -0.3430, -0.3385); the caller's quoted b_in(1)=-0.3621
# came from a shorter averaging window elsewhere in this project -- scanning
# the full last segment (150 snapshots vs a ~100-snapshot window) can only
# push the conservative minimum colder, never warmer, which is exactly the
# ~0.001 direction of the discrepancy.
#
# Seafloor Ra=1e8 only, last segment (34), last snapshot (t=1000.0) --
# matching region_contours.jl's own snapshot choice for its shell plots.
#
# Bathymetry: drawn from the ANALYTIC seafloor_profile(x, H, Lx, h₀_frac,
# numhill) (regions.jl), sampled on a dense x grid, and drawn LAST (on top of
# the shell contours) -- not from the saved bottom_height field or the
# buoyancy field's own dry-cell mask. The buoyancy field b2d is only known at
# the simulation's finite grid resolution, so any contourf/contour boundary
# that runs along the immersed boundary is a staircase at grid resolution;
# drawing the true smooth analytic hill on top afterward cleanly covers that
# staircase instead of trying to patch it with nan_color tricks.

using TopographicHorizontalConvection   # boundary_layer_depth, seafloor_profile
using NCDatasets
using CairoMakie
using Printf

# ---- config ----
data_dir = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
plot_dir = joinpath(data_dir, "figures")
mkpath(plot_dir)
last_seg = 34
buoyancy_file = joinpath(data_dir, "buoyancy_seg$(last_seg).nc")

# ---- grid + wet mask (mirrors region_contours.jl's own Pass 0) ------------
ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
H  = Float64(ds1.attrib["H"])
Lx = Float64(ds1.attrib["Lx"])
h₀_frac = Float64(ds1.attrib["h₀"]) / H   # saved attribute is h₀ = h₀_frac·H
x  = Float64.(ds1["x_caa"][:])
y  = Float64.(ds1["y_aca"][:])
z  = Float64.(ds1["z_aac"][:])
wet = ds1["b"][:, :, :, 2] .!= 0
close(ds1)
numhill = 3   # "threehill" experiment -- matches hill_bounds below, not a free parameter here

# ---- region column bounds (same x-ranges used throughout this whole
# project's region-decomposed diagnostics; used here only to place band/sill
# labels, not to restrict where a band is allowed to appear) ----------------
col_bounds = [
    ("basin0", -1.8,  -1.35), ("hill1", -1.35, -0.65), ("basin1", -0.65, -0.35),
    ("hill2",  -0.35,  0.35), ("basin2",  0.35,  0.65), ("hill3",   0.65,  1.35),
    ("basin3",  1.35,  Inf),
]
hill_names  = ["hill1", "hill2", "hill3"]
hill_bounds = [(nm, xlo, xhi) for (nm, xlo, xhi) in col_bounds if nm in hill_names]

# ---- boundary_threshold + chaining: VERBATIM from region_contours.jl ------
# (the "physics" the caller said not to change). Conservative = min-over-
# every-snapshot-in-the-last-segment column minimum -- the exact buoyancy
# below which transport through that boundary column is provably zero.
function boundary_threshold(buoyancy_file, x_target, x, wet)
    ix = argmin(abs.(x .- x_target))
    ds = NCDataset(buoyancy_file)
    t_seg = ds["time"][:]
    b_col_seg = Array{Float64}(ds["b"][ix, :, :, :])   # [Ny, Nz, Nt]
    close(ds)
    wet_col = wet[ix, :, :]
    nt = length(t_seg)
    b_t = [minimum(@view(b_col_seg[:, :, k])[wet_col]) for k in 1:nt]
    return (; x_used=x[ix], t=t_seg, b_t, conservative=minimum(b_t))
end

interface_xs = [hill_bounds[1][2]]                              # hill1's own left edge
append!(interface_xs, [xhi for (nm, xlo, xhi) in hill_bounds])  # every hill's own right edge
println("computing b_in/b_out thresholds from the raw buoyancy field (region_contours.jl's own method, not hardcoded)...")
thresholds = [boundary_threshold(buoyancy_file, xt, x, wet) for xt in interface_xs]
b1, b2, b3, b4 = [th.conservative for th in thresholds]   # b_in(1), b_out(1)=b_in(2), b_out(2)=b_in(3), b_out(3)

println("\nthreshold values used (from the reused region_contours.jl code path, at t=1000.0's segment):")
for (k, th) in enumerate(thresholds)
    @printf("  interface %d: x=%.4f  b_conservative=%.4f\n", k, th.x_used, th.conservative)
end
@printf("  => b_in(hill1)=%.4f  b_out(hill1)=b_in(hill2)=%.4f  b_out(hill2)=b_in(hill3)=%.4f  b_out(hill3)=%.4f\n",
        b1, b2, b3, b4)

# 3 bands only: hill1, hill2, hill3's own b_in→b_out shells. (A 4th band for
# basin3's bottom water was dropped -- it had no downstream-sill-derived
# threshold, and the point it was making, "nothing denser than b_out(hill3)
# gets past sill 3," already reads directly off band 3's own outer edge.)
edges = (b1, b2, b3, b4)

# ---- the equilibrium snapshot: last step of the last segment, t=1000.0 ----
ds_last = NCDataset(buoyancy_file)
it    = length(ds_last["time"][:])
t_val = ds_last["time"][it]
b_full = Array{Float64}(ds_last["b"][:, :, :, it])
close(ds_last)
b_full[.!wet] .= NaN
iy = argmin(abs.(y .- y[end] / 4))    # same y-slice convention as region_contours.jl / single_contour_efficiency.jl
b2d = b_full[:, iy, :]                # [Nx, Nz]
@printf("\nsnapshot: segment %d, step %d, t=%.1f, y-slice iy=%d (y=%.4f)\n", last_seg, it, t_val, iy, y[iy])

# ---- sanity checks: does each band overlap the next, and does it stay
# upstream of its own sill? -----------------------------------------------
println("\nband masks (over the FULL domain, not restricted to any x-range -- a band showing up")
println("outside its 'home' hill is a real result to report, not something to suppress):")
masks = Vector{BitMatrix}(undef, 3)
for n in 1:3
    lo, hi = edges[n], edges[n+1]
    masks[n] = (b2d .>= lo) .& (b2d .< hi) .& .!isnan.(b2d)
end

# overlap check
any_overlap = false
for n in 1:3, m in (n+1):3
    global any_overlap
    ov = count(masks[n] .& masks[m])
    if ov > 0
        println("  ⚠ band $n and band $m OVERLAP in $ov cells -- should be impossible for contiguous, non-overlapping b-ranges")
        any_overlap = true
    end
end
any_overlap || println("  no overlap between any pair of bands (confirmed cell-by-cell, not just assumed from contiguous b-edges)")

# x-range / sill-leak check: band n's own downstream sill is interface_xs[n+1]
# (b1's home hill = hill1, whose downstream sill sits at interface_xs[2], etc.)
band_names = ("Band 1 (hill1: b_in→b_out)", "Band 2 (hill2)", "Band 3 (hill3)")
for n in 1:3
    cols_with_band = [i for i in 1:Nx if any(@view masks[n][i, :])]
    if isempty(cols_with_band)
        @printf("  %-30s  EMPTY -- no cells fall in [%.4f, %.4f) anywhere in the domain\n", band_names[n], edges[n], edges[n+1])
        continue
    end
    xlo, xhi = x[minimum(cols_with_band)], x[maximum(cols_with_band)]
    @printf("  %-30s  x-range with nonzero area: [%.4f, %.4f]\n", band_names[n], xlo, xhi)
    sill_x = interface_xs[n+1]
    if xhi > sill_x
        @printf("      -> extends %.4f past its own sill (x=%.4f) into the next basin -- reporting, not hiding\n", xhi - sill_x, sill_x)
    else
        @printf("      -> stays upstream of its own sill (x=%.4f), as expected\n", sill_x)
    end
end

# ---- figure: full domain, no buoyancy colormap, smooth dark bathymetry,
# 3 sequential-palette shells, threshold isopycnals, no text labels/gridlines
x̂ = x ./ H   # H=1 currently, but computed properly rather than assumed
ẑ = z ./ H

# dense analytic bathymetry (regions.jl's own seafloor_profile, NOT the saved
# bottom_height field or the buoyancy field's dry-cell mask) -- sampled far
# finer than the simulation grid so its outline is perfectly smooth.
x_dense = range(x[1], x[end]; length=20 * Nx)
zb_dense = seafloor_profile(x_dense, H, Lx, h₀_frac, numhill)
x̂_dense = x_dense ./ H
zb_dense_hat = zb_dense ./ H

# ColorBrewer "Blues", 3-class sequential (dark navy -> pale), hardcoded for
# reliability rather than relying on a specific colormap's default ordering.
band_colors = ["#08306b", "#3182bd", "#9ecae1"]
bathy_color = "#2b2b2b"   # dark neutral, not pure black

fig = Figure(size=(1800, 760))   # ~2.37:1, inside the requested 2:1-2.5:1 target
ax = Axis(fig[1, 1];
    xlabel = L"x / H",
    ylabel = L"z / H",
    title  = "Bottom water gets lighter at each sill.",
    titlesize = 24, xlabelsize = 18, ylabelsize = 18,
    xticklabelsize = 13, yticklabelsize = 13,
    limits = (x̂[1], x̂[end], ẑ[1], 0.0),
    backgroundcolor = :white,
    xgridvisible = false, ygridvisible = false,
)

# 3 shells, dark -> light, each with the same contourf/fill logic as
# region_contours.jl's plot_hill_shell (contourf between two levels, single-
# color colormap, transparent outside), plus a thin black outline.
for n in 1:3
    lo, hi = edges[n], edges[n+1]
    contourf!(ax, x̂, ẑ, b2d; levels=[lo, hi], colormap=[band_colors[n]],
              extendlow=:transparent, extendhigh=:transparent, nan_color=:transparent)
    contour!(ax, x̂, ẑ, b2d; levels=[lo, hi], color=:black, linewidth=0.6, nan_color=:transparent)
end

# threshold isopycnals across the WHOLE domain -- contour! draws a level
# wherever it occurs in the field, so each one visibly terminates exactly at
# its sill (or at the surface/topography) with no extra masking needed.
contour!(ax, x̂, ẑ, b2d; levels=[b2, b3, b4], color=:black, linewidth=1.0, nan_color=:transparent)
# b_in(1) thickened: this is the coldest class, created at the plume/surface
# far to the left, and its contour there is otherwise too thin to read.
contour!(ax, x̂, ẑ, b2d; levels=[b1], color=:black, linewidth=1.8, nan_color=:transparent)

# bathymetry drawn LAST, on top of the shells -- the buoyancy field's own dry-
# cell mask is only known at grid resolution, so the shell contours above run
# along a staircase near the immersed boundary; the true smooth analytic hill
# drawn afterward covers that staircase cleanly instead of trying to mask it.
band!(ax, x̂_dense, fill(ẑ[1], length(x_dense)), zb_dense_hat; color=bathy_color)

# no sill labels, no band buoyancy-range annotations, no gridlines -- left to
# the user to add by hand in their own slide.

outpng = joinpath(plot_dir, "cascade_figure.png")
outpdf = joinpath(plot_dir, "cascade_figure.pdf")
save(outpng, fig; px_per_unit=300/72)   # true 300 dpi given the Figure size is in points
save(outpdf, fig)
println("\nsaved -> $outpng")
println("saved -> $outpdf")

# ---- separate small staircase figure (b vs x, 4 threshold points, drawn as
# steps) -- kept OUT of the main figure per the task's own fallback, to avoid
# cluttering it -------------------------------------------------------------
fig2 = Figure(size=(500, 380))
ax2 = Axis(fig2[1, 1], xlabel=L"x / H", ylabel=L"b",
           title="Threshold isopycnals (chained b_in/b_out)", titlesize=14,
           xlabelsize=13, ylabelsize=13)
xs4 = interface_xs ./ H
bs4 = [b1, b2, b3, b4]
stairs!(ax2, xs4, bs4; step=:post, color=:black, linewidth=1.5)
scatter!(ax2, xs4, bs4; color=vcat(band_colors, ["#deebf7"]), markersize=10)
outpng2 = joinpath(plot_dir, "cascade_staircase.png")
save(outpng2, fig2; px_per_unit=300/72)
println("saved -> $outpng2")
