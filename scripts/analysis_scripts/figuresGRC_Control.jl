using TopographicHorizontalConvection   # physics: seafloor_profile, boundary_layer_depth
using NCDatasets
using NaNStatistics
using CairoMakie
using Statistics
using Printf
using LaTeXStrings

# =========================================================
# PARAMETERS — Control (flat bottom) experiment
# =========================================================
experiment  = "Control"    # label used in titles
Ra_str      = "RA1e8"       # label used in titles
seg_range   = 1:28
avg_window  = 10.0          # time units to average at end of run

numhill     = 0
h₀_frac     = 0.0

# Self-contained per-run folder (new layout): segments, derived G_mix, figures/.
GRC       = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC"
data_dir  = joinpath(GRC, "ra1e8_4xstretch_flat_baseforcing_zerostart")
plot_dir  = joinpath(data_dir, "figures")
mkpath(plot_dir)

# =========================================================
# grid metadata
# =========================================================
ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
x   = Float64.(ds1["x_caa"][:])
z   = Float64.(ds1["z_aac"][:])
Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
Lx  = Float64(ds1.attrib["Lx"])
H   = Float64(ds1.attrib["H"])
b★  = Float64(ds1.attrib["b★"])
Ra  = Float64(ds1.attrib["Ra"])
ν   = Float64(ds1.attrib["ν"])    # actual run value, not recomputed from Ra
Pr  = Float64(ds1.attrib["Pr"])
κ   = ν / Pr
close(ds1)

# =========================================================
# region boundaries
# =========================================================
zBL      = boundary_layer_depth(Lx, Ra)
x_plume  = -1.8
x_sub_BL = [-1.35, -0.65, -0.35, 0.35, 0.65, 1.35]

z_frac_BL = (zBL - z[1]) / (z[end] - z[1])

# =========================================================
# analytic seafloor profile (flat for Control)
# =========================================================
z_sf = seafloor_profile(x, H, Lx, h₀_frac, numhill)

# =========================================================
# load ψ — time-averaged over last avg_window time units, computed
# directly from velocities_seg#.nc (get_ψ, physical-space streamfunction:
# src/analysis/streamfunction.jl).  The current CODF gmix files only save
# psi_b (buoyancy-space) -- there's no physical-space psi(x,z,t) in them
# any more, so this bypasses the gmix file entirely for this quantity.
# get_ψ's docstring documents ψ ≈ -0.004 for the Ra1e8 hill run, matching
# the ψ_lim = 0.004 colorrange hardcoded below -- same convention.
#
# avg_window (10 time units) is short relative to a full segment, so the
# last segment alone covers it; no need for the multi-segment dedup scan
# the b/χ/ε loaders below use.
# =========================================================
println("computing ψ from velocities_seg$(last(seg_range)).nc...")
ψ_mean, t_end, Ly = let
    vfile   = NCDataset(joinpath(data_dir, "velocities_seg$(last(seg_range)).nc"))
    t_seg   = Float64.(vfile["time"][:])
    t_end   = t_seg[end]
    in_win  = findall(t_seg .>= t_end - avg_window)
    t_win   = in_win[1]:in_win[end]
    Δy_vec  = Float64.(vfile["Δy_aca"][:])
    Δz_vec  = Float64.(vfile["Δz_aac"][:])
    u_chunk = Array(vfile["u"][1:Nx, :, :, t_win])
    close(vfile)
    @printf("ψ: averaging %d steps from segment %d (t = %.1f → %.1f)\n",
            length(t_win), last(seg_range), t_seg[t_win[1]], t_end)
    ψ_chunk = get_ψ(u_chunk, Δy_vec, Δz_vec, Nx, Nz, length(t_win))   # [Nx, Nz, n]
    dropdims(mean(Float64.(ψ_chunk), dims=3), dims=3), t_end, sum(Δy_vec)
end

# ---- nondimensionalize: ψ̂ = ψ / (κ·Ly) --------------------------------------
# Ra here was varied by shrinking ν (and κ=ν/Pr) at fixed b★, not by changing
# the forcing strength -- so the raw-dimensional ψ conflates the shrinking
# diffusivity scale with the actual forcing-driven circulation strength (this
# is why the Ra=1e6 run's raw ψ looked LARGER than Ra=1e8's, backwards from
# what stronger forcing should give). κ·Ly is a genuine volume-flux scale
# ([L²/T]·[L] = [L³/T], matching ψ's own units exactly -- ψ is the FULL
# y-integrated transport, get_ψ's `nansum(u·Δy...)`, not a per-unit-Ly
# average, so dividing by Ly first removes that domain-width dependence,
# then dividing by κ nondimensionalizes what's left), so ψ̂ isolates the part
# that should scale monotonically with the actual forcing/Ra.
ψ̂_mean = ψ_mean ./ (κ * Ly)
@printf("nondimensionalizing ψ: ν=%.4e  Pr=%.4e  κ=%.4e  Ly=%.4e  κ·Ly=%.4e\n", ν, Pr, κ, Ly, κ*Ly)
@printf("  max|ψ̂| = %.4e\n", maximum(abs, ψ̂_mean))

# =========================================================
# load b — y- and time-averaged over last avg_window time units
# =========================================================
b_mean = let
    println("loading b from segments...")
    b_sum  = zeros(Float64, Nx, Nz)
    n_tavg = 0
    t_last = -Inf

    for s in seg_range
        bfile  = NCDataset(joinpath(data_dir, "buoyancy_seg$(s).nc"))
        t_seg  = bfile["time"][:]
        valid  = findall(t_seg .> t_last)
        isempty(valid) && (close(bfile); continue)

        t_range = valid[1]:valid[end]
        t_last  = t_seg[t_range[end]]

        in_win = findall(t_seg[t_range] .>= t_end - avg_window)
        if !isempty(in_win)
            t_win   = t_range[in_win[1]:in_win[end]]
            b_chunk = Float64.(bfile["b"][:, :, :, t_win])  # [Nx, Ny, Nz, n]
            b_sum  .+= dropdims(sum(b_chunk, dims=(2, 4)), dims=(2, 4))
            n_tavg += length(t_win) * Ny
        end
        close(bfile)
    end

    n_tavg == 0 && error("no b time steps found in averaging window (t ≥ $(t_end - avg_window))")
    @printf("b: averaged over %d time steps × %d y-levels (segments)\n", n_tavg ÷ Ny, Ny)
    Float32.(b_sum ./ n_tavg)
end   # [Nx, Nz]

# =========================================================
# buoyancy contour levels — Ra=1e8 list matches figuresGRC.jl exactly, so the
# hill and control Ra=1e8 psi_contour plots are directly comparable.
# =========================================================
if Ra == 1e8
    b_levels = b★ .* [-0.8, -0.5, -0.353, -0.34, -0.32, -0.30, -0.1, 0.0, 0.25, 0.75]
else
    b_levels = b★ .* [-0.3, -0.28, -0.25, -0.2, -0.1, 0.0, 0.25, 0.75]
end
# =========================================================
# figure — fully nondimensional: x/Lx, z/H, b/b★, ψ̂ = ψ/(κ·Ly).
# Scoped to just this ψ figure for now (x, z, b_mean, b_levels stay
# dimensional below for the still-dimensional χ/ε figures).
# =========================================================
x̂ = x ./ Lx
ẑ = z ./ H
b̂_mean   = b_mean ./ b★
b̂_levels = b_levels ./ b★   # = the plain multiplier list b_levels was already built from (b_levels = b★ .* [...])
ẑBL      = zBL / H
x̂_plume  = x_plume / Lx
x̂_sub_BL = x_sub_BL ./ Lx

fig = Figure(size=(1100, 400))
ax  = Axis(fig[1, 1];
    xlabel         = L"x / L_x",
    ylabel         = L"z / H",
    title          = "$(experiment)  Ra = $(Ra_str) — time-mean ψ̂ with b/b★ contours (last $(avg_window) τ)",
    limits         = (x̂[1], x̂[end], ẑ[1], 0.0),
    titlesize      = 26,
    xlabelsize     = 20,
    ylabelsize     = 20,
    xticklabelsize = 14,
    yticklabelsize = 14,
)

ψ_lim = 200.0   # shared across all 4 experiments (Control/Seafloor × Ra1e6/Ra1e8); note Control-Ra1e8's max|ψ̂|=209.55 slightly clips at this limit
hm = heatmap!(ax, x̂, ẑ, ψ̂_mean; colormap=:balance, colorrange=(-ψ_lim, ψ_lim))
Colorbar(fig[1, 2], hm; label=L"\hat{\psi} = \psi / (\kappa L_y)", labelsize=18, ticklabelsize=14)

# buoyancy contours
contour!(ax, x̂, ẑ, b̂_mean; levels=b̂_levels, color=:black, linewidth=0.7, labels=true, labelsize=9)

# plume boundary — full height
vlines!(ax, x̂_plume; color=(:white, 0.85), linewidth=2.5, linestyle=:dash)

# BL depth — full width
hlines!(ax, ẑBL; color=(:white, 0.85), linewidth=2.5, linestyle=:dash)

# sub-BL region boundaries
for xb in x̂_sub_BL
    vlines!(ax, xb; ymax=z_frac_BL, color=(:white, 0.85), linewidth=2.0, linestyle=:dot)
end

# region labels — z placed at 75 % of full depth to avoid the near-zero ψ band
let region_label_data = [
    ((x̂[1]    + x̂_plume) / 2,  ẑ[1] * 0.75,   "Plume"),
    ((x̂_plume + x̂[end])  / 2,  ẑBL  / 2,      "BL"),
    ((-1.8/Lx  + -1.35/Lx) / 2,  ẑ[1] * 0.75,   "Basin 0"),
    ((-1.35/Lx + -0.65/Lx) / 2,  ẑ[1] * 0.75,   "Hill 1"),
    ((-0.65/Lx + -0.35/Lx) / 2,  ẑ[1] * 0.75,   "Basin 1"),
    ((-0.35/Lx +  0.35/Lx) / 2,  ẑ[1] * 0.75,   "Hill 2"),
    (( 0.35/Lx +  0.65/Lx) / 2,  ẑ[1] * 0.75,   "Basin 2"),
    (( 0.65/Lx +  1.35/Lx) / 2,  ẑ[1] * 0.75,   "Hill 3"),
    (( 1.35/Lx +  x̂[end])  / 2,  ẑ[1] * 0.75,   "Basin 3"),
]
    for (xc, zc, lab) in region_label_data
        text!(ax, xc, zc; text=lab, color=:white, fontsize=11, align=(:center, :center))
    end
end

outpath = joinpath(plot_dir, "psi_contour.png")
save(outpath, fig; px_per_unit=2)
println("saved → $outpath")

# =========================================================
# load χ and ε — time-averaged over last avg_window time units
# reads from oceanostics segment files
# =========================================================
println("loading χ and ε from oceanostics segments...")
chi_mean, eps_mean = let
    chi_sum    = zeros(Float64, Nx, Nz)
    eps_sum    = zeros(Float64, Nx, Nz)
    n_oce      = 0
    t_last_oce = -Inf

    for s in seg_range
        ofile = joinpath(data_dir, "oceanostics_seg$(s).nc")
        isfile(ofile) || continue
        ds_o  = NCDataset(ofile)
        t_seg = Float64.(ds_o["time"][:])
        valid = findall(t_seg .> t_last_oce)
        isempty(valid) && (close(ds_o); continue)

        t_range    = valid[1]:valid[end]
        t_last_oce = t_seg[t_range[end]]

        in_win = findall(t_seg[t_range] .>= t_end - avg_window)
        if !isempty(in_win)
            t_win     = t_range[in_win[1]:in_win[end]]
            chi_chunk = Float64.(ds_o["χ"][:, 1, :, t_win])   # [Nx, Nz, n]
            eps_chunk = Float64.(ds_o["ε"][:, 1, :, t_win])   # [Nx, Nz, n]
            chi_sum  .+= dropdims(sum(chi_chunk, dims=3), dims=3)
            eps_sum  .+= dropdims(sum(eps_chunk, dims=3), dims=3)
            n_oce    += length(t_win)
        end
        close(ds_o)
    end

    n_oce == 0 && error("no oceanostics time steps found in averaging window (t ≥ $(t_end - avg_window))")
    @printf("χ,ε: averaged over %d steps\n", n_oce)

    Float32.(chi_sum ./ n_oce), Float32.(eps_sum ./ n_oce)
end

# log10; set non-positive (dry cells / zeros) to NaN
chi_log = map(v -> v > 0 ? Float32(log10(v)) : NaN32, chi_mean)
eps_log = map(v -> v > 0 ? Float32(log10(v)) : NaN32, eps_mean)

# =========================================================
# χ figure
# =========================================================
let
    valid_chi = filter(!isnan, chi_log[:])
    clim_lo   = quantile(valid_chi, 0.02)
    clim_hi   = quantile(valid_chi, 0.98)

    fig = Figure(size=(1100, 400))
    ax  = Axis(fig[1, 1];
        xlabel         = "x / H",
        ylabel         = "z / H",
        title          = "$(experiment)  Ra = $(Ra_str) — time-mean log₁₀(χ) with b contours (last $(avg_window) τ)",
        limits         = (x[1], x[end], z[1], 0.0),
        titlesize      = 26,
        xlabelsize     = 20,
        ylabelsize     = 20,
        xticklabelsize = 14,
        yticklabelsize = 14,
    )

    hm = heatmap!(ax, x, z, chi_log; colormap=:delta, colorrange=(clim_lo, clim_hi))
    Colorbar(fig[1, 2], hm; label="log₁₀(χ)", labelsize=18, ticklabelsize=14)

    contour!(ax, x, z, b_mean; levels=b_levels, color=:black, linewidth=0.7, labels=true, labelsize=9)

    vlines!(ax, x_plume; color=(:white, 0.85), linewidth=2.5, linestyle=:dash)
    hlines!(ax, zBL;     color=(:white, 0.85), linewidth=2.5, linestyle=:dash)
    for xb in x_sub_BL
        vlines!(ax, xb; ymax=z_frac_BL, color=(:white, 0.85), linewidth=2.0, linestyle=:dot)
    end

    outpath = joinpath(plot_dir, "chi_contour.png")
    save(outpath, fig; px_per_unit=2)
    println("saved → $outpath")
end

# =========================================================
# ε figure
# =========================================================
let
    valid_eps = filter(!isnan, eps_log[:])
    clim_lo   = quantile(valid_eps, 0.02)
    clim_hi   = quantile(valid_eps, 0.98)

    fig = Figure(size=(1100, 400))
    ax  = Axis(fig[1, 1];
        xlabel         = "x / H",
        ylabel         = "z / H",
        title          = "$(experiment)  Ra = $(Ra_str) — time-mean log₁₀(ε) with b contours (last $(avg_window) τ)",
        limits         = (x[1], x[end], z[1], 0.0),
        titlesize      = 26,
        xlabelsize     = 20,
        ylabelsize     = 20,
        xticklabelsize = 14,
        yticklabelsize = 14,
    )

    hm = heatmap!(ax, x, z, eps_log; colormap=:curl, colorrange=(clim_lo, clim_hi))
    Colorbar(fig[1, 2], hm; label="log₁₀(ε)", labelsize=18, ticklabelsize=14)

    contour!(ax, x, z, b_mean; levels=b_levels, color=:black, linewidth=0.7, labels=true, labelsize=9)

    vlines!(ax, x_plume; color=(:white, 0.85), linewidth=2.5, linestyle=:dash)
    hlines!(ax, zBL;     color=(:white, 0.85), linewidth=2.5, linestyle=:dash)
    for xb in x_sub_BL
        vlines!(ax, xb; ymax=z_frac_BL, color=(:white, 0.85), linewidth=2.0, linestyle=:dot)
    end

    outpath = joinpath(plot_dir, "epsilon_contour.png")
    save(outpath, fig; px_per_unit=2)
    println("saved → $outpath")
end
