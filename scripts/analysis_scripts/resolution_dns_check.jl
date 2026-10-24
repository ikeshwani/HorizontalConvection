# resolution_dns_check.jl
#
# DNS / turbulence-resolving justification numbers for the Methods section.
#
# Nothing here redefines physics that already exists elsewhere in the repo:
#   - equilibrium period   = the same last-interval convention (kk = n_int,
#                             steps_per_interval = 100) used for budget_figure /
#                             the region-decomposed budgets in gmix_CODF.jl.
#                             Reproduced here from segment TIME METADATA ONLY
#                             (buoyancy_seg*.nc / velocities_seg*.nc "time"
#                             vectors) -- no full 3D fields are loaded for this
#                             step, so it's cheap.
#   - ε(x,y,z,t)            = "ε" in oceanostics_seg*.nc.  Per src/simulation.jl
#                             (`indices = (:, Ny÷2, :)`, or `(:,1,:)` when Ny=1),
#                             this is already a single y-slice, not a y-average --
#                             so "handling y consistently" means squeezing that
#                             singleton dimension, not averaging over it.
#   - region masks          = gmix_region_masks(x, z, Lx, Ra) from
#                             src/analysis/regions.jl -- the exact same masks
#                             used for Gmix_col_hill*/basin* in gmix_CODF.jl and
#                             for hill1_mask in hill1_BN_check_centered.jl:
#                               plume          : x < -1.8
#                               boundary_layer : z > zBL, x >= -1.8
#                               basin0/hill1/basin1/hill2/basin2/hill3/basin3 :
#                                   fixed x-bounds, z < zBL
#                             These 9 masks partition the whole domain exactly.
#                             "Interior" (domain \ plume \ BL) = the 7 column
#                             regions; "basins" = basin0+basin1+basin2+basin3,
#                             i.e. Interior minus the three hills.
#
# Two different uses of the BL/plume x-z bands are needed and are kept distinct:
#   (a) grid-spacing summaries: literal "z > zBL across ALL x" / "x < -1.8
#       across ALL z" -- no mutual exclusivity needed, just "how coarse does
#       the grid get in this band".
#   (b) dissipation-fraction / cross-checks / per-region table: the mutually
#       exclusive gmix_region_masks partition, so all regions sum to the
#       domain total.
#
# Run from scripts/ with:
#   LD_LIBRARY_PATH=<path-to-OpenSSL_jll-artifact-lib>:$LD_LIBRARY_PATH \
#     julia --project=../ analysis_scripts/resolution_dns_check.jl

using TopographicHorizontalConvection   # gmix_region_masks, boundary_layer_depth
using NCDatasets
using Statistics
using Printf

# ---- config: the four experiments -------------------------------------------
GRC = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC"

experiments = [
    (label = "Control 1",  dir = joinpath(GRC, "ra1e6_4xstretch_flat_baseforcing_zerostart"),
     segments = 1:19, Ra = 1e6),
    (label = "Seafloor 1", dir = joinpath(GRC, "ra1e6_4xstretch_threehill_baseforcing_zerostart"),
     segments = 1:22, Ra = 1e6),
    (label = "Control 2",  dir = joinpath(GRC, "ra1e8_4xstretch_flat_baseforcing_zerostart"),
     segments = 1:28, Ra = 1e8),
    (label = "Seafloor 2", dir = joinpath(GRC, "ra1e8_4xstretch_threehill_baseforcing_zerostart"),
     segments = 1:34, Ra = 1e8),
]

steps_per_interval = 100     # same as gmix_CODF.jl
x_plume             = -1.8   # same constant as gmix_region_masks

# ---- Pass 1 + Step 5 from gmix_CODF.jl, metadata only ------------------------
# Reproduces time_all (deduplicated across segments) and the interval split,
# returns the LAST interval's [t_start, t_end] -- the equilibrium window.
function equilibrium_window(data_dir, segments, steps_per_interval)
    time_all = Float64[]
    t_last = -Inf
    for s in segments
        bfile = NCDataset(joinpath(data_dir, "buoyancy_seg$(s).nc"))
        t_seg = Float64.(bfile["time"][:])
        close(bfile)
        valid = findall(t_seg .> t_last)
        vfile0 = NCDataset(joinpath(data_dir, "velocities_seg$(s).nc"))
        nt_v   = length(vfile0["time"][:])
        close(vfile0)
        valid  = filter(≤(nt_v), valid)
        isempty(valid) && continue
        append!(time_all, t_seg[valid])
        t_last = t_seg[valid[end]]
    end
    times = time_all
    Nt    = length(times)

    n_int = (Nt - 1) ÷ steps_per_interval
    if n_int == 0
        i_start, i_end, n_int = [1], [Nt], 1
    else
        i_start = [(k - 1) * steps_per_interval + 1 for k in 1:n_int]
        i_end   = i_start .+ steps_per_interval
        if i_end[end] < Nt
            push!(i_start, i_end[end]); push!(i_end, Nt); n_int += 1
        end
    end
    t_start = times[i_start]; t_end = times[i_end]
    kk = n_int
    return t_start[kk], t_end[kk], n_int, Nt
end

# ---- time-average ε(x,z) over an explicit [t_lo, t_hi] window ---------------
# Only ever touches the handful of oceanostics snapshots inside the window.
function eps_equilibrium_mean(data_dir, segments, t_lo, t_hi)
    eps_sum = nothing
    n = 0
    t_last = -Inf
    used_times = Float64[]
    for s in segments
        ofile = joinpath(data_dir, "oceanostics_seg$(s).nc")
        isfile(ofile) || continue
        ds = NCDataset(ofile)
        t_seg = Float64.(ds["time"][:])
        valid = findall(t_seg .> t_last)
        if isempty(valid)
            close(ds); continue
        end
        t_range = valid[1]:valid[end]
        t_last  = t_seg[t_range[end]]
        in_win  = findall(tt -> (tt >= t_lo - 1e-9) && (tt <= t_hi + 1e-9), t_seg[t_range])
        if !isempty(in_win)
            t_idx = t_range[in_win]
            eps_chunk = Float64.(ds["ε"][:, :, :, t_idx])       # [Nx, 1, Nz, n_here]
            if eps_sum === nothing
                eps_sum = zeros(Float64, size(eps_chunk, 1), size(eps_chunk, 2), size(eps_chunk, 3))
            end
            eps_sum .+= dropdims(sum(eps_chunk, dims=4), dims=4)
            n += length(t_idx)
            append!(used_times, t_seg[t_idx])
        end
        close(ds)
    end
    n == 0 && error("no oceanostics snapshots found in equilibrium window [$t_lo, $t_hi] for $data_dir")
    return dropdims(eps_sum ./ n, dims=2), n, used_times   # -> [Nx, Nz]
end

# ---- per-region stats for the table (BL, Plume, hill1, hill2, hill3, basins) --
struct RegionStat
    name::String
    n_wet::Int
    median_eta::Float64
    eta_min::Float64
    maxdxdz::Float64
    max_ratio::Float64
    p99_ratio::Float64
    epsw_ratio::Float64
    share_domain_eps::Float64
    underres_own_pct::Float64
    underres_domain_pct::Float64
end

function region_stats(name, mask, η_2d, coarse_2d, eps_2d, ΔV_2d, domain_eps)
    n_wet = count(mask)
    η_vals     = η_2d[mask]
    ratio_vals = (coarse_2d ./ η_2d)[mask]
    region_eps_cell = (eps_2d .* ΔV_2d)[mask]
    region_eps      = sum(region_eps_cell)

    w = region_eps_cell ./ sum(region_eps_cell)   # ε·dV weights, normalized within region
    epsw_ratio = sum(w .* ratio_vals)

    flagged = ratio_vals .> 1.0
    underres_eps = sum(region_eps_cell[flagged])

    return RegionStat(name, n_wet, median(η_vals), minimum(η_vals), maximum(coarse_2d[mask]),
                       maximum(ratio_vals), quantile(ratio_vals, 0.99), epsw_ratio,
                       100 * region_eps / domain_eps,
                       100 * underres_eps / region_eps,
                       100 * underres_eps / domain_eps)
end

function print_region_stats(r::RegionStat)
    @printf("  %-8s n_wet=%6d  η(med/min)=%.3e/%.3e  max(Δx,Δz)=%.3e  ratio(max/p99)=%.2f/%.2f  ratio(ε-wtd)=%.2f  %%domain ε=%.3f%%  under-res: %%own=%.3f%% %%domain=%.3f%%\n",
            r.name, r.n_wet, r.median_eta, r.eta_min, r.maxdxdz, r.max_ratio, r.p99_ratio,
            r.epsw_ratio, r.share_domain_eps, r.underres_own_pct, r.underres_domain_pct)
end

# ---- per-experiment computation ----------------------------------------------
struct ExpResult
    label::String
    eta_min::Float64
    dxdz_bl::Tuple{Float64,Float64}      # (Δx_max, Δz_max) in BL z-range
    dxdz_plume::Tuple{Float64,Float64}   # (Δx_max, Δz_max) in Plume x-range
    dy_min::Float64
    dy_max::Float64
    interior_pct::Float64
    plume_pct::Float64
    bl_pct::Float64
    underres_pct::Float64
    regions::Vector{RegionStat}          # BL, Plume, hill1, hill2, hill3, basins
end

results = ExpResult[]

for exp in experiments
    println("\n" * "="^78)
    println(exp.label, "  (", exp.dir, ")")
    println("="^78)

    ds1 = NCDataset(joinpath(exp.dir, "buoyancy_seg1.nc"))
    Nx, Nz = ds1.attrib["Nx"], ds1.attrib["Nz"]
    Ra, Pr, b★, H, Lx = ds1.attrib["Ra"], ds1.attrib["Pr"], ds1.attrib["b★"], ds1.attrib["H"], ds1.attrib["Lx"]
    ν = Float64(ds1.attrib["ν"])          # actual ν used by the model config, pulled from output attrs
    x = Float64.(ds1["x_caa"][:])
    z = Float64.(ds1["z_aac"][:])
    Δx_vec = Float64.(ds1["Δx_caa"][:])
    Δy_vec = Float64.(ds1["Δy_aca"][:])   # full Ny here (unlike the y-midplane oceanostics file)
    Δz_vec = Float64.(ds1["Δz_aac"][:])
    wet_2d = ds1["b"][:, 1, :, 2] .!= 0    # second time step, per CLAUDE.md wet-mask convention
    close(ds1)

    ν_check = sqrt(Pr * b★ * H^3 / Ra)
    @printf("  ν (from file attrib)      = %.6e\n", ν)
    @printf("  ν (sqrt(Pr b★ H³/Ra))     = %.6e   (cross-check, should match)\n", ν_check)

    # ---- region masks (reused from src/analysis/regions.jl, not reinvented) --
    zBL = boundary_layer_depth(Lx, Ra)
    region_masks_3d = gmix_region_masks(x, z, Lx, Ra)   # [(name, [Nx,1,Nz] mask), ...]
    region_masks_2d = Dict(nm => dropdims(m, dims=2) .& wet_2d for (nm, m) in region_masks_3d)

    z_idx_bl    = findall(z .> zBL)          # literal BL z-index range, across all x
    x_idx_plume = findall(x .< x_plume)      # literal Plume x-index range, across all z
    @printf("  BL z-range:    z > %.4f  →  z-indices %d:%d (%d of %d), z = %.4f → %.4f\n",
            zBL, z_idx_bl[1], z_idx_bl[end], length(z_idx_bl), Nz, z[z_idx_bl[1]], z[z_idx_bl[end]])
    @printf("  Plume x-range: x < %.4f  →  x-indices %d:%d (%d of %d), x = %.4f → %.4f\n",
            x_plume, x_idx_plume[1], x_idx_plume[end], length(x_idx_plume), Nx, x[x_idx_plume[1]], x[x_idx_plume[end]])

    mask_plume = region_masks_2d["plume"]
    mask_bl    = region_masks_2d["boundary_layer"]
    mask_basins = region_masks_2d["basin0"] .| region_masks_2d["basin1"] .|
                  region_masks_2d["basin2"] .| region_masks_2d["basin3"]
    mask_int   = .!(mask_plume .| mask_bl)   # = hill1+hill2+hill3+basin0..3

    # ---- equilibrium window (reused gmix_CODF.jl convention) ------------------
    t_lo, t_hi, n_int, Nt = equilibrium_window(exp.dir, exp.segments, steps_per_interval)
    @printf("  equilibrium window (kk = n_int = %d of %d total steps): t = %.2f → %.2f\n",
            n_int, Nt, t_lo, t_hi)

    eps_2d, n_eps, used_times = eps_equilibrium_mean(exp.dir, exp.segments, t_lo, t_hi)
    @printf("  ε time-averaged over %d oceanostics snapshot(s): t = %s\n",
            n_eps, string(round.(used_times, digits=2)))

    if any(eps_2d[wet_2d] .< 0)
        nneg = count(eps_2d[wet_2d] .< 0)
        @printf("  ⚠ WARNING: %d wet cells have ε < 0 (numerical noise?) — check before trusting η there\n", nneg)
    end

    # ---- η(x,z) = (ν³/ε)^(1/4), from the TIME-AVERAGED ε field ----------------
    η_2d = (ν^3 ./ eps_2d) .^ (1/4)
    η_min = minimum(η_2d[wet_2d])
    @printf("  η_min (domain-wide, from time-averaged ε)          = %.6e\n", η_min)

    # ---- grid spacing summaries (literal z-range / x-range, part (a)) ---------
    Δx_bl_max = maximum(Δx_vec[i] for i in 1:Nx if any(wet_2d[i, z_idx_bl]))
    Δz_bl_max = maximum(Δz_vec[z_idx_bl])
    Δx_plume_max = maximum(Δx_vec[x_idx_plume])
    Δz_plume_max = maximum(Δz_vec[k] for k in 1:Nz if any(wet_2d[x_idx_plume, k]))

    @printf("  BL region:     Δx_max = %.6e   Δz_max = %.6e   max(Δx,Δz) = %.6e\n",
            Δx_bl_max, Δz_bl_max, max(Δx_bl_max, Δz_bl_max))
    @printf("  Plume region:  Δx_max = %.6e   Δz_max = %.6e   max(Δx,Δz) = %.6e\n",
            Δx_plume_max, Δz_plume_max, max(Δx_plume_max, Δz_plume_max))

    ratio_bl    = Δx_bl_max / Δz_bl_max
    ratio_plume = Δx_plume_max / Δz_plume_max
    diverge_tol = 1.5
    if ratio_bl > diverge_tol || ratio_bl < 1/diverge_tol
        @printf("  ⚠ FLAG: Δx_max/Δz_max = %.2f in BL region — Δx≈Δz simplification does NOT hold locally\n", ratio_bl)
    end
    if ratio_plume > diverge_tol || ratio_plume < 1/diverge_tol
        @printf("  ⚠ FLAG: Δx_max/Δz_max = %.2f in Plume region — Δx≈Δz simplification does NOT hold locally\n", ratio_plume)
    end

    dy_min, dy_max = minimum(Δy_vec), maximum(Δy_vec)
    if dy_min == dy_max
        @printf("  Δy: uniform, Δy = %.6e (max==min exactly)\n", dy_min)
    else
        @printf("  ⚠ FLAG: Δy NOT uniform — min = %.6e, max = %.6e\n", dy_min, dy_max)
    end

    # ---- cell volumes and the local max(Δx,Δz) field --------------------------
    Ly = sum(Δy_vec)
    ΔA_2d = Δx_vec * transpose(Δz_vec)      # [Nx, Nz], Δx(x)*Δz(z)
    ΔV_2d = ΔA_2d .* Ly
    coarse_2d = max.(Δx_vec .* ones(1, Nz), ones(Nx) .* transpose(Δz_vec))   # max(Δx(x), Δz(z)) per cell

    # ---- dissipation fractions (mutually-exclusive gmix_region_masks partition) -
    domain_eps = sum((eps_2d .* ΔV_2d)[wet_2d])
    plume_eps  = sum((eps_2d .* ΔV_2d)[mask_plume])
    bl_eps     = sum((eps_2d .* ΔV_2d)[mask_bl])
    int_eps    = sum((eps_2d .* ΔV_2d)[mask_int])

    plume_pct = 100 * plume_eps / domain_eps
    bl_pct    = 100 * bl_eps    / domain_eps
    int_pct   = 100 * int_eps   / domain_eps
    sum_pct   = plume_pct + bl_pct + int_pct

    @printf("  ∫ε dV fractions:  Plume = %.3f%%   BL = %.3f%%   Interior = %.3f%%   (sum = %.4f%%)\n",
            plume_pct, bl_pct, int_pct, sum_pct)
    if abs(sum_pct - 100) > 0.05
        @printf("  ⚠ FLAG: Plume+BL+Interior = %.4f%%, not ≈100%% — region masks overlap or leave gaps\n", sum_pct)
    end

    # ---- under-resolved fraction: max(Δx,Δz) > η, cell-by-cell (domain-wide) --
    flagged = wet_2d .& (coarse_2d .> η_2d)
    underres_eps = sum((eps_2d .* ΔV_2d)[flagged])
    underres_pct = 100 * underres_eps / domain_eps
    @printf("  Under-resolved cells (max(Δx,Δz) > η): %d of %d wet cells, %.3f%% of ∫ε dV\n",
            count(flagged), count(wet_2d), underres_pct)

    # ---- per-region table: BL, Plume, hill1, hill2, hill3, basins -------------
    region_list = [
        ("BL",     mask_bl),
        ("Plume",  mask_plume),
        ("hill1",  region_masks_2d["hill1"]),
        ("hill2",  region_masks_2d["hill2"]),
        ("hill3",  region_masks_2d["hill3"]),
        ("basins", mask_basins),
    ]
    region_results = [region_stats(nm, m, η_2d, coarse_2d, eps_2d, ΔV_2d, domain_eps) for (nm, m) in region_list]

    println("  --- per-region table ---")
    for r in region_results
        print_region_stats(r)
    end

    # ---- cross-check: hill1+hill2+hill3+basins == Interior ---------------------
    hills_mask = region_masks_2d["hill1"] .| region_masks_2d["hill2"] .| region_masks_2d["hill3"]
    n_hills_basins = count(hills_mask .| mask_basins)
    n_int_cells    = count(mask_int)
    eps_hills_basins = sum((eps_2d .* ΔV_2d)[hills_mask .| mask_basins])
    @printf("  Cross-check hill1+hill2+hill3+basins vs Interior: cells %d vs %d, ∫ε dV %.6e vs %.6e\n",
            n_hills_basins, n_int_cells, eps_hills_basins, int_eps)
    if n_hills_basins != n_int_cells || abs(eps_hills_basins - int_eps) / int_eps > 1e-6
        @printf("  ⚠ FLAG: hill1+hill2+hill3+basins does NOT equal Interior — region masks overlap or leave gaps\n")
    end

    for nm in ("hill1", "hill2", "hill3")
        @printf("  %s wet-cell count = %d (immersed-boundary mask check)\n", nm, count(region_masks_2d[nm]))
    end

    push!(results, ExpResult(exp.label, η_min, (Δx_bl_max, Δz_bl_max), (Δx_plume_max, Δz_plume_max),
                              dy_min, dy_max, int_pct, plume_pct, bl_pct, underres_pct, region_results))
end

# ---- summary table -------------------------------------------------------------
println("\n" * "="^100)
println("SUMMARY — resolution / DNS-check numbers for the Methods table")
println("="^100)
@printf("%-12s %12s %14s %14s %10s %10s %10s\n",
        "Experiment", "η_min", "Δx,z(BL,max)", "Δx,z(Plume,max)", "Δy", "%Interior", "%under-res")
for r in results
    @printf("%-12s %12.4e %7.2e/%6.2e %7.2e/%6.2e %10.4e %9.2f%% %9.2f%%\n",
            r.label, r.eta_min, r.dxdz_bl[1], r.dxdz_bl[2], r.dxdz_plume[1], r.dxdz_plume[2],
            r.dy_min, r.interior_pct, r.underres_pct)
end

# ---- plain-language hill resolution verdict ------------------------------------
# PASS:     < 1% of the hill's own ε comes from under-resolved cells (max(Δx,Δz) > η)
# MARGINAL: 1-10%
# FAIL:     >= 10%
println("\n" * "="^100)
println("HILL RESOLUTION VERDICT (for the Methods text)")
println("="^100)
for r in results
    println("\n", r.label, ":")
    for nm in ("hill1", "hill2", "hill3")
        rs = only(filter(x -> x.name == nm, r.regions))
        verdict = rs.underres_own_pct < 1.0 ? "PASS" :
                  rs.underres_own_pct < 10.0 ? "MARGINAL" : "FAIL"
        @printf("  %s: %s — %.2f%% of %s's own ε is under-resolved (max(Δx,Δz)/η: max=%.2f, p99=%.2f, ε-weighted mean=%.2f), carries %.2f%% of domain ε\n",
                nm, verdict, rs.underres_own_pct, nm, rs.max_ratio, rs.p99_ratio, rs.epsw_ratio, rs.share_domain_eps)
    end
end
