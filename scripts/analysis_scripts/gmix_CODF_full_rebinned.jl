using TopographicHorizontalConvection
using NCDatasets
using NaNStatistics
using Statistics
using Printf

# ==============================================================================
# gmix_CODF_full_rebinned.jl
#
# Same CODF (convergence-of-diffusive-flux) budget as gmix_CODF.jl (the
# original full-run, single-frozen-axis pipeline), but with the buoyancy axis
# actively rebuilt every `steps_per_interval` output steps across the WHOLE
# run instead of frozen once from a single snapshot -- the same fix
# gmix_CODF_equilibrium.jl validated on just the final segment, now applied
# to every segment.
#
# gmix_CODF_equilibrium.jl's two-axis design (LOCAL axis rebuilt per chunk,
# one COMMON axis for storage) assumed everything lived in ONE segment file,
# loaded whole into memory. That doesn't hold for the full run: chunks are
# ~steps_per_interval+1 (~101) steps wide, segments are ~150 steps, so a
# 10-second chunk can straddle two consecutive segment files. This script
# generalizes the two-axis design across segment boundaries:
#
#   - Pass 1 builds ONE deduplicated global time vector across every segment
#     (mirrors gmix_CODF.jl's Pass 1 exactly), plus a global-index ->
#     (segment, local-index) map, since Pass 2 needs to know which file(s) to
#     read for any given chunk of global indices.
#   - Chunk boundaries (i_start/i_end/n_int) are computed on the GLOBAL time
#     axis, so the 10-second cadence is continuous across the whole run --
#     no per-segment leftover/reset chunk at every segment boundary.
#   - the COMMON output axis is built by pooling buoyancy at every chunk
#     boundary (~2 samples/chunk, ~200 total across t=0->1000) instead of
#     every snapshot of one segment (~150) or a single snapshot (the original
#     bug). This keeps memory bounded (~3 GB pooled) while still spanning the
#     full transient-to-equilibrium buoyancy range, not just the equilibrium
#     tail.
#   - Pass 2 loads each chunk's b/u data by grouping its global indices by
#     segment (seg_of_global is monotonic non-decreasing, since the global
#     time vector is just segments concatenated in order) and opening each
#     involved segment file once per chunk that touches it -- a segment gets
#     opened at most twice (once per neighboring chunk it straddles into),
#     not once per chunk.
#
# Everything else -- conv_dV_snapshot, gmix_region, volume_below,
# gsurface_col, interp_series, the per-chunk local-axis-then-interpolate
# computation, the per-column interval budget -- is copied verbatim from
# gmix_CODF_equilibrium.jl.
# ==============================================================================

# ---- config ----
experiment = "control"          # "control" (flat bottom) or "hill" (3-hill GRC)
Ra         = 1e8             # 1e8 or 1e6
n_b_bins   = 101             # bin EDGES, both LOCAL (per chunk) and COMMON axes
λ_bins     = 1.0             # blended-axis λ (1.0 = pure volume quantile)

output_dt           = 0.1    # buoyancy/velocity output cadence, in time units
steps_per_interval  = 100    # rebuild the local axis every this many output steps
rebin_dt            = steps_per_interval * output_dt   # time units between axis rebuilds

if Ra == 1e8
    Ra_tag, Ra_str = "ra1e8", "RA1e8"
elseif Ra == 1e6
    Ra_tag, Ra_str = "ra1e6", "RA1e6"
else
    error("unsupported Ra: $Ra (use 1e8 or 1e6)")
end

if experiment == "control"
    topo, tag = "flat", "Control"
    segments = Ra == 1e8 ? (1:28) : (1:19)
elseif experiment == "hill"
    topo, tag = "threehill", "3hill"
    segments = Ra == 1e8 ? (1:34) : (1:22)
else
    error("unknown experiment: $experiment (use \"control\" or \"hill\")")
end

data_dir = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/$(Ra_tag)_4xstretch_$(topo)_baseforcing_zerostart/"
plot_dir = joinpath(data_dir, "figures")
mkpath(plot_dir)

outfile = joinpath(data_dir, "Gmix_quantile_regions_CODF_$(tag)_$(Ra_str)_seg$(first(segments))to$(last(segments))_rebinned_nbins$(n_b_bins)_rebin$(rebin_dt).nc")
isfile(outfile) && error("refusing to run: output file already exists: $outfile")

# ---- load grid + metadata (mirrors gmix_CODF.jl) ----
ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
Ra_meta, Pr, b★, H = ds1.attrib["Ra"], ds1.attrib["Pr"], ds1.attrib["b★"], ds1.attrib["H"]
Lx = ds1.attrib["Lx"]

x = ds1["x_caa"][:]
z = ds1["z_aac"][:]

Δx_face = ds1["Δx_faa"][:]
Δy_face = ds1["Δy_afa"][:]
Δz_face = ds1["Δz_aaf"][:]

Δx_center = reshape(ds1["Δx_caa"][:], Nx, 1, 1)
Δy_center = reshape(ds1["Δy_aca"][:], 1, Ny, 1)
Δz_center = reshape(ds1["Δz_aac"][:], 1, 1, Nz)

Δy_vec = ds1["Δy_aca"][:]     # un-reshaped, for get_ψb_sort
Δz_vec = ds1["Δz_aac"][:]

vol = Δx_center .* Δy_center .* Δz_center
ν = sqrt(Pr * b★ * H^3 / Ra)
κ = ν / Pr

wet = ds1["b"][:, :, :, 2] .!= 0
close(ds1)
wet_idx = findall(vec(wet))
@printf("grid: %d x %d x %d, wet fraction = %.3f\n", Nx, Ny, Nz, length(wet_idx) / (Nx*Ny*Nz))

# ---- region geometry (mirrors gmix_CODF.jl exactly) --------------------------
ΔA_2d = dropdims(Δx_center .* Δy_center, dims=3)
zBL   = boundary_layer_depth(Lx, Ra)
X = reshape(x, :, 1, 1);  Z = reshape(z, 1, 1, :)

col_bounds = [
    ("basin0", -1.8,  -1.35), ("hill1", -1.35, -0.65), ("basin1", -0.65, -0.35),
    ("hill2",  -0.35,  0.35), ("basin2",  0.35,  0.65), ("hill3",   0.65,  1.35),
    ("basin3",  1.35,  Inf),
]
bl_masks = [("bl_$(nm)", (X .>= xlo) .& (X .< xhi) .& (Z .> zBL))
            for (nm, xlo, xhi) in col_bounds]

base_masks     = gmix_region_masks(x, z, Lx, Ra)
region_masks   = vcat([(nm, m) for (nm, m) in base_masks if nm != "boundary_layer"],
                      bl_masks)
region_precomp = precompute_regions(region_masks, ΔA_2d, wet)
region_names   = [r.name for r in region_precomp]
col_names      = [nm for (nm, _, _) in col_bounds]
col_iranges    = Dict(nm => findall((x .>= xlo) .& (x .< xhi))
                      for (nm, xlo, xhi) in col_bounds)

b_surf  = b★ .* tanh.(3 .* (x .+ Lx/3))
dz_half = 0.5 * Δz_center[1, 1, Nz]

# ---- per-snapshot per-cell convergence  ∫_cell(-∇·F)dV  [Nx,Ny,Nz] -----------
function conv_dV_snapshot(b)
    flux_x = -κ .* diff(b, dims=1) ./ reshape(Δx_face[2:Nx], Nx-1, 1, 1)
    flux_x_full = zeros(Nx+1, Ny, Nz)
    flux_x_full[2:Nx, :, :] .= flux_x
    flux_x_full[isnan.(flux_x_full)] .= 0.0
    convX = -1 .* diff(flux_x_full, dims=1) ./ Δx_center

    flux_y = -κ .* diff(b, dims=2) ./ reshape(Δy_face[2:Ny], 1, Ny-1, 1)
    flux_y_wrap = -κ .* (b[:, 1:1, :] .- b[:, Ny:Ny, :]) ./ Δy_face[1]
    flux_y_full = zeros(Nx, Ny+1, Nz)
    flux_y_full[:, 2:Ny, :] .= flux_y
    flux_y_full[:, 1,    :] .= flux_y_wrap[:, 1, :]
    flux_y_full[:, Ny+1, :] .= flux_y_wrap[:, 1, :]
    flux_y_full[isnan.(flux_y_full)] .= 0.0
    convY = -1 .* diff(flux_y_full, dims=2) ./ Δy_center

    flux_z = -κ .* diff(b, dims=3) ./ reshape(Δz_face[2:Nz], 1, 1, Nz-1)
    flux_z_full = zeros(Nx, Ny, Nz+1)
    flux_z_full[:, :, 2:Nz] .= flux_z
    flux_z_full[isnan.(flux_z_full)] .= 0.0
    convZ = -1 .* diff(flux_z_full, dims=3) ./ Δz_center

    CONV_dV = (convX .+ convY .+ convZ) .* vol
    CONV_dV[.!wet] .= 0.0
    return CONV_dV
end

# G_mix(b) over one region's cells, on an EXPLICIT local axis
function gmix_region(b, CONV_dV, idxs, b_edges)
    bg = vec(b)[idxs]; cg = vec(CONV_dV)[idxs]
    M  = [sum(@view cg[bg .< be]) for be in b_edges]
    return -diff(M) ./ diff(b_edges)
end

# cumulative volume M(b) below each b_center, on an explicit local axis
function volume_below(b, idxs, b_centers)
    bg = vec(b)[idxs]; vg = vec(vol)[idxs]
    return [sum(@view vg[bg .< bc]) for bc in b_centers]
end

# surface-forcing transformation G_surface(b), on an explicit local axis
function gsurface_col(b_top, irange, b_edges)
    blk   = b_top[irange, :]
    Tsurf = κ .* (reshape(b_surf[irange], :, 1) .- blk) ./ dz_half .* ΔA_2d[irange, :]
    bt = vec(blk); tg = vec(Tsurf)
    M  = [sum(@view tg[bt .< be]) for be in b_edges]
    return -diff(M) ./ diff(b_edges)
end

# linear interpolation of a bin-center-indexed series y(x) onto new points xq;
# flat extrapolation past the ends. x must be sorted ascending.
function interp_series(x, y, xq)
    n  = length(x)
    yq = zeros(Float64, length(xq))
    for (i, xi) in enumerate(xq)
        if xi <= x[1]
            yq[i] = y[1]
        elseif xi >= x[n]
            yq[i] = y[n]
        else
            j = clamp(searchsortedlast(x, xi), 1, n - 1)
            frac = (xi - x[j]) / (x[j+1] - x[j])
            yq[i] = y[j] + frac * (y[j+1] - y[j])
        end
    end
    return yq
end

# ---- Pass 1: global deduplicated time vector + (segment, local-index) map ----
# mirrors gmix_CODF.jl's Pass 1 exactly, but ALSO records which segment file
# and which local time index within it each global step came from -- Pass 2
# needs this to know which file(s) to open for an arbitrary chunk of global
# indices, since chunks no longer align to segment boundaries.
println("Pass 1: scanning time vectors from segments $(first(segments))–$(last(segments))...")
times          = Float64[]
seg_of_global  = Int[]
local_of_global = Int[]
let t_last = -Inf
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
        append!(times, t_seg[valid])
        append!(seg_of_global, fill(s, length(valid)))
        append!(local_of_global, valid)
        t_last = t_seg[valid[end]]
    end
end
Nt = length(times)
println("total time steps: $Nt  (t = $(times[1]) → $(times[end]))")

# ---- global chunk boundaries (same formula as gmix_CODF.jl Step 5 / the
# equilibrium script's per-segment version, just applied to the GLOBAL Nt so
# the 10-second cadence runs continuously across every segment boundary) ----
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
t_start = times[i_start]; t_end = times[i_end]; t_mid = 0.5 .* (t_start .+ t_end)
@printf("%d global chunk(s), t = %.2f -> %.2f (rebin_dt = %.1f)\n", n_int, t_start[1], t_end[end], rebin_dt)

# ---- load an arbitrary set of GLOBAL time indices, grouping by segment file --
# `gi` must be sorted ascending. seg_of_global is monotonic non-decreasing
# (segments concatenated in order), so gi's segment ids form contiguous runs;
# each run is one slice-read from one file. Returns [Nx,Ny,Nz,length(gi)].
function load_global_slice(varname, gi, Nx_slice)
    parts = Vector{Array{Float64,4}}()
    i = 1
    while i <= length(gi)
        s = seg_of_global[gi[i]]
        j = i
        while j < length(gi) && seg_of_global[gi[j+1]] == s
            j += 1
        end
        local_idxs = local_of_global[gi[i:j]]
        fname = varname == "b" ? "buoyancy_seg$(s).nc" : "velocities_seg$(s).nc"
        ds = NCDataset(joinpath(data_dir, fname))
        push!(parts, varname == "b" ?
              Array{Float64}(ds[varname][:, :, :, local_idxs]) :
              Array{Float64}(ds[varname][1:Nx_slice, :, :, local_idxs]))
        close(ds)
        i = j + 1
    end
    return cat(parts...; dims=4)
end

# ---- Pass 0: COMMON output axis, pooled from buoyancy at every chunk
# boundary (~2 samples per chunk, spread continuously from t=0 to the end of
# the run) instead of every snapshot of one segment. This keeps the pooled
# sample small (~200 snapshots, ~3 GB) while still covering the full
# transient-to-equilibrium buoyancy range -- the whole point of moving past
# the single-snapshot-axis bug, generalized to the whole run instead of just
# the final segment.
println("Pass 0: building common output axis from $(2*n_int) chunk-boundary snapshots...")
axis_samples = sort(unique(vcat(i_start, i_end)))
b_ax = load_global_slice("b", axis_samples, Nx)
n_ax = length(axis_samples)
b_pool   = reduce(vcat, [vec(b_ax[:, :, :, ti])[wet_idx] for ti in 1:n_ax])
vol_pool = repeat(vec(vol)[wet_idx], n_ax)
b_edges_common = blended_b_edges(b_pool, vol_pool, n_b_bins; λ=λ_bins)
b_ax = nothing; b_pool = nothing; vol_pool = nothing; GC.gc()
n_b_common       = length(b_edges_common)
b_centers_common = 0.5 .* (b_edges_common[1:end-1] .+ b_edges_common[2:end])
nb_common        = n_b_common - 1
@printf("  common axis: %d edges, width min %.4f / median %.4f / max %.4f\n",
        n_b_common, minimum(diff(b_edges_common)), median(diff(b_edges_common)),
        maximum(diff(b_edges_common)))

# ---- pre-allocate full-time-resolution + interval outputs on the common axis --
Gmix_regions = Dict(name => zeros(Float32, nb_common, Nt) for name in region_names)
M_regions    = Dict(name => zeros(Float32, nb_common, Nt) for name in region_names)
Gsurf_cols   = Dict(nm => zeros(Float32, nb_common, Nt) for nm in col_names)
ψ_b          = zeros(Float32, Nx, nb_common, Nt)

G_int     = Dict(nm => zeros(Float64, nb_common, n_int) for nm in col_names)
Ψ_int     = Dict(nm => zeros(Float64, nb_common, n_int) for nm in col_names)
Gsurf_int = Dict(nm => zeros(Float64, nb_common, n_int) for nm in col_names)
dMdt_cols = Dict(nm => zeros(Float64, nb_common, n_int) for nm in col_names)
R_cols    = Dict(nm => zeros(Float64, nb_common, n_int) for nm in col_names)

# ---- Pass 2: per chunk, fresh local axis, compute, interpolate onto common --
println("Pass 2: computing CODF budget per chunk, actively rebuilding the local axis...")
for k in 1:n_int
    gi         = i_start[k]:i_end[k]
    nt_chunk   = length(gi)
    write_mask = k == 1 ? trues(nt_chunk) : (1:nt_chunk) .!= 1   # skip shared endpoint

    @printf("  chunk %d/%d: t = %.2f -> %.2f (%d steps, segs %d-%d)...\n",
            k, n_int, t_start[k], t_end[k], nt_chunk, seg_of_global[gi[1]], seg_of_global[gi[end]])

    b_seg = load_global_slice("b", collect(gi), Nx)
    u_seg = load_global_slice("u", collect(gi), Nx)

    b_pool_k   = reduce(vcat, [vec(b_seg[:, :, :, ti])[wet_idx] for ti in 1:nt_chunk])
    vol_pool_k = repeat(vec(vol)[wet_idx], nt_chunk)
    b_edges_k  = blended_b_edges(b_pool_k, vol_pool_k, n_b_bins; λ=λ_bins)
    b_pool_k = nothing; vol_pool_k = nothing; GC.gc()
    nb_k        = length(b_edges_k) - 1
    b_centers_k = 0.5 .* (b_edges_k[1:end-1] .+ b_edges_k[2:end])

    Gmix_chunk  = Dict(name => zeros(Float64, nb_k, nt_chunk) for name in region_names)
    M_chunk     = Dict(name => zeros(Float64, nb_k, nt_chunk) for name in region_names)
    Gsurf_chunk = Dict(nm => zeros(Float64, nb_k, nt_chunk) for nm in col_names)

    for li in 1:nt_chunk
        b = Float64.(b_seg[:, :, :, li])
        b[.!wet] .= NaN
        CONV_dV = conv_dV_snapshot(b)
        b_top   = b[:, :, Nz]
        for r in region_precomp
            Gmix_chunk[r.name][:, li] .= gmix_region(b, CONV_dV, r.idxs, b_edges_k)
            M_chunk[r.name][:, li]    .= volume_below(b, r.idxs, b_centers_k)
        end
        for (nm, ir) in col_iranges
            Gsurf_chunk[nm][:, li] .= gsurface_col(b_top, ir, b_edges_k)
        end
    end

    ψ_chunk, _ = get_ψb_sort(b_seg, u_seg, Δy_vec, Δz_vec, Nx, Ny, Nz, nt_chunk; b_bins=b_centers_k)

    for name in region_names, li in 1:nt_chunk
        write_mask[li] || continue
        gidx = gi[li]
        Gmix_regions[name][:, gidx] .= Float32.(interp_series(b_centers_k, Gmix_chunk[name][:, li], b_centers_common))
        M_regions[name][:, gidx]    .= Float32.(interp_series(b_centers_k, M_chunk[name][:, li],    b_centers_common))
    end
    for nm in col_names, li in 1:nt_chunk
        write_mask[li] || continue
        Gsurf_cols[nm][:, gi[li]] .= Float32.(interp_series(b_centers_k, Gsurf_chunk[nm][:, li], b_centers_common))
    end
    for li in 1:nt_chunk
        write_mask[li] || continue
        gidx = gi[li]
        for ix in 1:Nx
            ψ_b[ix, :, gidx] .= Float32.(interp_series(b_centers_k, Float64.(ψ_chunk[ix, :, li]), b_centers_common))
        end
    end

    # per-column chunk-mean budget, on the LOCAL axis first, then interpolated
    for (nm, xlo, xhi) in col_bounds
        G_col_k = Gmix_chunk[nm] .+ Gmix_chunk["bl_"*nm]
        M_col_k = M_chunk[nm]    .+ M_chunk["bl_"*nm]
        iL = nearest_xi(x, xlo); iR = nearest_xi(x, min(xhi, x[end]))
        ψ_in_left  = -ψ_chunk[iL, :, :]
        ψ_in_right = ψ_chunk[iR, :, :]
        Ψ_col_k    = Float64.(ψ_in_left .+ ψ_in_right)

        dMdt_k      = (M_col_k[:, end] .- M_col_k[:, 1]) ./ (times[gi[end]] - times[gi[1]])
        G_int_k     = vec(nanmean(G_col_k, dims=2))
        Ψ_int_k     = vec(nanmean(Ψ_col_k, dims=2))
        Gsurf_int_k = vec(nanmean(Gsurf_chunk[nm], dims=2))
        R_k         = dMdt_k .- G_int_k .- Ψ_int_k .- Gsurf_int_k

        G_int[nm][:, k]     .= interp_series(b_centers_k, G_int_k, b_centers_common)
        Ψ_int[nm][:, k]     .= interp_series(b_centers_k, Ψ_int_k, b_centers_common)
        Gsurf_int[nm][:, k] .= interp_series(b_centers_k, Gsurf_int_k, b_centers_common)
        dMdt_cols[nm][:, k] .= interp_series(b_centers_k, dMdt_k, b_centers_common)
        R_cols[nm][:, k]    .= interp_series(b_centers_k, R_k, b_centers_common)
    end
    println("  chunk $k/$n_int done")
    b_seg = nothing; u_seg = nothing
    Gmix_chunk = nothing; M_chunk = nothing; Gsurf_chunk = nothing; ψ_chunk = nothing
    GC.gc()
end

# ---- full-time-resolution column fields, derived once from the assembled
# common-axis region fields (no need to duplicate this per chunk) -------------
G_cols = Dict{String,Matrix{Float32}}()
M_cols = Dict{String,Matrix{Float32}}()
Ψ_cols = Dict{String,Matrix{Float32}}()
for (nm, xlo, xhi) in col_bounds
    G_cols[nm] = Gmix_regions[nm] .+ Gmix_regions["bl_"*nm]
    M_cols[nm] = M_regions[nm]    .+ M_regions["bl_"*nm]
    iL = nearest_xi(x, xlo); iR = nearest_xi(x, min(xhi, x[end]))
    ψ_in_left  = -ψ_b[iL, :, :]
    ψ_in_right =  ψ_b[iR, :, :]
    Ψ_cols[nm] = ψ_in_left .+ ψ_in_right
end

# ---- save to NetCDF, same variable layout as gmix_CODF.jl / gmix_CODF_equilibrium.jl
NCDataset(outfile, "c") do dsout
    defDim(dsout, "b",      nb_common)
    defDim(dsout, "b_edge", n_b_common)
    defDim(dsout, "time",   Nt)
    defDim(dsout, "x",      Nx)
    defDim(dsout, "interval", n_int)
    defVar(dsout, "b",       collect(b_centers_common), ("b",))
    defVar(dsout, "b_edges", collect(b_edges_common),   ("b_edge",))
    defVar(dsout, "time",    times,                     ("time",))
    defVar(dsout, "x",       Float64.(x),                ("x",))
    defVar(dsout, "t_start", t_start, ("interval",))
    defVar(dsout, "t_end",   t_end,   ("interval",))
    defVar(dsout, "t_mid",   t_mid,   ("interval",))
    for name in region_names
        defVar(dsout, "Gmix_$(name)", Gmix_regions[name], ("b", "time"))
        defVar(dsout, "M_$(name)",    M_regions[name],    ("b", "time"))
    end
    defVar(dsout, "psi_b", ψ_b, ("x", "b", "time"))
    for nm in col_names
        defVar(dsout, "Gsurf_$(nm)",     Gsurf_cols[nm],           ("b", "time"))
        defVar(dsout, "Gmix_col_$(nm)",  G_cols[nm],               ("b", "time"))
        defVar(dsout, "psi_col_$(nm)",   Ψ_cols[nm],               ("b", "time"))
        defVar(dsout, "Gmix_int_$(nm)",  Float32.(G_int[nm]),      ("b", "interval"))
        defVar(dsout, "psi_int_$(nm)",   Float32.(Ψ_int[nm]),      ("b", "interval"))
        defVar(dsout, "Gsurf_int_$(nm)", Float32.(Gsurf_int[nm]),  ("b", "interval"))
        defVar(dsout, "dMdt_$(nm)",      Float32.(dMdt_cols[nm]),  ("b", "interval"))
        defVar(dsout, "R_$(nm)",         Float32.(R_cols[nm]),     ("b", "interval"))
    end
    dsout.attrib["method"]   = "CODF budget over the full run, buoyancy axis actively rebuilt every steps_per_interval steps (pooled over all snapshots in the chunk, chunks continuous across segment boundaries) and interpolated onto one common axis (pooled from chunk-boundary snapshots spanning the whole run). See gmix_CODF_full_rebinned.jl."
    dsout.attrib["steps_per_interval"] = steps_per_interval
    dsout.attrib["rebin_dt"] = rebin_dt
    dsout.attrib["Ra"]       = Ra
    dsout.attrib["segments"] = "$(first(segments))-$(last(segments))"
    dsout.attrib["n_b_bins"] = n_b_bins
    dsout.attrib["bin_mode"] = "blended"
    dsout.attrib["lambda"]   = λ_bins
end
println("saved -> $outfile")

for name in region_names
    @printf("  %-16s  max|G_mix| = %.3e\n", name, maximum(abs.(Gmix_regions[name])))
end
