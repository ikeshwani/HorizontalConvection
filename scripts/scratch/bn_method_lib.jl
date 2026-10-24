# Shared functions for Bryden & Nurser (B&N) closure checks, Hill 1/2/3,
# Ra=1e8: the F_BN-based transport estimate (Method 1/2) and the directly
# measured Ψ_<^L(b) sweep, for comparison figures like BN_compare_hill<N>.png.
#
# Replaces the duplicated grid-loading / diffusive_convergence / F_BN_at code
# across BN_method1.jl, BN_method2.jl, fbn_hill1_bn_check.jl,
# fbn_hill_2_newmethod.jl and fbn_hill_3_newmethod.jl.

using TopographicHorizontalConvection
using NCDatasets
using NaNStatistics
using Statistics

struct GridConstants
    Nx::Int; Ny::Int; Nz::Int
    x::Vector{Float64}; z::Vector{Float64}
    Δx_face::Vector{Float64}; Δy_face::Vector{Float64}; Δz_face::Vector{Float64}
    Δx::Array{Float64,3}; Δy::Array{Float64,3}; Δz::Array{Float64,3}
    Δy_vec::Vector{Float64}; Δz_vec::Vector{Float64}
    vol::Array{Float64,3}
    Ly::Float64
    κ::Float64; κLy::Float64
    Lx::Float64; Ra::Float64
    wet::BitArray{3}
end

function load_grid_constants(grid_file)
    ds = NCDataset(grid_file)
    Nx, Ny, Nz = ds.attrib["Nx"], ds.attrib["Ny"], ds.attrib["Nz"]
    Ra, Pr, b★, H, Lx = ds.attrib["Ra"], ds.attrib["Pr"], ds.attrib["b★"], ds.attrib["H"], ds.attrib["Lx"]

    x = Float64.(ds["x_caa"][:])
    z = Float64.(ds["z_aac"][:])
    Δx_face = Float64.(ds["Δx_faa"][:])
    Δy_face = Float64.(ds["Δy_afa"][:])
    Δz_face = Float64.(ds["Δz_aaf"][:])
    Δy_vec  = Float64.(ds["Δy_aca"][:])
    Δz_vec  = Float64.(ds["Δz_aac"][:])
    Δx = reshape(Float64.(ds["Δx_caa"][:]), Nx, 1, 1)
    Δy = reshape(Δy_vec, 1, Ny, 1)
    Δz = reshape(Δz_vec, 1, 1, Nz)
    Ly  = sum(Δy_vec)
    vol = Δx .* Δy .* Δz
    wet = ds["b"][:, :, :, 2] .!= 0
    close(ds)

    ν = sqrt(Pr * b★ * H^3 / Ra)
    κ = ν / Pr

    return GridConstants(Nx, Ny, Nz, x, z, Δx_face, Δy_face, Δz_face, Δx, Δy, Δz,
                          Δy_vec, Δz_vec, vol, Ly, κ, κ * Ly, Lx, Ra, wet)
end

# Coldest buoyancy seen at x_target over [t_lo, t_hi] -- the trivial-zero-
# transport threshold at one edge of a hill region.
function edge_threshold(gc::GridConstants, buoyancy_file, x_target, t_lo, t_hi)
    ix = nearest_xi(gc.x, x_target)
    ds = NCDataset(buoyancy_file)
    t_seg = Float64.(ds["time"][:])
    i_lo = nearest_xi(t_seg, t_lo)
    i_hi = nearest_xi(t_seg, t_hi)
    b_col = Array{Float64}(ds["b"][ix, :, :, i_lo:i_hi])
    close(ds)
    wet_col = gc.wet[ix, :, :]
    return minimum(minimum(@view(b_col[:, :, k])[wet_col]) for k in 1:size(b_col, 3))
end

# Cell indices for a hill's interior column and its boundary-layer strip
# (the two regions F_BN is summed over).
function hill_region_indices(gc::GridConstants, x_in, x_out)
    zBL = boundary_layer_depth(gc.Lx, gc.Ra)
    X = reshape(gc.x, :, 1, 1); Z = reshape(gc.z, 1, 1, :)
    hill_mask    = (X .>= x_in) .& (X .< x_out) .& (Z .< zBL)
    bl_hill_mask = (X .>= x_in) .& (X .< x_out) .& (Z .> zBL)
    return findall(vec(hill_mask    .& gc.wet)),
           findall(vec(bl_hill_mask .& gc.wet))
end

# Diffusive convergence of buoyancy, -∇·(-κ∇b), volume-integrated per cell.
function diffusive_convergence(gc::GridConstants, b)
    Nx, Ny, Nz = gc.Nx, gc.Ny, gc.Nz

    fx = -gc.κ .* diff(b, dims=1) ./ reshape(gc.Δx_face[2:Nx], Nx-1, 1, 1)
    fx_full = zeros(Nx+1, Ny, Nz)
    fx_full[2:Nx, :, :] .= fx
    fx_full[isnan.(fx_full)] .= 0.0
    convX = -diff(fx_full, dims=1) ./ gc.Δx

    fy = -gc.κ .* diff(b, dims=2) ./ reshape(gc.Δy_face[2:Ny], 1, Ny-1, 1)
    fy_wrap = -gc.κ .* (b[:, 1:1, :] .- b[:, Ny:Ny, :]) ./ gc.Δy_face[1]
    fy_full = zeros(Nx, Ny+1, Nz)
    fy_full[:, 2:Ny, :] .= fy
    fy_full[:, 1, :]    .= fy_wrap[:, 1, :]
    fy_full[:, Ny+1, :] .= fy_wrap[:, 1, :]
    fy_full[isnan.(fy_full)] .= 0.0
    convY = -diff(fy_full, dims=2) ./ gc.Δy

    fz = -gc.κ .* diff(b, dims=3) ./ reshape(gc.Δz_face[2:Nz], 1, 1, Nz-1)
    fz_full = zeros(Nx, Ny, Nz+1)
    fz_full[:, :, 2:Nz] .= fz
    fz_full[isnan.(fz_full)] .= 0.0
    convZ = -diff(fz_full, dims=3) ./ gc.Δz

    conv = (convX .+ convY .+ convZ) .* gc.vol
    conv[.!gc.wet] .= 0.0
    return conv
end

function F_BN_at(b, conv, idx, b_edge)
    bvals = vec(b)[idx]
    cvals = vec(conv)[idx]
    return -sum(cvals[bvals .< b_edge])
end

# Time-averaged F_BN(b1) and F_BN(b2) over [t_lo, t_hi], summed over the
# hill's interior + boundary-layer regions.
function F_BN_time_mean(gc::GridConstants, buoyancy_file, hill_idx, bl_idx, b1, b2, t_lo, t_hi)
    ds = NCDataset(buoyancy_file)
    t_seg = Float64.(ds["time"][:])
    i_lo = nearest_xi(t_seg, t_lo)
    i_hi = nearest_xi(t_seg, t_hi)
    b_all = Array(ds["b"][:, :, :, i_lo:i_hi])
    nt = size(b_all, 4)
    close(ds)

    F1 = zeros(nt); F2 = zeros(nt)
    for ti in 1:nt
        b = b_all[:, :, :, ti]
        b[.!gc.wet] .= NaN
        conv = diffusive_convergence(gc, b)
        F1[ti] = F_BN_at(b, conv, hill_idx, b1) + F_BN_at(b, conv, bl_idx, b1)
        F2[ti] = F_BN_at(b, conv, hill_idx, b2) + F_BN_at(b, conv, bl_idx, b2)
    end
    return mean(F1), mean(F2)
end

# Measured Ψ_<^L(b) = -Ψ(x_in,b) + Ψ(x_out,b): net inflow into the hill
# region across its two edges, swept over the buoyancy values in `bs`
# (must be sorted), time-averaged over [t_lo, t_hi]. One get_ψb_sort call
# evaluates the whole sweep at both edges at once, rather than one call per
# (edge, b) pair.
function measured_psi_sweep(gc::GridConstants, buoyancy_file, velocity_file, x_in, x_out, bs, t_lo, t_hi)
    ix_in  = nearest_xi(gc.x, x_in)
    ix_out = nearest_xi(gc.x, x_out)

    bds = NCDataset(buoyancy_file)
    vds = NCDataset(velocity_file)
    t_seg = Float64.(bds["time"][:])
    i_lo = nearest_xi(t_seg, t_lo)
    i_hi = nearest_xi(t_seg, t_hi)
    nt = i_hi - i_lo + 1

    b_cols = Array{Float64}(undef, 2, gc.Ny, gc.Nz, nt)
    u_cols = Array{Float64}(undef, 2, gc.Ny, gc.Nz, nt)
    b_cols[1, :, :, :] = Array{Float64}(bds["b"][ix_in,  :, :, i_lo:i_hi])
    b_cols[2, :, :, :] = Array{Float64}(bds["b"][ix_out, :, :, i_lo:i_hi])
    u_cols[1, :, :, :] = Array{Float64}(vds["u"][ix_in,  :, :, i_lo:i_hi])
    u_cols[2, :, :, :] = Array{Float64}(vds["u"][ix_out, :, :, i_lo:i_hi])
    close(bds); close(vds)

    ψ_b, _ = get_ψb_sort(b_cols, u_cols, gc.Δy_vec, gc.Δz_vec, 2, gc.Ny, gc.Nz, nt; b_bins=bs)
    ψ_mean = dropdims(nanmean(Float64.(ψ_b), dims=3), dims=3)   # [2 edges, length(bs)]

    Ψ_L = -ψ_mean[1, :]   # inflow across x_in
    Ψ_R =  ψ_mean[2, :]   # inflow across x_out
    return Ψ_L .+ Ψ_R
end
