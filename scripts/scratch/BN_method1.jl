# WMT Method 1 (central differencing), Hill 1, Ra=1e8, t = 990 -> 1000
#
#   b_m = (b1+b2)/2
#   Q ≡ Ψ_<^L(b_m) - Ψ_<^R(b_m)  ≈  -[F_BN(b2) - F_BN(b1)] / Δb
#
# F_BN(b) is built from the diffusive convergence of buoyancy (independent of
# the velocity field). Q is measured directly from u and b. Ψ_est below is the
# right-hand side (the F_BN-based estimate); we compare it to Q, measured at
# b_m since that's the point the central difference actually estimates the
# derivative at. We also print dM/dt, G_surf, and R at b_m, since the method
# assumes steady state, no surface forcing, and no budget residual there.

using TopographicHorizontalConvection
using NCDatasets
using NaNStatistics
using Statistics
using Printf

t_lo, t_hi = 990.0, 1000.0

data_dir      = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
buoyancy_file = joinpath(data_dir, "buoyancy_seg34.nc")
velocity_file = joinpath(data_dir, "velocities_seg34.nc")
gmix_file     = joinpath(data_dir, "Gmix_quantile_regions_CODF_3hill_RA1e8_seg1to34.nc")

x_in, x_out = -1.35, -0.65   # hill 1 spans this x range

# ---- grid / physical constants ----
ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
Ra, Pr, b★, H, Lx = ds1.attrib["Ra"], ds1.attrib["Pr"], ds1.attrib["b★"], ds1.attrib["H"], ds1.attrib["Lx"]

x = Float64.(ds1["x_caa"][:])
z = Float64.(ds1["z_aac"][:])
Δx_face = ds1["Δx_faa"][:]
Δy_face = ds1["Δy_afa"][:]
Δz_face = ds1["Δz_aaf"][:]
Δx = reshape(ds1["Δx_caa"][:], Nx, 1, 1)
Δy = reshape(ds1["Δy_aca"][:], 1, Ny, 1)
Δz = reshape(ds1["Δz_aac"][:], 1, 1, Nz)
Ly  = sum(Float64.(ds1["Δy_aca"][:]))
vol = Δx .* Δy .* Δz

wet = ds1["b"][:, :, :, 2] .!= 0
close(ds1)

ν = sqrt(Pr * b★ * H^3 / Ra)
κ = ν / Pr
κLy = κ * Ly

println("κ = ", κ, "   Ly = ", Ly, "   κLy = ", κLy)

# ---- b1, b2, b_m: coldest buoyancy seen at each edge of hill 1 over the window ----
function edge_threshold(x_target)
    ix = nearest_xi(x, x_target)
    ds = NCDataset(buoyancy_file)
    t_seg = Float64.(ds["time"][:])
    i_lo = nearest_xi(t_seg, t_lo)
    i_hi = nearest_xi(t_seg, t_hi)
    b_col = Array{Float64}(ds["b"][ix, :, :, i_lo:i_hi])
    close(ds)
    wet_col = wet[ix, :, :]
    return minimum(minimum(@view(b_col[:, :, k])[wet_col]) for k in 1:size(b_col, 3))
end

b1  = edge_threshold(x_in)
b2  = edge_threshold(x_out)
Δb  = b2 - b1
b_m = (b1 + b2) / 2

println("b1 = ", b1, "   b2 = ", b2, "   Δb = ", Δb, "   b_m = ", b_m)

# ---- F_BN(b): diffusive buoyancy convergence summed over cells colder than b ----
zBL = boundary_layer_depth(Lx, Ra)
X = reshape(x, :, 1, 1); Z = reshape(z, 1, 1, :)

hill1_mask    = (X .>= x_in) .& (X .< x_out) .& (Z .< zBL)
bl_hill1_mask = (X .>= x_in) .& (X .< x_out) .& (Z .> zBL)
hill1_idx     = findall(vec(hill1_mask    .& wet))
bl_hill1_idx  = findall(vec(bl_hill1_mask .& wet))

function diffusive_convergence(b)
    fx = -κ .* diff(b, dims=1) ./ reshape(Δx_face[2:Nx], Nx-1, 1, 1)
    fx_full = zeros(Nx+1, Ny, Nz)
    fx_full[2:Nx, :, :] .= fx
    fx_full[isnan.(fx_full)] .= 0.0
    convX = -diff(fx_full, dims=1) ./ Δx

    fy = -κ .* diff(b, dims=2) ./ reshape(Δy_face[2:Ny], 1, Ny-1, 1)
    fy_wrap = -κ .* (b[:, 1:1, :] .- b[:, Ny:Ny, :]) ./ Δy_face[1]
    fy_full = zeros(Nx, Ny+1, Nz)
    fy_full[:, 2:Ny, :] .= fy
    fy_full[:, 1, :]    .= fy_wrap[:, 1, :]
    fy_full[:, Ny+1, :] .= fy_wrap[:, 1, :]
    fy_full[isnan.(fy_full)] .= 0.0
    convY = -diff(fy_full, dims=2) ./ Δy

    fz = -κ .* diff(b, dims=3) ./ reshape(Δz_face[2:Nz], 1, 1, Nz-1)
    fz_full = zeros(Nx, Ny, Nz+1)
    fz_full[:, :, 2:Nz] .= fz
    fz_full[isnan.(fz_full)] .= 0.0
    convZ = -diff(fz_full, dims=3) ./ Δz

    conv = (convX .+ convY .+ convZ) .* vol
    conv[.!wet] .= 0.0
    return conv
end

function F_BN_at(b, conv, idx, b_edge)
    bvals = vec(b)[idx]
    cvals = vec(conv)[idx]
    return -sum(cvals[bvals .< b_edge])
end

ds = NCDataset(buoyancy_file)
t_seg = Float64.(ds["time"][:])
i_lo = nearest_xi(t_seg, t_lo)
i_hi = nearest_xi(t_seg, t_hi)
b_all = Array(ds["b"][:, :, :, i_lo:i_hi])
nt = size(b_all, 4)
close(ds)

F1 = zeros(nt)
F2 = zeros(nt)
for ti in 1:nt
    b = b_all[:, :, :, ti]
    b[.!wet] .= NaN
    conv = diffusive_convergence(b)
    F1[ti] = F_BN_at(b, conv, hill1_idx, b1) + F_BN_at(b, conv, bl_hill1_idx, b1)
    F2[ti] = F_BN_at(b, conv, hill1_idx, b2) + F_BN_at(b, conv, bl_hill1_idx, b2)
end

F_BN_b1 = mean(F1)
F_BN_b2 = mean(F2)
Ψ_est   = -(F_BN_b2 - F_BN_b1) / Δb

println("\nF_BN(b1) = ", F_BN_b1 / κLy, " κLy   -- should be ≈0, nothing colder than b1 enters")
println("F_BN(b2) = ", F_BN_b2 / κLy, " κLy")
println("Ψ_est = -[F_BN(b2)-F_BN(b1)]/Δb = ", Ψ_est / κLy, " κLy")

# ---- Q = Ψ_<^L(b_m) - Ψ_<^R(b_m): measured directly from u and b at the two edges ----
bds = NCDataset(buoyancy_file)
vds = NCDataset(velocity_file)
ix_in  = nearest_xi(x, x_in)
ix_out = nearest_xi(x, x_out)
Δy_vec = Float64.(bds["Δy_aca"][:])
Δz_vec = Float64.(bds["Δz_aac"][:])

b_cols = Array{Float64}(undef, 2, Ny, Nz, nt)
u_cols = Array{Float64}(undef, 2, Ny, Nz, nt)
b_cols[1, :, :, :] = Array{Float64}(bds["b"][ix_in,  :, :, i_lo:i_hi])
b_cols[2, :, :, :] = Array{Float64}(bds["b"][ix_out, :, :, i_lo:i_hi])
u_cols[1, :, :, :] = Array{Float64}(vds["u"][ix_in,  :, :, i_lo:i_hi])
u_cols[2, :, :, :] = Array{Float64}(vds["u"][ix_out, :, :, i_lo:i_hi])
close(bds); close(vds)

ψ_b, _ = get_ψb_sort(b_cols, u_cols, Δy_vec, Δz_vec, 2, Ny, Nz, nt; b_bins=[b1, b_m, b2])
ψ_mean = dropdims(nanmean(Float64.(ψ_b), dims=3), dims=3)   # [2 edges, 3 b-values: b1, b_m, b2]

Ψ_L = -ψ_mean[1, :]   # inflow across x_in
Ψ_R =  ψ_mean[2, :]   # inflow across x_out
Q_b1 = Ψ_L[1] + Ψ_R[1]
Q_bm = Ψ_L[2] + Ψ_R[2]
Q_b2 = Ψ_L[3] + Ψ_R[3]

println("\nQ(b1)  = ", Q_b1 / κLy, " κLy   -- sanity check, should be ≈0")
println("Q(b_m) = ", Q_bm / κLy, " κLy   -- compare Ψ_est to this")
println("Q(b2)  = ", Q_b2 / κLy, " κLy")

# ---- steady / no-surface-forcing / no-residual checks, evaluated at b_m ----
ds_g = NCDataset(gmix_file)
b_axis = Float64.(ds_g["b"][:])
i_m = nearest_xi(b_axis, b_m)

t_start_g = Float64.(ds_g["t_start"][:])
t_end_g   = Float64.(ds_g["t_end"][:])
k_int = argmin(abs.(t_start_g .- t_lo) .+ abs.(t_end_g .- t_hi))

dMdt_bm  = Float64(ds_g["dMdt_hill1"][i_m, k_int])
Gsurf_bm = Float64(ds_g["Gsurf_int_hill1"][i_m, k_int])
R_bm     = Float64(ds_g["R_hill1"][i_m, k_int])
close(ds_g)

println("\n---- Hill 1, Method 1 (central differencing), t=990->1000, units of κLy ----")
@printf("Ψ_est = -[F_BN(b2)-F_BN(b1)]/Δb           = %8.2f\n", Ψ_est / κLy)
@printf("Q(b_m)   [measured, compare to Ψ_est]     = %8.2f\n", Q_bm / κLy)
@printf("closure ratio   Ψ_est / Q(b_m)            = %8.3f\n", Ψ_est / Q_bm)
println()
@printf("Q(b1)  [~0 check]                         = %8.2f\n", Q_b1 / κLy)
println()
println("steady / no-surface-forcing / no-residual checks, at b_m:")
@printf("  dM/dt(b_m)   = %8.2f   (should be ≈0: steady state)\n", dMdt_bm / κLy)
@printf("  G_surf(b_m)  = %8.2f   (should be ≈0: no surface forcing)\n", Gsurf_bm / κLy)
@printf("  R(b_m)       = %8.2f   (should be ≈0: no budget residual)\n", R_bm / κLy)
