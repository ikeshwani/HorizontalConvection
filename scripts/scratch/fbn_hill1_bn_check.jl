# Bryden & Nurser check for Hill 1, Ra=1e8, t = 990 -> 1000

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

x_in, x_out = -1.35, -0.65   # hill1 spans this x range

# grid and physical constants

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
Ly = sum(Float64.(ds1["Δy_aca"][:]))
vol = Δx .* Δy .* Δz

ν = sqrt(Pr * b★ * H^3 / Ra)
κ = ν / Pr
κLy = κ * Ly

wet = ds1["b"][:, :, :, 2] .!= 0
close(ds1)

println("κ = ", κ, "   Ly = ", Ly, "   κLy = ", κLy)


# hill1 region = interior column + its boundary layer strip

zBL = boundary_layer_depth(Lx, Ra)
X = reshape(x, :, 1, 1); Z = reshape(z, 1, 1, :)

hill1_mask    = (X .>= x_in) .& (X .< x_out) .& (Z .< zBL)
bl_hill1_mask = (X .>= x_in) .& (X .< x_out) .& (Z .> zBL)

hill1_idx    = findall(vec(hill1_mask    .& wet))
bl_hill1_idx = findall(vec(bl_hill1_mask .& wet))


# b_low / b_high: coldest buoyancy seen at each edge of hill1 over the window

function edge_threshold(x_target)
    ix = argmin(abs.(x .- x_target))
    ds = NCDataset(buoyancy_file)
    t_seg = Float64.(ds["time"][:])
    i_lo = nearest_xi(t_seg, t_lo)
    i_hi = nearest_xi(t_seg, t_hi)
    b_col = Array{Float64}(ds["b"][ix, :, :, i_lo:i_hi])
    close(ds)
    wet_col = wet[ix, :, :]
    return minimum(minimum(@view(b_col[:, :, k])[wet_col]) for k in 1:size(b_col, 3))
end

b_low  = edge_threshold(x_in)
b_high = edge_threshold(x_out)
Δb = b_high - b_low

println("b_low = ", b_low, "   b_high = ", b_high, "   Δb = ", Δb)

# F_BN(b): sum of diffusive buoyancy convergence over cells colder than b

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

F_low  = zeros(nt)
F_high = zeros(nt)
for ti in 1:nt
    b = b_all[:, :, :, ti]
    b[.!wet] .= NaN
    conv = diffusive_convergence(b)
    F_low[ti]  = F_BN_at(b, conv, hill1_idx, b_low)  + F_BN_at(b, conv, bl_hill1_idx, b_low)
    F_high[ti] = F_BN_at(b, conv, hill1_idx, b_high) + F_BN_at(b, conv, bl_hill1_idx, b_high)
end

F_BN_low  = mean(F_low)
F_BN_high = mean(F_high)
Ψ_est = (F_BN_high - F_BN_low) / Δb

println("\nF_BN(b_low)  = ", F_BN_low)
println("F_BN(b_high) = ", F_BN_high)
println("Ψ_est = (F_BN(b_high)-F_BN(b_low))/Δb = ", Ψ_est, "   = ", Ψ_est/κLy, " in units of κLy")


# measured Ψ: actual transport across hill1's two edges,
# evaluated exactly at b_low and b_high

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

ψ_b, _ = get_ψb_sort(b_cols, u_cols, Δy_vec, Δz_vec, 2, Ny, Nz, nt; b_bins=[b_low, b_high])
ψ_mean = dropdims(nanmean(Float64.(ψ_b), dims=3), dims=3)   # [2 columns, 2 b-values]

ψ_in_left  = -ψ_mean[1, :]   # flow into hill1 across x_in
ψ_in_right =  ψ_mean[2, :]   # flow into hill1 across x_out
Ψ_measured_low  = ψ_in_left[1] + ψ_in_right[1]
Ψ_measured_high = ψ_in_left[2] + ψ_in_right[2]

println("\nΨ_measured(b_low)  = ", Ψ_measured_low  / κLy, " (κLy units)")
println("Ψ_measured(b_high) = ", Ψ_measured_high / κLy, " (κLy units)")

# ---------------------------------------------------------------------
# G_mix from the production CODF file, averaged over [b_low, b_high]
# ---------------------------------------------------------------------
ds_g = NCDataset(gmix_file)
b_axis  = Float64.(ds_g["b"][:])
time_g  = Float64.(ds_g["time"][:])
i_lo_g  = nearest_xi(time_g, t_lo)
i_hi_g  = nearest_xi(time_g, t_hi)
gmix    = vec(mean(Float64.(ds_g["Gmix_col_hill1"][:, i_lo_g:i_hi_g]), dims=2))

t_start_g = Float64.(ds_g["t_start"][:])
t_end_g   = Float64.(ds_g["t_end"][:])
k_int     = argmin(abs.(t_start_g .- t_lo) .+ abs.(t_end_g .- t_hi))
dMdt      = Float64.(ds_g["dMdt_hill1"][:, k_int])
close(ds_g)

in_band = b_low .<= b_axis .<= b_high
gmix_band_mean = mean(gmix[in_band])
dMdt_band_mean = mean(dMdt[in_band])

println("\n⟨G_mix⟩ over [b_low,b_high]  = ", gmix_band_mean / κLy, " (κLy units)")
println("⟨dM/dt⟩ over [b_low,b_high]  = ", dMdt_band_mean / κLy, " (κLy units)")


println("\n---- summary, Hill 1, t=990->1000, units of κLy ----")
@printf("Ψ_est (from F_BN)     = %8.2f\n", Ψ_est / κLy)
@printf("Ψ_measured (b_high)   = %8.2f\n", Ψ_measured_high / κLy)
@printf("G_mix, avg over band  = %8.2f\n", gmix_band_mean / κLy)
@printf("dM/dt, avg over band  = %8.2f\n", dMdt_band_mean / κLy)
