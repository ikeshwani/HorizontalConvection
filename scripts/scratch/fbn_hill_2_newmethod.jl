# Bryden & Nurser check for Hill 2, Ra=1e8, t = 990 -> 1000
#
# CENTERED-DIFFERENCE VERSION: adds b_mid, the midpoint between b_low and
# b_high. Ψ_est = (F_BN(b_high)-F_BN(b_low))/Δb is a secant slope over
# [b_low, b_high] -- to second order, that secant approximates the true
# local derivative (and hence the true transport) AT THE MIDPOINT of the
# interval, not at either endpoint. So Ψ_est should be compared against
# the MEASURED transport evaluated at b_mid, not at b_high as before.
# b_low and b_high themselves are unchanged (still the trivial-zero-floor
# and downstream-boundary thresholds) -- only the comparison point moves.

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

x_in, x_out = -0.35, 0.35   # hill2 spans this x range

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


# hill2 region = interior column + its boundary layer strip

zBL = boundary_layer_depth(Lx, Ra)
X = reshape(x, :, 1, 1); Z = reshape(z, 1, 1, :)

hill2_mask    = (X .>= x_in) .& (X .< x_out) .& (Z .< zBL)
bl_hill2_mask = (X .>= x_in) .& (X .< x_out) .& (Z .> zBL)

hill2_idx    = findall(vec(hill2_mask    .& wet))
bl_hill2_idx = findall(vec(bl_hill2_mask .& wet))


# b_low / b_high: coldest buoyancy seen at each edge of hill2 over the window
# (unchanged -- these are still b_in and b_out, the trivial-zero-transport
# thresholds; nothing about their definition changes in the centered version)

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
b_mid = (b_low + b_high) / 2   # the point the secant slope actually estimates the derivative at

println("b_low = ", b_low, "   b_high = ", b_high, "   Δb = ", Δb)
println("b_mid = ", b_mid, "  (midpoint -- this is where Ψ_est should be compared, not b_high)")

# F_BN(b): sum of diffusive buoyancy convergence over cells colder than b
# (unchanged)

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
    F_low[ti]  = F_BN_at(b, conv, hill2_idx, b_low)  + F_BN_at(b, conv, bl_hill2_idx, b_low)
    F_high[ti] = F_BN_at(b, conv, hill2_idx, b_high) + F_BN_at(b, conv, bl_hill2_idx, b_high)
end

F_BN_low  = mean(F_low)
F_BN_high = mean(F_high)
Ψ_est = -(F_BN_high - F_BN_low) / Δb   # NOTE: leading minus sign -- matches the slide's
                                        # Ψ_<(b1) ≈ -(1/δb)[F_BN(b1+δb/2)-F_BN(b1-δb/2)].

println("\nF_BN(b_low)  = ", F_BN_low)
println("F_BN(b_high) = ", F_BN_high)
println("Ψ_est = (F_BN(b_high)-F_BN(b_low))/Δb = ", Ψ_est, "   = ", Ψ_est/κLy, " in units of κLy")


# measured Ψ: actual transport across hill2's two edges,
# evaluated at b_low, b_mid, AND b_high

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

ψ_b, _ = get_ψb_sort(b_cols, u_cols, Δy_vec, Δz_vec, 2, Ny, Nz, nt; b_bins=[b_low, b_mid, b_high])
ψ_mean = dropdims(nanmean(Float64.(ψ_b), dims=3), dims=3)   # [2 columns, 3 b-values: low, mid, high]

ψ_in_left  = -ψ_mean[1, :]   # flow into hill2 across x_in
ψ_in_right =  ψ_mean[2, :]   # flow into hill2 across x_out
Ψ_measured_low  = ψ_in_left[1] + ψ_in_right[1]
Ψ_measured_mid  = ψ_in_left[2] + ψ_in_right[2]   # the correct comparison point for Ψ_est
Ψ_measured_high = ψ_in_left[3] + ψ_in_right[3]

println("\nΨ_measured(b_low)  = ", Ψ_measured_low  / κLy, " (κLy units)  -- sanity check, should be ≈0")
println("Ψ_measured(b_mid)  = ", Ψ_measured_mid  / κLy, " (κLy units)  -- compare Ψ_est to THIS")
println("Ψ_measured(b_high) = ", Ψ_measured_high / κLy, " (κLy units)")

if abs(Ψ_measured_low / κLy) > 0.05 * abs(Ψ_measured_high / κLy)
    println("  WARNING: Ψ_measured(b_low) is not small relative to Ψ_measured(b_high) -- ",
            "b_low may not be resolving the trivial-zero floor cleanly on this bin grid.")
end

# ---------------------------------------------------------------------
# G_mix from the production CODF file: band-averaged (as before) AND
# pointwise at b_mid (the local value at the point the centered
# estimate actually targets)
# ---------------------------------------------------------------------
ds_g = NCDataset(gmix_file)
b_axis  = Float64.(ds_g["b"][:])
time_g  = Float64.(ds_g["time"][:])
i_lo_g  = nearest_xi(time_g, t_lo)
i_hi_g  = nearest_xi(time_g, t_hi)
gmix    = vec(mean(Float64.(ds_g["Gmix_col_hill2"][:, i_lo_g:i_hi_g]), dims=2))

t_start_g = Float64.(ds_g["t_start"][:])
t_end_g   = Float64.(ds_g["t_end"][:])
k_int     = argmin(abs.(t_start_g .- t_lo) .+ abs.(t_end_g .- t_hi))
dMdt      = Float64.(ds_g["dMdt_hill2"][:, k_int])
close(ds_g)

in_band = b_low .<= b_axis .<= b_high
gmix_band_mean = mean(gmix[in_band])
dMdt_band_mean = mean(dMdt[in_band])

i_mid = argmin(abs.(b_axis .- b_mid))
gmix_at_mid = gmix[i_mid]
dMdt_at_mid = dMdt[i_mid]

println("\n⟨G_mix⟩ over [b_low,b_high]  = ", gmix_band_mean / κLy, " (κLy units)")
println("G_mix at b_mid (nearest bin, b=", b_axis[i_mid], ") = ", gmix_at_mid / κLy, " (κLy units)")
println("⟨dM/dt⟩ over [b_low,b_high]  = ", dMdt_band_mean / κLy, " (κLy units)")
println("dM/dt at b_mid (nearest bin) = ", dMdt_at_mid / κLy, " (κLy units)")


println("\n---- summary, Hill 2, t=990->1000, units of κLy ----")
@printf("Ψ_est (from F_BN, centered)     = %8.2f\n", Ψ_est / κLy)
@printf("Ψ_measured(b_mid)  [compare ^]  = %8.2f\n", Ψ_measured_mid / κLy)
@printf("closure ratio Ψ_est/Ψ_meas(mid) = %8.3f\n", Ψ_est / Ψ_measured_mid)
println()
@printf("Ψ_measured(b_low)  [~0 check]   = %8.2f\n", Ψ_measured_low / κLy)
@printf("Ψ_measured(b_high) [old target] = %8.2f\n", Ψ_measured_high / κLy)
@printf("old closure ratio Ψ_est/Ψ_meas(high) = %8.3f\n", Ψ_est / Ψ_measured_high)
println()
@printf("G_mix, avg over band   = %8.2f\n", gmix_band_mean / κLy)
@printf("G_mix at b_mid         = %8.2f\n", gmix_at_mid / κLy)
@printf("dM/dt, avg over band   = %8.2f\n", dMdt_band_mean / κLy)
@printf("dM/dt at b_mid         = %8.2f\n", dMdt_at_mid / κLy)
