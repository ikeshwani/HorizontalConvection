# WMT Method 2 (layer-integrated / shape factor), Hills 1-3, Ra=1e8, t = 990 -> 1000
#
#   Q    ≡ Ψ_<^L(b2)
#   C_Ψ  ≡ (1/Δb) ∫_{b1}^{b2} Ψ_<^L(b) db / Q      (C_Ψ = 1 recovers Bryden & Nurser)
#   F_BN(b2) ≈ -C_Ψ * Q * Δb
#
# Rearranged, this gives the same kind of estimate as Method 1 but as a
# single point instead of a central difference:
#
#   Ψ_est = -F_BN(b2) / Δb  ≈  C_Ψ * Q
#
# Ψ_est is built only from F_BN (independent of velocity). C_Ψ * Q is the
# band-averaged transport, measured directly from u and b. We compare the
# two, and print the layer volume's time derivative d[M(b2)-M(b1)]/dt, plus
# G_surf and R differenced across [b1, b2], since the method assumes the
# layer volume is steady, there's no surface forcing, and no budget residual
# over that layer. Repeated for all three hills; the Ψ_<^L(b)/Q curves are
# plotted together as three panels on one figure.

using TopographicHorizontalConvection
using NCDatasets
using NaNStatistics
using Statistics
using Printf
using CairoMakie
using JLD2

t_lo, t_hi = 990.0, 1000.0

data_dir      = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
buoyancy_file = joinpath(data_dir, "buoyancy_seg34.nc")
velocity_file = joinpath(data_dir, "velocities_seg34.nc")
gmix_file     = joinpath(data_dir, "Gmix_quantile_regions_CODF_3hill_RA1e8_seg1to34.nc")

hills = [("hill1", -1.35, -0.65), ("hill2", -0.35, 0.35), ("hill3", 0.65, 1.35)]

# ---- grid / physical constants (shared across all hills) ----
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
Δy_vec = Float64.(ds1["Δy_aca"][:])
Δz_vec = Float64.(ds1["Δz_aac"][:])
Ly  = sum(Δy_vec)
vol = Δx .* Δy .* Δz

wet = ds1["b"][:, :, :, 2] .!= 0
close(ds1)

ν = sqrt(Pr * b★ * H^3 / Ra)
κ = ν / Pr
κLy = κ * Ly

println("κ = ", κ, "   Ly = ", Ly, "   κLy = ", κLy)

ds = NCDataset(buoyancy_file)
t_seg = Float64.(ds["time"][:])
i_lo = nearest_xi(t_seg, t_lo)
i_hi = nearest_xi(t_seg, t_hi)
nt = i_hi - i_lo + 1
close(ds)

zBL = boundary_layer_depth(Lx, Ra)
X = reshape(x, :, 1, 1); Z = reshape(z, 1, 1, :)

# b(x,y,z,t) over the window, loaded once and reused by every hill's F_BN calc
bds2  = NCDataset(buoyancy_file)
b_all = Array(bds2["b"][:, :, :, i_lo:i_hi])
close(bds2)

# ---- b1, b2: coldest buoyancy seen at each edge of a hill over the window ----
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

# ---- Ψ_<^L(x, b): net transport in +x direction of water colder than b, at
# position x, time-averaged over the window, in units of κLy ----
function psi(x_target, b)
    ix = nearest_xi(x, x_target)
    bds = NCDataset(buoyancy_file)
    vds = NCDataset(velocity_file)
    b_col = Array{Float64}(undef, 1, Ny, Nz, nt)
    u_col = Array{Float64}(undef, 1, Ny, Nz, nt)
    b_col[1, :, :, :] = Array{Float64}(bds["b"][ix, :, :, i_lo:i_hi])
    u_col[1, :, :, :] = Array{Float64}(vds["u"][ix, :, :, i_lo:i_hi])
    close(bds); close(vds)

    ψ_b, _ = get_ψb_sort(b_col, u_col, Δy_vec, Δz_vec, 1, Ny, Nz, nt; b_bins=[b])
    Ψ = -nanmean(Float64.(ψ_b[1, 1, :]))

    @printf("Ψ(x = %.4f, b = %.5f) = %.3f κLy\n", x[ix], b, Ψ / κLy)
    return Ψ / κLy
end

# ---- F_BN(b): diffusive buoyancy convergence summed over cells colder than b ----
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

# ---- everything specific to one hill: b1/b2, the Ψ_<^L(b) curve, C_Ψ, F_BN,
# and the steady-layer-volume / no-surface-forcing / no-residual checks ----
function analyze_hill(hill_name, x_in, x_out)
    b1 = edge_threshold(x_in)
    b2 = edge_threshold(x_out)
    Δb = b2 - b1
    println("\n==== ", hill_name, ":  b1 = ", b1, "   b2 = ", b2, "   Δb = ", Δb, " ====")

    bs = collect(range(b1, b2, length=21))
    Ψs = [psi(x_in, b) - psi(x_out, b) for b in bs]
    Q  = Ψs[end]   # Ψ_<^L(b2)

    ψ_avg = (1 / Δb) * sum((Ψs[1:end-1] .+ Ψs[2:end]) ./ 2 .* diff(bs))
    C_Ψ   = ψ_avg / Q

    hill_mask    = (X .>= x_in) .& (X .< x_out) .& (Z .< zBL)
    bl_hill_mask = (X .>= x_in) .& (X .< x_out) .& (Z .> zBL)
    hill_idx     = findall(vec(hill_mask    .& wet))
    bl_hill_idx  = findall(vec(bl_hill_mask .& wet))

    combined_idx = vcat(hill_idx, bl_hill_idx)   # same control-volume cells used by F_BN, wet only
    vol_vec = vec(vol)

    F1 = zeros(nt)
    F2 = zeros(nt)
    V_lt = zeros(nt, length(bs))   # V_<(b, t): control-volume wet water colder than each b in bs, per snapshot
    for ti in 1:nt
        b = b_all[:, :, :, ti]
        b[.!wet] .= NaN
        conv = diffusive_convergence(b)
        F1[ti] = F_BN_at(b, conv, hill_idx, b1) + F_BN_at(b, conv, bl_hill_idx, b1)
        F2[ti] = F_BN_at(b, conv, hill_idx, b2) + F_BN_at(b, conv, bl_hill_idx, b2)

        bvals   = vec(b)[combined_idx]
        volvals = vol_vec[combined_idx]
        for (bi, b_edge) in enumerate(bs)
            V_lt[ti, bi] = sum(volvals[bvals .< b_edge])
        end
    end
    F_BN_b1 = mean(F1) / κLy
    F_BN_b2 = mean(F2) / κLy
    Ψ_est   = -F_BN_b2 / Δb

    # ---- ∂V_</∂t(b): least-squares slope of V_<(b, t) vs t over the window, at each b in bs ----
    t_win = t_seg[i_lo:i_hi]
    tbar  = mean(t_win)
    St    = sum((t_win .- tbar) .^ 2)
    dVdt  = [sum((t_win .- tbar) .* (V_lt[:, bi] .- mean(V_lt[:, bi]))) / St for bi in 1:length(bs)] ./ κLy
    dVdt_avg = (1 / Δb) * sum((dVdt[1:end-1] .+ dVdt[2:end]) ./ 2 .* diff(bs))

    ds_g = NCDataset(gmix_file)
    b_axis = Float64.(ds_g["b"][:])
    i1 = nearest_xi(b_axis, b1)
    i2 = nearest_xi(b_axis, b2)

    t_start_g = Float64.(ds_g["t_start"][:])
    t_end_g   = Float64.(ds_g["t_end"][:])
    k_int = argmin(abs.(t_start_g .- t_lo) .+ abs.(t_end_g .- t_hi))

    ΔdMdt  = Float64(ds_g["dMdt_$(hill_name)"][i2, k_int])      - Float64(ds_g["dMdt_$(hill_name)"][i1, k_int])
    ΔGsurf = Float64(ds_g["Gsurf_int_$(hill_name)"][i2, k_int]) - Float64(ds_g["Gsurf_int_$(hill_name)"][i1, k_int])
    ΔR     = Float64(ds_g["R_$(hill_name)"][i2, k_int])         - Float64(ds_g["R_$(hill_name)"][i1, k_int])
    close(ds_g)

    println("\n---- ", hill_name, " (layer-integrated), t=990->1000, units of κLy ----")
    @printf("Q = Ψ_<^L(b2)                        = %8.2f\n", Q)
    @printf("C_Ψ = (band-avg Ψ_<^L) / Q            = %8.3f\n", C_Ψ)
    println()
    @printf("Ψ_est = -F_BN(b2)/Δb                  = %8.2f\n", Ψ_est)
    @printf("C_Ψ * Q   [measured, compare above]   = %8.2f\n", C_Ψ * Q)
    @printf("closure ratio   Ψ_est / (C_Ψ * Q)     = %8.3f\n", Ψ_est / (C_Ψ * Q))
    println()
    @printf("F_BN(b1)  [~0 check]                  = %8.2f\n", F_BN_b1)
    println()
    println("steady-layer-volume / no-surface-forcing / no-residual checks, [b1,b2]:")
    @printf("  d[M(b2)-M(b1)]/dt       = %8.2f   (should be ≈0: steady layer volume)\n", ΔdMdt / κLy)
    @printf("  G_surf(b2)-G_surf(b1)   = %8.2f   (should be ≈0: no surface forcing)\n", ΔGsurf / κLy)
    @printf("  R(b2)-R(b1)             = %8.2f   (should be ≈0: no budget residual)\n", ΔR / κLy)

    unsteady_M2 = ψ_avg - dVdt_avg
    check_this  = dVdt[end] - dVdt[1]
    check_gmix  = ΔdMdt / κLy
    tol_abs     = 1e-6
    rel_diff    = abs(check_gmix) > tol_abs ? abs(check_this - check_gmix) / abs(check_gmix) : NaN
    sign_mismatch = abs(check_this) > tol_abs && abs(check_gmix) > tol_abs && sign(check_this) != sign(check_gmix)

    println()
    println("  unsteady correction:")
    @printf("    ∂V_</∂t at b1, b2                       = %8.2f, %8.2f\n", dVdt[1], dVdt[end])
    @printf("    ⟨∂V_</∂t⟩ (band avg)                    = %8.2f\n", dVdt_avg)
    @printf("    check: ∂V/∂t(b2)-∂V/∂t(b1) [this]       = %8.2f   vs  d[M(b2)-M(b1)]/dt [Gmix file] = %8.2f\n", check_this, check_gmix)
    @printf("    ⟨Ψ⟩ − ⟨∂V/∂t⟩  [unsteady M2 prediction] = %8.2f\n", unsteady_M2)
    @printf("    Ψ_est = -F_BN(b2)/Δb [measured]         = %8.2f\n", Ψ_est)
    @printf("    unsteady closure ratio Ψ_est / (⟨Ψ⟩ − ⟨∂V/∂t⟩) = %8.3f\n", Ψ_est / unsteady_M2)
    @printf("    (steady closure ratio, for reference)   = %8.3f\n", Ψ_est / (C_Ψ * Q))

    if (!isnan(rel_diff) && rel_diff > 0.25) || sign_mismatch
        @printf("    WARNING: unsteady-tendency cross-check differs from the Gmix-file layer tendency by %s%% (or in sign)\n",
                isnan(rel_diff) ? "undefined" : string(round(100 * rel_diff, digits=0)))
    end

    if abs(dVdt[end]) > tol_abs && abs(dVdt[1]) > 0.25 * abs(dVdt[end])
        @printf("    WARNING: ∂V_</∂t at b1 = %.2f is not small relative to its value at b2 = %.2f -- dense water below b1 may be eroding/accumulating inside the region, which affects the F_BN(b1)=0 assumption\n",
                dVdt[1], dVdt[end])
    end

    println()
    println("  sanity checks:")
    @printf("    snapshots used for ∂V/∂t slope          = %d,  time span = [%.2f, %.2f] (Δt = %.2f)\n",
            nt, t_win[1], t_win[end], t_win[end] - t_win[1])
    @printf("    cells in control volume (hill + BL strip), wet only: hill = %d, BL = %d, total = %d\n",
            length(hill_idx), length(bl_hill_idx), length(combined_idx))
    println("    (same index sets are used for F_BN and V_<)")

    profile_file = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/scratch/psi_profile_$(hill_name)_method2.jld2"
    jldsave(profile_file; bs=bs, Ψs=Ψs, dVdt=dVdt, b1=b1, b2=b2, Δb=Δb, Q=Q, C_Ψ=C_Ψ, Ψ_est=Ψ_est, dVdt_avg=dVdt_avg)
    println("  profile saved to: ", profile_file)

    return (bs=bs, Ψs=Ψs, Q=Q, C_Ψ=C_Ψ)
end

results = [analyze_hill(name, x_in, x_out) for (name, x_in, x_out) in hills]

# ---- one figure, three panels, one per hill ----
fig = Figure(size = (1500, 450))
for (i, (name, _, _)) in enumerate(hills)
    r  = results[i]
    ax = Axis(fig[1, i], xlabel = "b", ylabel = i == 1 ? "Ψ_<^L(b) / Q" : "",
              title = "$(name)  (C_Ψ = $(round(r.C_Ψ, digits=3)))")
    lines!(ax, r.bs, r.Ψs ./ r.Q, label = "data")
    scatter!(ax, r.bs, r.Ψs ./ r.Q)
    lines!(ax, [r.bs[1], r.bs[1], r.bs[end]], [0, 1, 1], linestyle = :dash, label = "B&N (all inflow at b1)")
    i == 1 && axislegend(ax, position = :rb)
end

save("/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/scratch/psi_vs_b_allhills_method2.png", fig)
