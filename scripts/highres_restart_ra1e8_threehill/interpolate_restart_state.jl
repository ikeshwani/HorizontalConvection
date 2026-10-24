println(">>> Step 4: interpolate coarse state (t=1000.0, from buoyancy_seg34.nc / velocities_seg34.nc) onto the fine grid <<<")

using NCDatasets
using Oceananigans
using TopographicHorizontalConvection
using JLD2
using Printf
using Statistics

const THC = TopographicHorizontalConvection

# ---------------------------------------------------------------------------
# domain / grid (identical logic to build_fine_grid.jl; see that file and the
# README for why DomainConfig's positional constructor is used instead of its
# keyword constructor)
# ---------------------------------------------------------------------------
const H  = 1.0
const Lx = 4.0
const Ly = 0.25
const x_stretch = 4.0
const z_stretch = 4.0
const h₀_frac = 0.5
const numhill = 3

const Nx_c, Ny_c, Nz_c = 512, 32, 128
const Nx_f, Ny_f, Nz_f = 1024, 32, 256

domain_c = THC.DomainConfig(H, Lx, Ly, Nx_c, Ny_c, Nz_c, x_stretch, z_stretch)
domain_f = THC.DomainConfig(H, Lx, Ly, Nx_f, Ny_f, Nz_f, x_stretch, z_stretch)

seafloor_c = THC.make_seafloor(domain_c, h₀_frac, numhill)
seafloor_f = THC.make_seafloor(domain_f, h₀_frac, numhill)

grid_c = THC.make_grid(domain_c, seafloor_c, CPU(), numhill)
grid_f = THC.make_grid(domain_f, seafloor_f, CPU(), numhill)

ug_c = grid_c.underlying_grid
ug_f = grid_f.underlying_grid

xc_c, xf_c = xnodes(ug_c, Center()), xnodes(ug_c, Face())
zc_c, zf_c = znodes(ug_c, Center()), znodes(ug_c, Face())
yc_c       = ynodes(ug_c, Center())   # == yc_f, Ny unchanged

xc_f, xf_f = xnodes(ug_f, Center()), xnodes(ug_f, Face())
zc_f, zf_f = znodes(ug_f, Center()), znodes(ug_f, Face())
yc_f       = ynodes(ug_f, Center())

@assert yc_c ≈ yc_f "y grid must be unchanged between coarse and fine"

# ---------------------------------------------------------------------------
# load coarse state at t = 1000.0 (last record of seg34, confirmed exact)
# ---------------------------------------------------------------------------
const OUTDIR_ORIG = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart"

b_coarse = nothing
u_coarse = nothing
v_coarse = nothing
w_coarse = nothing
t_restart = nothing

NCDataset(joinpath(OUTDIR_ORIG, "buoyancy_seg34.nc")) do ds
    global t_restart = Float64(ds["time"][end])
    @assert isapprox(t_restart, 1000.0; atol=1e-6) "expected t=1000.0, got $t_restart"
    global b_coarse = Float64.(Array(ds["b"][:, :, :, end]))
end

NCDataset(joinpath(OUTDIR_ORIG, "velocities_seg34.nc")) do ds
    t_v = Float64(ds["time"][end])
    @assert isapprox(t_v, 1000.0; atol=1e-6) "velocities seg34 last time != 1000.0, got $t_v"
    global u_coarse = Float64.(Array(ds["u"][:, :, :, end]))
    global v_coarse = Float64.(Array(ds["v"][:, :, :, end]))
    global w_coarse = Float64.(Array(ds["w"][:, :, :, end]))
end

println("restart time confirmed: t = ", t_restart)
println("coarse b size: ", size(b_coarse), "  u: ", size(u_coarse), "  v: ", size(v_coarse), "  w: ", size(w_coarse))

# ---------------------------------------------------------------------------
# wet/dry via the exact analytic seafloor function (not the IB mask array) --
# a point is wet iff its z-coordinate is above the seafloor height at (x,y).
# ---------------------------------------------------------------------------
@inline is_wet(seafloor_fn, x, y, z) = z > seafloor_fn(x, y, 0.0)

function bracket_weight(xs::AbstractVector, x::Real)
    N = length(xs)
    if x <= xs[1]
        return 1, 1, 0.0
    elseif x >= xs[N]
        return N, N, 0.0
    else
        i1 = searchsortedfirst(xs, x)
        i0 = i1 - 1
        w = (x - xs[i0]) / (xs[i1] - xs[i0])
        return i0, i1, w
    end
end

"""
Interpolate `coarse` (size Nx_c2 x Ny x Nz_c2, at x-locations `xs_c`, z-locations `zs_c`)
onto the fine grid (x-locations `xs_f`, z-locations `zs_f`, same Ny / y-locations `ys`),
using bilinear interpolation in (x,z) restricted to WET coarse neighbors (as determined by
`seafloor_c_fn`/`seafloor_f_fn`), falling back to the nearest wet coarse cell (same y) when
all 4 bilinear corners are dry. Fine dry cells are forced to zero. Returns (fine_field, n_fallback).
"""
function interp_wet_bilinear(coarse::Array{Float64,3}, xs_c, zs_c, ys,
                              xs_f, zs_f,
                              seafloor_c_fn, seafloor_f_fn)
    Nx_c2, Ny, Nz_c2 = size(coarse)
    Nx_f2, Nz_f2 = length(xs_f), length(zs_f)
    fine = zeros(Float64, Nx_f2, Ny, Nz_f2)
    n_fallback = 0

    # precompute coarse wet mask at this field's (x,z) location, for all (i,j,k)
    wet_c = Array{Bool,3}(undef, Nx_c2, Ny, Nz_c2)
    for j in 1:Ny, k in 1:Nz_c2, i in 1:Nx_c2
        wet_c[i, j, k] = is_wet(seafloor_c_fn, xs_c[i], ys[j], zs_c[k])
    end

    for j in 1:Ny
        y = ys[j]
        for iz in 1:Nz_f2
            zf = zs_f[iz]
            for ix in 1:Nx_f2
                xf = xs_f[ix]

                if !is_wet(seafloor_f_fn, xf, y, zf)
                    fine[ix, j, iz] = 0.0
                    continue
                end

                i0, i1, wx = bracket_weight(xs_c, xf)
                k0, k1, wz = bracket_weight(zs_c, zf)

                corners = ((i0, k0, (1 - wx) * (1 - wz)),
                           (i0, k1, (1 - wx) * wz),
                           (i1, k0, wx * (1 - wz)),
                           (i1, k1, wx * wz))

                wsum = 0.0
                val = 0.0
                for (ic, kc, wgt) in corners
                    if wet_c[ic, j, kc]
                        val += wgt * coarse[ic, j, kc]
                        wsum += wgt
                    end
                end

                if wsum > 0
                    fine[ix, j, iz] = val / wsum
                else
                    # all 4 bracketing corners are dry (coarse topography resolves
                    # differently near this point) -> nearest wet coarse cell, same y,
                    # by expanding-radius search in coarse (i,k) index space.
                    n_fallback += 1
                    best_d2 = Inf
                    best_val = 0.0
                    found = false
                    R = 1
                    while !found && R < max(Nx_c2, Nz_c2)
                        for di in -R:R, dk in -R:R
                            ii = i0 + di
                            kk = k0 + dk
                            (1 <= ii <= Nx_c2 && 1 <= kk <= Nz_c2) || continue
                            wet_c[ii, j, kk] || continue
                            d2 = (xs_c[ii] - xf)^2 + (zs_c[kk] - zf)^2
                            if d2 < best_d2
                                best_d2 = d2
                                best_val = coarse[ii, j, kk]
                                found = true
                            end
                        end
                        R += 1
                    end
                    fine[ix, j, iz] = best_val
                end
            end
        end
    end

    return fine, n_fallback
end

println()
println("interpolating b (center,center,center) ...")
b_fine, nfb_b = interp_wet_bilinear(b_coarse, xc_c, zc_c, yc_c, xc_f, zc_f, seafloor_c, seafloor_f)
println("interpolating u (face_x,center,center) ...")
u_fine, nfb_u = interp_wet_bilinear(u_coarse, xf_c, zc_c, yc_c, xf_f, zc_f, seafloor_c, seafloor_f)
println("interpolating v (center,face_y≈center,center) ...")
v_fine, nfb_v = interp_wet_bilinear(v_coarse, xc_c, zc_c, yc_c, xc_f, zc_f, seafloor_c, seafloor_f)
println("interpolating w (center,center,face_z) ...")
w_fine, nfb_w = interp_wet_bilinear(w_coarse, xc_c, zf_c, yc_c, xc_f, zf_f, seafloor_c, seafloor_f)

println()
println("fallback (nearest-wet-coarse) cell counts: b=", nfb_b, "  u=", nfb_u, "  v=", nfb_v, "  w=", nfb_w)

# ---------------------------------------------------------------------------
# interpolation checks: domain-mean b, min/max b, volume-integrated KE,
# hill-column min b (hill1/2/3 x-ranges as used in scripts/analysis_scripts/
# building_vol_budget_from_gmixCODF.jl: hill1=[-1.35,-0.65], hill2=[-0.35,0.35],
# hill3=[0.65,1.35])
# ---------------------------------------------------------------------------
function cell_volumes(grid, Ny, Ly)
    Δx = Array(xspacings(grid, Center()))
    Δz = Array(zspacings(grid, Center()))
    Δy = Ly / Ny
    Nx, Nz = length(Δx), length(Δz)
    return [Δx[i] * Δy * Δz[k] for i in 1:Nx, j in 1:Ny, k in 1:Nz]
end

function wet_mask_center(xs, ys, zs, seafloor_fn)
    Nx, Ny, Nz = length(xs), length(ys), length(zs)
    m = Array{Bool,3}(undef, Nx, Ny, Nz)
    for k in 1:Nz, j in 1:Ny, i in 1:Nx
        m[i, j, k] = is_wet(seafloor_fn, xs[i], ys[j], zs[k])
    end
    return m
end

ΔV_c = cell_volumes(ug_c, Ny_c, Ly)
ΔV_f = cell_volumes(ug_f, Ny_f, Ly)
wet_cc = wet_mask_center(xc_c, yc_c, zc_c, seafloor_c)
wet_ff = wet_mask_center(xc_f, yc_f, zc_f, seafloor_f)

function ke_at_centers(u, v, w)
    Nx, Ny, Nz = size(v)
    uc = 0.5 .* (u[1:Nx, :, :] .+ u[2:Nx+1, :, :])
    wc = 0.5 .* (w[:, :, 1:Nz] .+ w[:, :, 2:Nz+1])
    return 0.5 .* (uc .^ 2 .+ v .^ 2 .+ wc .^ 2)
end

ke_c = ke_at_centers(u_coarse, v_coarse, w_coarse)
ke_f = ke_at_centers(u_fine, v_fine, w_fine)

mean_b_c = sum(b_coarse[wet_cc] .* ΔV_c[wet_cc]) / sum(ΔV_c[wet_cc])
mean_b_f = sum(b_fine[wet_ff] .* ΔV_f[wet_ff]) / sum(ΔV_f[wet_ff])
min_b_c, max_b_c = minimum(b_coarse[wet_cc]), maximum(b_coarse[wet_cc])
min_b_f, max_b_f = minimum(b_fine[wet_ff]), maximum(b_fine[wet_ff])
KE_c = sum(ke_c[wet_cc] .* ΔV_c[wet_cc])
KE_f = sum(ke_f[wet_ff] .* ΔV_f[wet_ff])

println()
@printf("domain-mean b:     coarse = %.8f   fine = %.8f   rel.diff = %.3e\n",
        mean_b_c, mean_b_f, abs(mean_b_f - mean_b_c) / abs(mean_b_c))
@printf("min b:              coarse = %.6f   fine = %.6f   diff = %.3e\n", min_b_c, min_b_f, min_b_f - min_b_c)
@printf("max b:              coarse = %.6f   fine = %.6f   diff = %.3e\n", max_b_c, max_b_f, max_b_f - max_b_c)
@printf("volume-integrated KE: coarse = %.6e   fine = %.6e   rel.diff = %.3e\n",
        KE_c, KE_f, abs(KE_f - KE_c) / abs(KE_c))

hill_ranges = Dict("hill1" => (-1.35, -0.65), "hill2" => (-0.35, 0.35), "hill3" => (0.65, 1.35))
println()
println("hill-column min b (coarse vs fine):")
for (name, (xlo, xhi)) in sort(collect(hill_ranges))
    ix_c = findall(x -> xlo <= x <= xhi, xc_c)
    ix_f = findall(x -> xlo <= x <= xhi, xc_f)
    mb_c = minimum(b_coarse[ix_c, :, :][wet_cc[ix_c, :, :]])
    mb_f = minimum(b_fine[ix_f, :, :][wet_ff[ix_f, :, :]])
    @printf("  %-6s x∈[%.2f,%.2f]  coarse min b = %.6f   fine min b = %.6f   diff = %.3e\n",
            name, xlo, xhi, mb_c, mb_f, mb_f - mb_c)
end

# ---------------------------------------------------------------------------
# enforce solid cells = 0 (already true from interpolation, but be explicit
# and consistent with how the original run treats dry cells)
# ---------------------------------------------------------------------------
wet_u = wet_mask_center(xf_f, yc_f, zc_f, seafloor_f)   # for reporting only
wet_w = wet_mask_center(xc_f, yc_f, zf_f, seafloor_f)
b_fine[.!wet_ff] .= 0.0
u_fine[.!wet_u]  .= 0.0
w_fine[.!wet_w]  .= 0.0
println()
println("dry fine cells forced to 0: b=", count(.!wet_ff), " / ", length(wet_ff),
        "   u=", count(.!wet_u), " / ", length(wet_u),
        "   w=", count(.!wet_w), " / ", length(wet_w))

# ---------------------------------------------------------------------------
# save for the restart run script
# ---------------------------------------------------------------------------
outfile = joinpath(@__DIR__, "interpolated_state_t1000.jld2")
jldsave(outfile; b_fine, u_fine, v_fine, w_fine, t_restart,
        Nx_f, Ny_f, Nz_f, nfb_b, nfb_u, nfb_v, nfb_w)
println()
println("saved interpolated fine state -> ", outfile)
