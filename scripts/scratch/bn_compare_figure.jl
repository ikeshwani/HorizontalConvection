# B&N closure comparison figure, Hills 1-3, Ra=1e8, t = 990 -> 1000.
#
# For each hill: measure the Ψ_<^L(b) sweep directly from u and b (the curve
# in black), and compare it against two F_BN-based estimates that use only
# the diffusive buoyancy convergence (independent of velocity):
#
#   Q_eff = -F_BN(b2)/Δb                    (single-point estimate, red line)
#   Ψ_avg = (1/Δb) ∫_{b1}^{b2} Ψ_<^L(b) db   (measured band average, blue line)
#   Ψ(b_m)                                   (measured at the band midpoint, orange)
#   Ψ(b2)                                    (measured total inflow, B&N step target, gray)
#
# All transports in units of κLy. Saves BN_compare_hill<N>.png per hill.

include("bn_method_lib.jl")
using CairoMakie
using Printf

t_lo, t_hi  = 990.0, 1000.0
n_sweep_pts = 21

data_dir      = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
buoyancy_file = joinpath(data_dir, "buoyancy_seg34.nc")
velocity_file = joinpath(data_dir, "velocities_seg34.nc")
grid_file     = joinpath(data_dir, "buoyancy_seg1.nc")
out_dir       = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/scripts/scratch/"

hills = [
    (name = "hill1", label = "Hill 1", x_in = -1.35, x_out = -0.65),
    (name = "hill2", label = "Hill 2", x_in = -0.35, x_out =  0.35),
    (name = "hill3", label = "Hill 3", x_in =  0.65, x_out =  1.35),
]

gc = load_grid_constants(grid_file)
println("κ = ", gc.κ, "   Ly = ", gc.Ly, "   κLy = ", gc.κLy)

for hill in hills
    b1 = edge_threshold(gc, buoyancy_file, hill.x_in,  t_lo, t_hi)
    b2 = edge_threshold(gc, buoyancy_file, hill.x_out, t_lo, t_hi)
    Δb  = b2 - b1
    b_m = (b1 + b2) / 2

    hill_idx, bl_idx = hill_region_indices(gc, hill.x_in, hill.x_out)
    F_BN_b1, F_BN_b2 = F_BN_time_mean(gc, buoyancy_file, hill_idx, bl_idx, b1, b2, t_lo, t_hi)
    Q_eff = -F_BN_b2 / Δb / gc.κLy

    bs = collect(range(b1, b2, length=n_sweep_pts))
    Ψs = measured_psi_sweep(gc, buoyancy_file, velocity_file, hill.x_in, hill.x_out, bs, t_lo, t_hi) ./ gc.κLy

    Ψ_mid = Ψs[argmin(abs.(bs .- b_m))]
    Ψ_avg = sum((Ψs[1:end-1] .+ Ψs[2:end]) ./ 2 .* diff(bs)) / Δb
    Ψ_tot = Ψs[end]

    @printf("\n---- %s, t=%.0f->%.0f, units of κLy ----\n", hill.label, t_lo, t_hi)
    @printf("b1 = %.5f   b2 = %.5f   Δb = %.5f\n", b1, b2, Δb)
    @printf("F_BN(b1)  [~0 check]          = %8.3f\n", F_BN_b1 / gc.κLy)
    @printf("Q_eff = -F_BN(b2)/Δb          = %8.2f\n", Q_eff)
    @printf("Method 1: Ψ(b_m), measured    = %8.2f\n", Ψ_mid)
    @printf("Method 2: band avg, measured  = %8.2f\n", Ψ_avg)
    @printf("Ψ(b2), total inflow           = %8.2f\n", Ψ_tot)

    fig = Figure(size = (450, 340))
    ax  = Axis(fig[1, 1], xlabel = "b", ylabel = "Ψ_<^L(b)  [κLy]", title = hill.label)

    lines!(ax, bs, Ψs, color = :black, label = "Ψ_<^L(b), measured")
    hlines!(ax, [Q_eff], color = :red, linewidth = 2, label = "Q_eff = |F_BN(b₂)|/Δb")
    hlines!(ax, [Ψ_avg], color = :blue, linestyle = :dash, label = "Method 2: band average")
    scatter!(ax, [b_m], [Ψ_mid], color = :orange, markersize = 12, label = "Method 1: Ψ(b_m)")
    scatter!(ax, [b2], [Ψ_tot], color = :gray, marker = :diamond, markersize = 12, label = "Ψ(b₂), total inflow")
    lines!(ax, [b1, b1, b2], [0, Ψ_tot, Ψ_tot], color = :gray, linestyle = :dot, label = "B&N step")

    axislegend(ax, position = :lt, framevisible = false, labelsize = 9)
    outfile = joinpath(out_dir, "BN_compare_$(hill.name).png")
    save(outfile, fig)
    println("saved -> ", outfile)
end
