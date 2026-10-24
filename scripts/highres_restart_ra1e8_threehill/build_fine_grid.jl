println(">>> Step 3 check: build coarse + fine grids, verify stretching ratio and topography <<<")

using Oceananigans
using TopographicHorizontalConvection

const THC = TopographicHorizontalConvection

# ---- original run's domain parameters (from src/simulation.jl DomainConfig / config.toml) ----
const H  = 1.0
const Lx = 4.0     # = α * H, α = 4.0
const Ly = 0.25    # = Lx / (Nx ÷ Ny) at the ORIGINAL Nx=512, Ny=32
const x_stretch = 4.0
const z_stretch = 4.0
const h₀_frac = 0.5
const numhill = 3

const Nx_coarse, Ny_coarse, Nz_coarse = 512, 32, 128
const Nx_fine,   Ny_fine,   Nz_fine   = 1024, 32, 256   # 2x in x and z, y unchanged

# DomainConfig's keyword constructor recomputes Ly = Lx/(Nx÷Ny), which would silently
# shrink Ly when Nx is doubled with Ny held fixed (512÷32=16 -> 0.25, but 1024÷32=32 -> 0.125).
# That is exactly the kind of resolution-coupled hard-coding the task asked us to route
# around without editing src/. Nothing in src/ is modified or copied: we just call
# DomainConfig's auto-generated POSITIONAL constructor (H, Lx, Ly, Nx, Ny, Nz, xs, zs)
# directly, holding Lx and Ly fixed at the original run's values.
domain_coarse = THC.DomainConfig(H, Lx, Ly, Nx_coarse, Ny_coarse, Nz_coarse, x_stretch, z_stretch)
domain_fine   = THC.DomainConfig(H, Lx, Ly, Nx_fine,   Ny_fine,   Nz_fine,   x_stretch, z_stretch)

println("coarse domain: ", domain_coarse)
println("fine   domain: ", domain_fine)

seafloor_coarse = THC.make_seafloor(domain_coarse, h₀_frac, numhill)
seafloor_fine   = THC.make_seafloor(domain_fine,   h₀_frac, numhill)

grid_coarse = THC.make_grid(domain_coarse, seafloor_coarse, CPU(), numhill)
grid_fine   = THC.make_grid(domain_fine,   seafloor_fine,   CPU(), numhill)

ug_coarse = grid_coarse.underlying_grid
ug_fine   = grid_fine.underlying_grid

Δx_coarse = xspacings(ug_coarse, Center())
Δz_coarse = zspacings(ug_coarse, Center())
Δx_fine   = xspacings(ug_fine, Center())
Δz_fine   = zspacings(ug_fine, Center())

println()
println("Δx  coarse: min=", minimum(Δx_coarse), "  max=", maximum(Δx_coarse))
println("Δx  fine:   min=", minimum(Δx_fine),   "  max=", maximum(Δx_fine))
println("Δx  ratio (coarse/fine): min-ratio=", minimum(Δx_coarse)/minimum(Δx_fine),
        "  max-ratio=", maximum(Δx_coarse)/maximum(Δx_fine))
println()
println("Δz  coarse: min=", minimum(Δz_coarse), "  max=", maximum(Δz_coarse))
println("Δz  fine:   min=", minimum(Δz_fine),   "  max=", maximum(Δz_fine))
println("Δz  ratio (coarse/fine): min-ratio=", minimum(Δz_coarse)/minimum(Δz_fine),
        "  max-ratio=", maximum(Δz_coarse)/maximum(Δz_fine))

# ---- verify the rebuilt topography is analytic (not interpolated) and matches the coarse one ----
# sample seafloor height at several x (same analytic function, evaluated on each grid's own x-nodes)
xs_test = [-Lx/2 + 0.01, -Lx/4, 0.0, Lx/4, Lx/2 - 0.01]
println()
println("seafloor_fine(x, y=0, z=0) vs seafloor_coarse(x, y=0, z=0) at sample x (should match exactly):")
for x in xs_test
    hc = seafloor_coarse(x, 0.0, 0.0)
    hf = seafloor_fine(x, 0.0, 0.0)
    println("  x=", x, "  coarse=", hc, "  fine=", hf, "  diff=", hf - hc)
end
