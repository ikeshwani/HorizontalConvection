using TopographicHorizontalConvection
using NCDatasets
using Printf
using NaNStatistics

t_lo, t_hi = 990.0, 1000.0
data_dir = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"

# grid, wet mask, and \nu
ds = NCDataset(joinpath(data_dir, "buoyancy_seg34.nc"))
Nx, Ny, Nz = ds.attrib["Nx"], ds.attrib["Ny"], ds.attrib["Nz"]
Ra, Pr, b★, H = ds.attrib["Ra"], ds.attrib["Pr"], ds.attrib["b★"], ds.attrib["H"]
ν = sqrt(Pr * b★ * H^3 / Ra)

jmid = Ny ÷ 2 

Δx = ds["Δx_caa"][:]
Δy = ds["Δy_aca"][:]
Δz = ds["Δz_aac"][:]

delta_x_max = maximum(Δx)
delta_z_max = maximum(Δz)

Δ_max = maximum([delta_x_max, delta_z_max])

wet = ds["b"][:,:,:,2] .!= 0
wet2d = wet[:, jmid, :]

vol2d = Δx * Δz' # shape delta x , delta z 

ds_o = NCDataset(joinpath(data_dir, "oceanostics_seg34.nc"))

εlast = ds_o["ε"][:, 1, :, :]

# ε:   (Nx, Nz, Nt) dissipation, already sliced to the equilibrium window
# vol: (Nx, Ny, Nz) cell volumes, e.g. Δx .* Δy .* Δz
# wet: (Nx, Ny, Nz) Bool mask, true for fluid cells (excludes solid)
function eta_from_mean_eps(ε, vol, wet, ν)
    ε_t    = dropdims(nanmean(ε, dims=3), dims=3)   # time average first
    ε_mean = sum(ε_t[wet] .* vol[wet]) / sum(vol[wet])
    η      = (ν^3 / ε_mean)^(1/4)
    return η, ε_mean
end

η̄, ε̄ = eta_from_mean_eps(εlast, vol2d, wet2d, ν)
println("⟨ε⟩ = ", ε̄, "   η̄ = ", η̄, "   Δmax/η̄ = ", Δ_max / η̄)