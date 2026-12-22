# we want to know if the flow is hydraulically controlled by calculating the Froude number
# the froude number is the ratio of the flow speed to the wave : Fr = U/c 

# Fr < 1 , the flow is subcritical --> deep, slow waves
# Fr = 1 , the flow is critical --> hydraulically controled, expected near sill crest
# Fr > 1 , the flow is supercritical --> flow gets thinner as it travels down sill, very fast

# a hydraulic jump is where Fr drops abruptly from supercritical (>1) to subcritical (<1)

# the question is how do we determine the wave speed, c, since our flow is continuously stratified
# if we approximate our setup as 2 layers, so the dense layer sliding under lighter water,
# we can calculate the wave speed as c = \sqrt{g' h}

# first, we need to pick an isopycnal that will be the interface between the dense and lighter waters
# b_i(x) is the interface buoyancy
# g'(x) is the reduced gravity , its the buoyancy difference between the layer and water above it
# h(x) is the thickness of the layer

using TopographicHorizontalConvection
using NCDatasets, Statistics, Printf, CairoMakie

t_lo , t_hi = 990.0, 1000.0

data_dir = "/work/hdd/bfxn/ikeshwani/HorizontalConvection/output/GPU/GRC/ra1e8_4xstretch_threehill_baseforcing_zerostart/"
plot_dir = joinpath(data_dir, "figures/froudehydraulics/")
mkpath(plot_dir)
buoy_file = joinpath(data_dir, "buoyancy_seg34.nc")
vel_file = joinpath(data_dir, "velocities_seg34.nc")

#testing a buoyancy interface, lets go with the contour we see on the streamfunction plot
b_interface = -0.352
slab_factor  = 1.0 # reference slab above interface = slab_factor * h
min_cells = 3 # the criteria needed for us to say that the layer is resolved

#just look at the region around sill 1 for now
x_window = (-1.6, -0.3)

# grid stuff
ds1 = NCDataset(joinpath(data_dir, "buoyancy_seg1.nc"))
Nx, Ny, Nz = ds1.attrib["Nx"], ds1.attrib["Ny"], ds1.attrib["Nz"]
x = ds1["x_caa"][:]
z = ds1["z_aac"][:]
Δz = ds1["Δz_aac"][:]
jmid = Ny ÷ 2 # j'th (y direction) middle index
wet = ds1["b"][:, jmid, :, 2] .!= 0 
close(ds1)

# take the time mean buoy and u velocity at the centerline in y 
function centerline_time_mean(file, var)
    ds = NCDataset(file)
    t = ds["time"][:]
    i_lo, i_hi = nearest_xi(t, t_lo), nearest_xi(t, t_hi)
    f = ds[var][:, jmid, :, i_lo:i_hi] # loading the variable at the centerline and in the quasi-eq period
    close(ds)
    return dropdims(mean(f, dims=3), dims=3) 
    # we take the average over the quasi-eq time and drop the time dim giving (x,z) array
end

b = centerline_time_mean(buoy_file, "b")
u = centerline_time_mean(vel_file, "u")

# but since u is stored on the x faces not centers it has x dimension = Nx+1 
# so we will average the two faces so the x dim is Nx
u = 0.5 .* (u[1:end-1, :] .+ u[2:end, :])



function layer_froude(b_i)
    # make our empty arrays for h, U, q, gprime, and Fr
    h = fill(NaN, Nx); U = similar(h); gprime = similar(h); Fr = similar(h); q = similar(h)
    for i in 1:Nx
        k_bot = findfirst(wet[i, :]) # find the lowest wet cell, k increases with z because z[k=1] = -H
        k_bot == nothing && continue # if the columnn has no wet cells, then the findfirst function would return nothing, so in that case we go to the next column
        k_top = k_bot - 1 
        while k_top + 1 <= Nz  && wet[i, k_top + 1] && b[i, k_top + 1] < b_i
            k_top += 1 # this loop checks the next cell up (ktop + 1 ) if the three conditions are met
                        # if it is still inside domain so  k_top +1 <= Nz
                        # if its still wet
                        # and if it's denser than the interface (still part of the "bottom water" layer)
        end 
        # this stops at the first cell that fails, so k_top would be the last dense cell in a continuous row starting at the seafloor
        # now we want to skip the layers that are not resolved or too thin
        
        # so if the layer is less than 3 grid cells thick, then we deem it unresolved
        nlay = k_top - k_bot + 1 # number of cells the layer spans
        nlay < min_cells && continue # skip a thin layer
        layer = k_bot:k_top # the range of k indices in the layer
        
        # to get h, the thickness of the layer, we take the sum of the grid cells in the layer
        h[i] = sum(Δz[layer])

        # this is transport per unit width in layer : \int u dz
        q[i] = sum(u[i, layer] .* Δz[layer]) 

        # which we can use to get our layer depth averaged velocity 
        U[i] = q[i] / h[i]

        # the layer's mean buoyancy, weighted by cell thickness
        b_layer = sum(b[i, layer] .* Δz[layer]) / h[i]

        # now to get the reduced gravity, we need the buoyancy of the water just above the layer
        # rather than use a slab factor like before, we now fix a thin reference slab from the interface
        # i don't really know if this is the best choice, but we can try different factors maybe 0.02, 0.05, 0.1
        d_slab = 0.05  # this is the FIXED thickness of the slab directly above the interface
        z_int  = z[k_top] + Δz[k_top]/2  # top face of the interface layer 
        above  = Int[]      # we are building our "above" layer
        for k in (k_top+1):Nz # for indices within the top of our bottom layer to the top of the domain
            if wet[i, k] && z[k] <= z_int + d_slab # if the fluid layer is actually wet (not topography) and if is not higher than the top of the fixed lighter above layer 
                push!(above, k) # then we can collected those indices and define them as the above layer
            end
        end
        isempty(above) && continue # if no above layers were found that means the layer is at the top of the domain (which wouldn't make sense)
        
        b_above = sum(b[i, above] .* Δz[above]) / sum(Δz[above]) # thickness weighted mean buoy of the above slab

        # now we can calc the reduced gravity
        gprime[i] = b_above - b_layer
        gprime[i] > 0 || continue # if it isn't positive then the bottom layer isn't denser than above, so we skip this column

        # finally Froude number, 
        Fr[i] = U[i] / sqrt(gprime[i] * h[i])
    end
    return (; h, U, q, gprime, Fr)
end

r = layer_froude(b_interface)

# look at the the sill 1 region
inwindow = (x .>= x_window[1]) .& (x .<= x_window[2])

#seafloor height
z_bot = [ (k = findfirst(wet[i, :])) === nothing ? NaN : z[k] - Δz[k]/2 for i in 1:Nx ]
z_int = z_bot .+ r.h # the interface height above the seafloor

b_plot = copy(b); b_plot[.!wet] .= NaN # turn the topography into NaN

fig = Figure(size = (750, 550))
ax1 = Axis(fig[1,1], ylabel = L"z/H")
ax2 = Axis(fig[2,1], xlabel = L"x/H", ylabel = L"\mathrm{Fr} = U/\sqrt{g' h}")

hm = heatmap!(ax1, x[inwindow], z, b_plot[inwindow, :], colormap=:deep, colorrange=(-0.37, -0.30))
Colorbar(fig[1,2], hm, label=L"b")
band!(ax1, x[inwindow], fill(minimum(z), count(inwindow)), z_bot[inwindow], color=:tan)
lines!(ax1, x[inwindow], z_int[inwindow], color=:black, linewidth=2, label = "interface, b = $(b_interface)")
axislegend(ax1, position=:rt)

lines!(ax2, x[inwindow], r.Fr[inwindow], color = :blue)
hlines!(ax2, [1.0], color=:red, linestyle=:dash)
supercrit = inwindow .& (r.Fr .> 1)
scatter!(ax2, x[supercrit], r.Fr[supercrit], color = :red, markersize=4)

linkxaxes!(ax1, ax2)
rowsize!(fig.layout, 2, Relative(0.35))
save(joinpath(plot_dir, "bint-0.352-fixed-slab-0.05_sill1.png"), fig)

#figure 2
fig2 = Figure(size = (750, 500))
for (row, (vals, lab)) in enumerate(((r.h, L"h"), (r.U, L"U"), (r.gprime, L"g'")))
    ax = Axis(fig2[row, 1], ylabel = lab, xticklabelsvisible = row == 3, xlabel = row == 3 ? L"x/H" : "")
    lines!(ax, x[inwindow], vals[inwindow], color = :black)
end
save(joinpath(plot_dir, "bint-0.352-fixed-slab-0.05_sill1_components.png"), fig2)


