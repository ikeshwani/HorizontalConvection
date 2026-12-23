# we want to know if the flow is hydraulically controlled by calculating the Froude number
# the froude number is the ratio of the flow speed to the wave : Fr = U/c 

# Fr < 1 , the flow is subcritical --> deep, slow waves
# Fr = 1 , the flow is critical --> hydraulically controled, expected near sill crest
# Fr > 1 , the flow is supercritical --> flow gets thinner as it travels down sill, very fast

# a hydraulic jump is where Fr drops abruptly from supercritical (>1) to subcritical (<1)

# the question is how do we determine the wave speed, c, since our flow is continuously stratified
# if we approximate our setup as 2 layers, so the dense layer sliding under lighter water,
# we can use two layer SW theory and use the composite froude number (G) to reveal the stability
# G^2 = F_1^2 + F_2^2 , where layer 1 is bottom layer & layer 2 is the upper
# F_1^2 = U_1^2/g' h_1 --> we've basically already found this
# F_2^2 = U_2^2/g' h_2 --> we need to choose a top isopycnal for this


# first, we need to pick an isopycnal that will be the interface between the dense and lighter waters
# b_i(x) is the interface buoyancy --> after some testing we've gone with b=-0.34
# b_top is the top interface buoyancy --> first test will be b=-0.32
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
b_interface = -0.34
b_top = -0.3 # top of the upper layer 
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



function layer_froude(b_i, b_top)
    # make our empty arrays for h, U, q, gprime, and Fr
    h1 = fill(NaN, Nx); h2 = fill(NaN, Nx); U1 = fill(NaN, Nx); U2 = fill(NaN, Nx)
    gprime = fill(NaN, Nx); F1sq = fill(NaN, Nx); F2sq = fill(NaN, Nx); G = fill(NaN, Nx)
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
        bot_layer = k_bot:k_top # the range of k indices in the bottom layer

        #building the upper layer, from above the interface (b_int) up to where b first > b_top
        k2_bot = k_top + 1 # the bottom of the second layer is immediately after the top of the interface
        k2_top = k2_bot - 1 # initially set the top of the second layer at the top of the first
        while k2_top + 1 <= Nz && wet[i, k2_top + 1] && b[i, k2_top +1] < b_top # then to find the indices of the "upper layer" we
            k2_top += 1                                  # find the indices where we are still within Nz, wet, and buoyancy is less than the b_top threshold
                                                         # if those three are met, then we can keep indexing up
        end
        k2_top - k2_bot +1 < min_cells && continue  # check how many grid cells the top layer spans, and if it is less than three grid cells deep, its unresolved
        up_layer = k2_bot:k2_top # finallt we have the range of k indices in our upper layer
        
        # now we can build our h1 and h2 arrays, the thickness of each layer
        # we take the sum of the grid cells in the corresponding layer
        h1[i] = sum(Δz[bot_layer])
        h2[i] = sum(Δz[up_layer])

        # calculate the layer depth averaged velocity 
        U1[i] = sum(u[i, bot_layer] .* Δz[bot_layer]) / h1[i]
        U2[i] = sum(u[i, up_layer] .* Δz[up_layer]) / h2[i]

        # the layer's mean buoyancy, weighted by cell thickness
        b1 = sum(b[i, bot_layer] .* Δz[bot_layer]) / h1[i]
        b2 = sum(b[i, up_layer] .* Δz[up_layer]) / h2[i]

        # the reduced gravity 
        gprime[i] = b2 - b1
        gprime[i] > 0 || continue # if it isn't positive then the bottom layer isn't denser than the upper, so skip this column

        # finally Froude number, 
        F1sq[i] = U1[i]^2 / (gprime[i] * h1[i])
        F2sq[i] = U2[i]^2 / (gprime[i] * h2[i])

        # and the composite froude number 
        G[i] = sqrt(F1sq[i] + F2sq[i])
    end
    return (; h1, h2, U1, U2, gprime, F1sq, F2sq, G)
end

r = layer_froude(b_interface, b_top)

# look at the the sill 1 region
inwindow = (x .>= x_window[1]) .& (x .<= x_window[2])

#seafloor height
z_bot = [ (k = findfirst(wet[i, :])) === nothing ? NaN : z[k] - Δz[k]/2 for i in 1:Nx ]
z_int = z_bot .+ r.h1 # the interface height above the seafloor between layers 1 and 2
z_up = z_int .+ r.h2 # top of layer 2

b_plot = copy(b); b_plot[.!wet] .= NaN # turn the topography into NaN

# i now also want to add an epsilon curve to the first figure so let's load in the ep data
eps_file = joinpath(data_dir, "oceanostics_seg34.nc")   
eps_var  = "ε"                                           

ds_eps = NCDataset(eps_file)
t  = ds_eps["time"][:]
i_lo, i_hi = nearest_xi(t, t_lo), nearest_xi(t, t_hi)
ε_t = ds_eps[eps_var][:, 1, :, i_lo:i_hi] # [Nx, Nz, time]
close(ds_eps)

ε_mean = dropdims(mean(ε_t, dims=3), dims=3) # quasi equilibrium mean
ε_mean[.!wet] .= 0 # set topo regions to zero

# now we want to find the dissipation integrated over the whole column and over the dense layer
E1 = fill(NaN, Nx) # define array for ε integrated over dense layer
Ecol = fill(NaN, Nx) # define array for ε integrated over column

# now we go through every column through the x-component 1:Nx
for i in 1:Nx
    isnan(z_int[i]) && continue
    w = wet[i, :] # w is a true false array, true for fluid, false for topography
    layer = w .& (z .< z_int[i]) # we are defining what the layer of the deep water is in an easier way
                                 # since we already calculated z_int (height of interface) the layer is just 
                                 # is it wet & is it below the height of interface?
    E1[i] = sum(ε_mean[i, layer] .* Δz[layer]) # this is the integrated dissipation, \int \varepsilon dz IN the deep layer
    Ecol[i] = sum(ε_mean[i, w] .* Δz[w]) # this is the integrated dissipation, over the entire wet column
                                          # we wanna calculate both to see how much of the total dissipation occurs in dense layer
end


# fig 1 : the two layers and the composite froude number
fig = Figure(size = (750, 800))
ax1 = Axis(fig[1,1], ylabel = L"z/H")
ax2 = Axis(fig[2,1], ylabel = L"G = \sqrt{F_1^2 + F_2^2}")
ax3 = Axis(fig[3,1], xlabel = L"x/H", ylabel = L"\int \varepsilon \, dz", yscale=log10)

hm = heatmap!(ax1, x[inwindow], z, b_plot[inwindow, :], colormap=:deep, colorrange=(-0.37, -0.30))
Colorbar(fig[1,2], hm, label=L"b")
band!(ax1, x[inwindow], fill(minimum(z), count(inwindow)), z_bot[inwindow], color=:tan)
lines!(ax1, x[inwindow], z_int[inwindow], color=:black, linewidth=2, label = "interface, b = $(b_interface)")
lines!(ax1, x[inwindow], z_up[inwindow], color =:lightgray, linewidth= 2, linestyle = :dash, label = "top of layer 2, b = $(b_top)")
axislegend(ax1, position=:rt)

lines!(ax2, x[inwindow], r.G[inwindow], color = :blue)
hlines!(ax2, [1.0], color=:red, linestyle=:dash)
supercrit = inwindow .& (r.G .> 1)
scatter!(ax2, x[supercrit], r.G[supercrit], color = :red, markersize=4)

lines!(ax3, x[inwindow], E1[inwindow],   color = :magenta3, label = "dense layer")
lines!(ax3, x[inwindow], Ecol[inwindow], color = :purple4,  label = "whole column")
vlines!(ax3, [-0.43], color = :deeppink, linestyle = :dot)    # jump location from G
axislegend(ax3, position = :lt)

linkxaxes!(ax1, ax2, ax3)
rowsize!(fig.layout, 2, Relative(0.35))
save(joinpath(plot_dir, "twolayer_bint$(b_interface)_btop$(b_top)_sill1.png"), fig)

#figure 2 : plotting the components of composite froude number
F1 = sqrt.(r.F1sq)
F2 = sqrt.(r.F2sq)
fig2 = Figure(size = (750, 700))
panels = (
    ((r.h1, r.h2), (L"h_1", L"h_2"), "layer thickness"), 
    ((r.U1, r.U2), (L"U_1", L"U_2"), "layer velocity"), 
    ((r.gprime,),   (L"g'",),          "reduced gravity"), 
    ((F1, F2),     (L"F_1", L"F_2"), "layer Froude numbers")
)

for (row, (vals, labs, ylab)) in enumerate(panels)
    ax = Axis(fig2[row, 1], ylabel = ylab, xticklabelsvisible = row == length(panels), xlabel = row == length(panels) ? L"x/H" : "")
    for (v, lab, col) in zip(vals, labs, (:black, :gray))
        lines!(ax, x[inwindow], v[inwindow], color = col, label = lab)
    end
    length(vals) > 1 && axislegend(ax, position=:lt)
    row == 2 && hlines!(ax, [0.0], color=:lightgray)
    row == 4 && hlines!(ax, [1.0], color=:red, linestyle=:dash)
end
save(joinpath(plot_dir, "twolayer_bint$(b_interface)_btop$(b_top)_sill1_components.png"), fig2)


