using Quaternionic
using Quaternionic: Quaternion
using ChaosTools, DynamicalSystems, GLMakie, CUDA, KernelAbstractions, StaticArrays

include("src/roots.jl")
include("src/basin_iteration.jl")
include("src/newton_basin.jl")
include("src/basin_grid.jl")
include("src/basin_stats.jl")
include("src/basin_plot.jl")
include("src/rotation_basins.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

# Relaxed cubic map basins over quaternion slice
bf = basin_field(-2.0, 2.0, -2.0, 2.0, 512, :xy, 120, 1e-4; use_gpu=use_gpu)
plot_basins(bf; title="Relaxed Cubic Map Basins (q³ - 1 = 0)",
    save_path=joinpath(out_dir, "cubic_basins.png"), show_window=false)

# Compare with Newton basins (intricate Wada fractal boundaries)
nf = newton_basin_field(-2.0, 2.0, -2.0, 2.0, 512, :xy, 100, 1e-4; use_gpu=use_gpu)
fig_newton = plot_basins(nf; title="Quaternion Newton Fractal Basins (q³ - 1 = 0)",
    save_path=joinpath(out_dir, "newton_basins.png"), show_window=false)
plot_basin_pie(nf; save_path=joinpath(out_dir, "newton_basin_pie.png"), show_window=false)

# Basin entropy vs perturbation ε
ent = plot_basin_entropy_vs_param(range(0.0, 0.75, length=12); grid_size=256,
    save_path=joinpath(out_dir, "basin_entropy_vs_eps.png"), show_window=false)

# Rotation basins extra
rf = rotation_basin_field(256)
plot_basins(rf; title="Quaternion 3D Rotation Basins (j = 0.15 slice)",
    save_path=joinpath(out_dir, "rotation_basins.png"), show_window=false)

stats = basin_statistics(nf)
bdim = uncertainty_dimension(nf)
@info "Project 06 complete" use_gpu stats boundary_dim=round(bdim; digits=3) spatial_entropy=round(spatial_basin_entropy(nf); digits=4)

if !headless
    screen = display(fig_newton)
    !isinteractive() && wait(screen)
end
