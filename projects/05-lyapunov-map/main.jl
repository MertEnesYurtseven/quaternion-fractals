using Quaternionic
using Quaternionic: Quaternion
using DynamicalSystems, ChaosTools, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie

include("src/quaternion_ds.jl")
include("src/jacobian_norm.jl")
include("src/lyapunov_field.jl")
include("src/lyapunov_grid.jl")
include("src/lyapunov_plot.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

# Parameter-plane Lyapunov map
c_range_x = range(-2.0, 0.6, length=512)
c_range_y = range(-1.3, 1.3, length=512)
t_run = @elapsed lm = lyapunov_field(c_range_x, c_range_y, Quaternion(0.0, 0.0, 0.0, 0.0), 1000, 300, 512; mode=:parameter, use_gpu=use_gpu)
@info "Project 05 512x512 Lyapunov map computed" use_gpu seconds=round(t_run; digits=4)
fig_map = plot_lyapunov_map(lm, c_range_x, c_range_y; save_path=joinpath(out_dir, "lyapunov_map.png"), show_window=false)

# Side-by-side Lyapunov vs Escape-Time comparison
plot_escape_time_comparison(c_range_x, c_range_y; grid_size=384, n_iter=600, n_transient=200,
    save_path=joinpath(out_dir, "lyapunov_vs_escape.png"), show_window=false)

# Julia-plane Lyapunov map for c = -0.8 + 0.156i
q_range = range(-1.8, 1.8, length=384)
lm_julia = lyapunov_field(q_range, q_range, Quaternion(-0.8, 0.156, 0.0, 0.0), 400, 100, 384; mode=:julia, use_gpu=use_gpu)
plot_lyapunov_map(lm_julia, q_range, q_range;
    title="Julia-Plane Lyapunov Map (c = -0.8 + 0.156i)", xlabel="Re(q0)", ylabel="Im_i(q0)",
    save_path=joinpath(out_dir, "lyapunov_julia.png"), show_window=false)

if !headless
    screen = display(fig_map)
    !isinteractive() && wait(screen)
end
