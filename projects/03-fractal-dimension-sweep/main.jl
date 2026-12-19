using Quaternionic
using Quaternionic: Quaternion
using FractalDimensions, GLMakie, CUDA, KernelAbstractions, StaticArrays

include("src/binary_julia.jl")
include("src/dimension_wrapper.jl")
include("src/sweep.jl")
include("src/plot_dimension.jl")
include("src/convergence.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

# 1. Real-axis sweep
c_values = [Quaternion(r, 0.0, 0.0, 0.0) for r in range(-2.0, 0.5, length=50)]
dims, masks = sweep_dimension(c_values, 257, 100; use_gpu=use_gpu, return_masks=true)
rs = [real(c) for c in c_values]
fig_real = plot_dimension_sweep(rs, dims; xlabel="Re(c)", title="Real Axis Sweep: D vs Re(c)",
    save_path=joinpath(out_dir, "sweep_real_axis.png"), show_window=false)
plot_3d_landscape(masks, rs, dims;
    save_path=joinpath(out_dir, "landscape_real_axis.png"), show_window=false)

# 2. Complex border & cardioid boundary arc sweeps
thetas, dims_border = sweep_complex_border(; n=40, grid_size=257, max_iter=100, use_gpu=use_gpu)
plot_dimension_sweep(thetas, dims_border; xlabel="Angle θ (rad)", title="Complex Border Sweep: c(θ) = -0.75 + 0.1e^{iθ}",
    save_path=joinpath(out_dir, "sweep_complex_border.png"), show_window=false)

ts, dims_arc = sweep_boundary_arc(; n=40, grid_size=257, max_iter=100, use_gpu=use_gpu)
plot_dimension_sweep(ts, dims_arc; xlabel="Angle t (rad)", title="Mandelbrot Cardioid Boundary Arc Sweep",
    save_path=joinpath(out_dir, "sweep_boundary_arc.png"), show_window=false)

# 3. Multi-resolution convergence check
conv = check_convergence(Quaternion(-0.8, 0.156, 0.0, 0.0), [64, 128, 256, 512, 1024];
    max_iter=100, use_gpu=use_gpu, save_path=joinpath(out_dir, "convergence.png"), show_window=false)
@info "Project 03 complete" use_gpu converged=conv.converged dims=round.(conv.dims; digits=3)

if !headless
    screen = display(fig_real)
    !isinteractive() && wait(screen)
end
