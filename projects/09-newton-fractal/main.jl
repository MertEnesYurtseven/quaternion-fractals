using Quaternionic
using Quaternionic: Quaternion
using ForwardDiff, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie

include("src/newton_step.jl")
include("src/forwarddiff_newton.jl")
include("src/root_detection.jl")
include("src/jacobian_compare.jl")
include("src/newton_3d_slice.jl")
include("src/newton_variants.jl")
include("src/rational_newton.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

# 1. Analytic vs ForwardDiff Jacobian comparison & benchmark
cmp = compare_newton(Quaternion(1.1, 0.3, -0.2, 0.1); n=3)
@info "Analytic vs ForwardDiff Newton check" use_gpu cmp.same_root cmp.iters_analytic cmp.iters_autodiff cmp.jac_err
benchmark_jacobians(; n_steps=5_000, n=3)

# 2. 2D Newton fractals for q^3 - 1 and q^4 - 1
f2d_q3 = newton_field_2d((-2.0, 2.0), (-2.0, 2.0), 512; n=3, max_iter=80, use_gpu=use_gpu)
plot_newton_2d(f2d_q3; n=3, save_path=joinpath(out_dir, "newton_q3_2d.png"), show_window=false)

f2d_q4 = newton_field_2d((-2.0, 2.0), (-2.0, 2.0), 512; n=4, max_iter=80, use_gpu=use_gpu)
plot_newton_2d(f2d_q4; n=4, save_path=joinpath(out_dir, "newton_q4_2d.png"), show_window=false)

# 3. 3D volume & boundary isosurface
f3d = newton_field_3d((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), 64, 0.0, 60; n=3, use_gpu=use_gpu)
plot_newton_3d(f3d; save_path=joinpath(out_dir, "newton_q3_3d_volume.png"), show_window=false)
fig_iso = plot_newton_isosurface(f3d; save_path=joinpath(out_dir, "newton_q3_3d_isosurface.png"), show_window=false)

# 4. Convergence rate comparison (Newton vs Halley vs Broyden vs Damped)
compare_convergence_rates(Quaternion(1.4, 0.35, 0.15, 0.0);
    save_path=joinpath(out_dir, "newton_variants_convergence.png"), show_window=false)

if !headless
    screen = display(fig_iso)
    !isinteractive() && wait(screen)
end
