using Quaternionic
using Quaternionic: Quaternion
using ForwardDiff, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie

include("src/de_hand.jl")
include("src/de_autodiff.jl")
include("src/ray_march.jl")
include("src/render_3d.jl")
include("src/compare.jl")

c = Quaternion(-0.2, 0.6, 0.2, 0.2)
headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_path = joinpath(@__DIR__, "output", "mandelbulb_de_comparison.png")

res = compare_de_methods(c; width=200, height=200, max_steps=96, max_iter=20, save_path=out_path, show_window=false)
@info "Saved comparison image" out_path max_diff=res.max_diff use_gpu
if !headless
    screen = display(res.fig)
    !isinteractive() && wait(screen)
end
