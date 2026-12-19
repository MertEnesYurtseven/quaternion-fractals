using Octonions, StaticArrays, CUDA, KernelAbstractions, GLMakie

include("src/octonion_notes.jl")
include("src/octonion_iteration.jl")
include("src/gpu_octonion.jl")
include("src/gpu_octonion_runner.jl")
include("src/slicer.jl")
include("src/nonassociative_demo.jl")
include("src/octonion_gui.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

c = Octonion(-0.8, 0.156, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
benchmark_octonion_gpu(c; width=512, height=512, max_iter=80)
demo = run_nonassociative_demo(; width=256, height=256, max_iter=60,
    save_path=joinpath(out_dir, "octonion_nonassociative_demo.png"), show_window=false)

fig, st = explore_octonions(c; width=384, height=384, max_iter=80, use_gpu=use_gpu, show_window=false)
if headless
    save(joinpath(out_dir, "octonion_explorer.png"), fig)
    @info "Project 08 headless render complete" use_gpu assoc_diff_pixels=demo.assoc_diff_pixels
else
    screen = display(fig)
    !isinteractive() && wait(screen)
end
