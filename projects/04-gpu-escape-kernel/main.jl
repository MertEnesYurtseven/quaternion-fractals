using Quaternionic
using Quaternionic: Quaternion
using CUDA, KernelAbstractions, GLMakie

include("src/gpu_types.jl")
include("src/escape_kernel.jl")
include("src/gpu_runner.jl")
include("src/benchmark.jl")
include("src/backend_compare.jl")
include("src/gpu_gui.jl")

c = Quaternion(-0.8, 0.156, 0.0, 0.0)
headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()
backend  = use_gpu ? CUDA.CUDABackend() : KernelAbstractions.CPU()
out_dir = joinpath(@__DIR__, "output")
mkpath(out_dir)

compare_backends(c, 1024, 1024, 100)
bench = benchmark(c, [128, 256, 512, 1024, 2048]; max_iter=100, save_path=joinpath(out_dir, "gpu_benchmark.png"), show_window=false)
fig, st = explore_gpu(c; width=1280, height=720, max_iter=100, backend=backend, show_window=false)
if headless
    save(joinpath(out_dir, "gpu_julia_hd.png"), fig)
    free_context!(st.ctx[])
    @info "Project 04 headless render complete" use_gpu fps_4k=round(bench.fps_4k; digits=1)
else
    screen = display(fig)
    !isinteractive() && wait(screen)
    free_context!(st.ctx[])
end
