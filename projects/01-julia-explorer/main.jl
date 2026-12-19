using Quaternionic
using Quaternionic: Quaternion
using GLMakie, StaticArrays, CUDA

include("src/escape_time.jl")
include("src/slice_grid.jl")
include("src/gui.jl")

c0 = Quaternion(-0.8, 0.156, 0.0, 0.0)
headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()

fig, state = explore(c0; use_gpu=use_gpu, show_window=false)
if headless
    out_path = save_julia_figure(fig; dir=joinpath(@__DIR__, "output"))
    @info "Headless render complete" out_path use_gpu
else
    screen = display(fig)
    !isinteractive() && wait(screen)
end
