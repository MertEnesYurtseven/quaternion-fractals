using Quaternionic
using Quaternionic: Quaternion
using DynamicalSystems, ChaosTools, FractalDimensions, GLMakie, CUDA, KernelAbstractions, StaticArrays

include("src/dashboard_state.jl")
include("src/panel_julia.jl")
include("src/panel_lyapunov.jl")
include("src/panel_dimension.jl")
include("src/panel_bifurcation.jl")
include("src/compute_pipeline.jl")
include("src/dashboard_interactions.jl")
include("src/dashboard_layout.jl")
include("src/dashboard_profile.jl")

headless = get(ENV, "HEADLESS", "0") == "1"
use_gpu  = get(ENV, "USE_GPU", "1") != "0" && CUDA.functional()

state = DashboardState(use_gpu=use_gpu)
fig, dash = build_dashboard(state; compute_initial=true)

if headless
    out_dir = joinpath(@__DIR__, "output")
    mkpath(out_dir)
    img_path = export_dashboard_image(fig, joinpath(out_dir, "chaos_dashboard.png"); px_per_unit=2.0)
    state_path = save_state(dash.state, joinpath(out_dir, "dashboard_state.toml"))
    prof = profile_dashboard([128, 256, 512]; use_gpu=use_gpu)
    @info "Project 10 headless run complete" use_gpu img_path state_path
else
    screen = display(fig)
    !isinteractive() && wait(screen)
end
