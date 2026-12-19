using Quaternionic: Quaternion
using CUDA

"""
    profile_dashboard(grid_sizes=[128, 256, 512]; use_gpu=CUDA.functional())

Profile each panel's compute time across grid sizes (Julia Set, Lyapunov Map, Dimension
Readout, Bifurcation Diagram) and report millisecond timings.
"""
function profile_dashboard(grid_sizes::AbstractVector{Int}=[128, 256, 512]; use_gpu::Bool=CUDA.functional())
    c = Quaternion(-0.8, 0.156, 0.0, 0.0)
    results = NamedTuple[]

    # Warmup
    raw_w = zeros(Int32, 32, 32); img_w = zeros(Float32, 32, 32)
    compute_julia_into!(raw_w, img_w, c, (-2.0, 2.0), (-2.0, 2.0), :xy, 100; use_gpu=use_gpu)
    compute_lyapunov_param_map(collect(range(-2.0, 0.6, length=32)), collect(range(-1.3, 1.3, length=32)); use_gpu=use_gpu)
    fast_boxcount_dim(raw_w)
    compute_bifurcation_diagram(range(-2.0, 0.35, length=64); n_transient=100, n_plot=30)

    for gs in grid_sizes
        raw = zeros(Int32, gs, gs)
        img = zeros(Float32, gs, gs)
        t_julia = @elapsed compute_julia_into!(raw, img, c, (-2.0, 2.0), (-2.0, 2.0), :xy, 100; use_gpu=use_gpu)
        lxs = collect(range(-2.0, 0.6, length=min(gs, 256)))
        lys = collect(range(-1.3, 1.3, length=min(gs, 256)))
        t_lyap = @elapsed compute_lyapunov_param_map(lxs, lys; n_iter=200, n_transient=60, use_gpu=use_gpu)
        t_dim = @elapsed fast_boxcount_dim(raw)
        t_bif = @elapsed compute_bifurcation_diagram(range(-2.0, 0.35, length=240); n_transient=200, n_plot=50)
        entry = (
            grid_size=gs,
            julia_ms=round(t_julia * 1000; digits=2),
            lyapunov_ms=round(t_lyap * 1000; digits=2),
            dimension_ms=round(t_dim * 1000; digits=2),
            bifurcation_ms=round(t_bif * 1000; digits=2),
        )
        push!(results, entry)
        @info "Project 10 Profile ($(gs)×$(gs), gpu=$use_gpu)" entry...
    end
    return results
end
