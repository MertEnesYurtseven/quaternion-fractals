using Quaternionic: Quaternion
using GLMakie
using CUDA

"""
    check_convergence(c::Quaternion, grid_sizes=[64, 128, 256, 512, 1024]; max_iter=100, tol=0.05, use_gpu=CUDA.functional(), method=:fractaldimensions, save_path=nothing, show_window=false)

Compute box-counting dimension across multiple grid resolutions, plot dimension vs. `1 / grid_size`,
and warn if the estimate has not converged within `tol` at the finest resolution.
Returns `(grid_sizes, dims, converged, fig)`.
"""
function check_convergence(
    c::Quaternion,
    grid_sizes::AbstractVector{Int}=[64, 128, 256, 512, 1024];
    max_iter::Int=100,
    tol::Float64=0.05,
    use_gpu::Bool=CUDA.functional(),
    method::Symbol=:fractaldimensions,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    dims = Float64[]
    for gs in grid_sizes
        mask = binary_mask(c, gs, (-2.0, 2.0), (-2.0, 2.0), :xy, max_iter; use_gpu=use_gpu)
        d = compute_dimension(mask; method=method)
        push!(dims, d)
    end

    converged = false
    if length(dims) >= 2 && isfinite(dims[end]) && isfinite(dims[end - 1])
        delta = abs(dims[end] - dims[end - 1])
        converged = delta <= tol
        if !converged
            @warn "Box-counting dimension has not converged within tolerance" c grid_sizes dims delta tol
        end
    end

    inv_gs = [1.0 / Float64(gs) for gs in grid_sizes]
    fig = Figure(size=(800, 480))
    ax = Axis(
        fig[1, 1];
        title="Multi-Resolution Convergence — c = $(round(c[1];digits=3)) + $(round(c[2];digits=3))i",
        xlabel="1 / grid_size",
        ylabel="Estimated Dimension D",
        limits=(nothing, (0.0, 2.15))
    )
    valid = findall(isfinite, dims)
    if !isempty(valid)
        lines!(ax, inv_gs[valid], dims[valid]; color=:teal, linewidth=2.0)
        scatter!(ax, inv_gs[valid], dims[valid]; color=:crimson, markersize=10)
    end

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end

    return (grid_sizes=collect(grid_sizes), dims=dims, converged=converged, fig=fig)
end
