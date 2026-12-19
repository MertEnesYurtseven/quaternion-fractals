using Quaternionic: Quaternion
using CUDA

"""
    sweep_dimension(param_range::AbstractVector{<:Quaternion}, grid_size::Int=256, max_iter::Int=100; kwargs...) -> Vector{Float64}

Compute the box-counting fractal dimension for each quaternion parameter `c` in `param_range`.
Generates binary masks on GPU (when available) and computes box-counting dimensions across
parameter values using multithreading.
"""
function sweep_dimension(
    param_range::AbstractVector{<:Quaternion},
    grid_size::Int=256,
    max_iter::Int=100;
    plane::Symbol=:xy,
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    use_gpu::Bool=CUDA.functional(),
    method::Symbol=:fractaldimensions,
    return_masks::Bool=false,
    verbose::Bool=true
)
    n = length(param_range)
    masks = Vector{Matrix{Bool}}(undef, n)

    # Generate masks on GPU sequentially (CUDA handles massive parallelism inside each grid)
    # or on CPU in parallel if GPU is disabled
    if use_gpu && CUDA.functional()
        for idx in 1:n
            masks[idx] = binary_mask(param_range[idx], grid_size, xrange, yrange, plane, max_iter; use_gpu=true)
        end
    else
        Threads.@threads for idx in 1:n
            masks[idx] = binary_mask(param_range[idx], grid_size, xrange, yrange, plane, max_iter; use_gpu=false)
        end
    end

    dims = Vector{Float64}(undef, n)
    Threads.@threads for idx in 1:n
        dims[idx] = compute_dimension(masks[idx]; method=method, xrange=xrange, yrange=yrange)
    end

    if verbose
        valid = filter(isfinite, dims)
        @info "Dimension sweep complete" n_params=n grid_size valid_count=length(valid) min_dim=(isempty(valid) ? NaN : round(minimum(valid); digits=3)) max_dim=(isempty(valid) ? NaN : round(maximum(valid); digits=3))
    end

    return return_masks ? (dims, masks) : dims
end

"""
    sweep_real_axis(; n=50, grid_size=257, max_iter=100, kwargs...) -> Tuple{Vector{Float64}, Vector{Float64}}

Sweep `c` along the real axis from `-2.0` to `0.5`.
"""
function sweep_real_axis(; n::Int=50, grid_size::Int=257, max_iter::Int=100, kwargs...)
    rs = collect(range(-2.0, 0.5, length=n))
    cs = [Quaternion(r, 0.0, 0.0, 0.0) for r in rs]
    dims = sweep_dimension(cs, grid_size, max_iter; kwargs...)
    return rs, dims
end

"""
    sweep_complex_border(; n=50, grid_size=257, max_iter=100, kwargs...) -> Tuple{Vector{Float64}, Vector{Float64}}

Sweep `c(θ) = -0.75 + 0.1*exp(iθ)` in the `(real, i)` quaternion plane around the
Mandelbrot period-2/cardioid neck boundary.
"""
function sweep_complex_border(; n::Int=50, grid_size::Int=257, max_iter::Int=100, kwargs...)
    thetas = collect(range(0.0, 2π, length=n))
    cs = [Quaternion(-0.75 + 0.1 * cos(θ), 0.1 * sin(θ), 0.0, 0.0) for θ in thetas]
    dims = sweep_dimension(cs, grid_size, max_iter; kwargs...)
    return thetas, dims
end

"""
    sweep_boundary_arc(; n=50, grid_size=257, max_iter=100, kwargs...) -> Tuple{Vector{Float64}, Vector{Float64}}

Trace the exact boundary of the Mandelbrot main cardioid:
`c(t) = 0.5*exp(it) - 0.25*exp(2it)` for `t ∈ [0, 2π]`.
"""
function sweep_boundary_arc(; n::Int=50, grid_size::Int=257, max_iter::Int=100, kwargs...)
    ts = collect(range(0.0, 2π, length=n))
    cs = [
        Quaternion(
            0.5 * cos(t) - 0.25 * cos(2t),
            0.5 * sin(t) - 0.25 * sin(2t),
            0.0,
            0.0
        ) for t in ts
    ]
    dims = sweep_dimension(cs, grid_size, max_iter; kwargs...)
    return ts, dims
end
