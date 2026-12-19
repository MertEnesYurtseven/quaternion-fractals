using FractalDimensions
using StaticArrays
using Statistics

"""
    mask_to_statespaceset(mask::Matrix{Bool}; xrange=(-2.0, 2.0), yrange=(-2.0, 2.0)) -> StateSpaceSet{2,Float64}

Extract coordinates of all `true` pixels in a binary mask as a `StateSpaceSet{2,Float64}`
for `FractalDimensions.jl` estimators.
"""
function mask_to_statespaceset(
    mask::AbstractMatrix{Bool};
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0)
)
    w, h = size(mask)
    xs = range(Float64(xrange[1]), Float64(xrange[2]), length=w)
    ys = range(Float64(yrange[1]), Float64(yrange[2]), length=h)
    pts = SVector{2,Float64}[]
    sizehint!(pts, count(mask))
    @inbounds for j in 1:h, i in 1:w
        if mask[i, j]
            push!(pts, SVector{2,Float64}(xs[i], ys[j]))
        end
    end
    return StateSpaceSet(pts)
end

"""
    compute_dimension_dyadic(mask::Matrix{Bool}) -> Float64

Fast exact dyadic grid box-counting dimension directly on a binary `Matrix{Bool}`.
Counts occupied `b × b` boxes across power-of-2 scales `b = 1, 2, 4, ...` and fits
the log-log slope of `log(N(b))` vs `log(1/b)`.
"""
function compute_dimension_dyadic(mask::AbstractMatrix{Bool})::Float64
    n_true = count(mask)
    n_true == 0 && return NaN
    n_true == length(mask) && return 2.0
    n_true <= 2 && return 0.0

    w, h = size(mask)
    min_dim = min(w, h)
    # Build box sizes from 1 up to min_dim ÷ 4
    box_sizes = Int[]
    b = 1
    while b <= max(2, min_dim ÷ 4)
        push!(box_sizes, b)
        b *= 2
    end
    length(box_sizes) < 2 && return NaN

    log_inv_eps = Float64[]
    log_counts = Float64[]
    for bs in box_sizes
        nx = cld(w, bs)
        ny = cld(h, bs)
        occupied = 0
        @inbounds for by in 0:(ny - 1)
            y1 = by * bs + 1
            y2 = min((by + 1) * bs, h)
            for bx in 0:(nx - 1)
                x1 = bx * bs + 1
                x2 = min((bx + 1) * bs, w)
                found = false
                for j in y1:y2, i in x1:x2
                    if mask[i, j]
                        found = true
                        break
                    end
                end
                occupied += found ? 1 : 0
            end
        end
        if occupied > 0
            push!(log_inv_eps, log(Float64(min_dim) / Float64(bs)))
            push!(log_counts, log(Float64(occupied)))
        end
    end
    length(log_counts) < 2 && return NaN

    # Linear regression slope
    mx = mean(log_inv_eps)
    my = mean(log_counts)
    num = sum((x - mx) * (y - my) for (x, y) in zip(log_inv_eps, log_counts))
    den = sum((x - mx)^2 for x in log_inv_eps)
    den <= 1e-15 && return NaN
    return clamp(num / den, 0.0, 2.0)
end

"""
    compute_dimension(mask::Matrix{Bool}; method::Symbol=:fractaldimensions, xrange=(-2.0, 2.0), yrange=(-2.0, 2.0)) -> Float64

Compute the box-counting (capacity, `q = 0`) fractal dimension of a binary Julia set mask.
- `method = :fractaldimensions` (default): converts the mask to a `StateSpaceSet` and calls
  `FractalDimensions.generalized_dim(pts, εs; q=0)` using grid-resolution-aware box sizes.
- `method = :dyadic`: fast direct dyadic grid box counting.
Returns `NaN` for empty masks and `2.0` for completely filled masks, clamped to `[0.0, 2.0]`.
"""
function compute_dimension(
    mask::AbstractMatrix{Bool};
    method::Symbol=:fractaldimensions,
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0)
)::Float64
    n_true = count(mask)
    if n_true == 0
        return NaN
    elseif n_true == length(mask)
        return 2.0
    elseif n_true <= 4
        return 0.0
    end

    if method == :dyadic
        return compute_dimension_dyadic(mask)
    end

    pts = mask_to_statespaceset(mask; xrange=xrange, yrange=yrange)
    w, h = size(mask)
    span_x = Float64(xrange[2] - xrange[1])
    span_y = Float64(yrange[2] - yrange[1])
    pixel_size = max(span_x / max(w - 1, 1), span_y / max(h - 1, 1))
    # Choose box sizes from 1.5 * pixel_size up to 1/4 of domain span so pixel discretization doesn't distort slope
    eps_min = 1.5 * pixel_size
    eps_max = 0.25 * min(span_x, span_y)
    if eps_max <= eps_min * 1.5
        return compute_dimension_dyadic(mask)
    end
    εs = 10 .^ range(log10(eps_min), log10(eps_max), length=12)
    try
        d = FractalDimensions.generalized_dim(pts, εs; q=0, show_progress=false)
        if !isfinite(d)
            return compute_dimension_dyadic(mask)
        end
        return clamp(Float64(d), 0.0, 2.0)
    catch
        return compute_dimension_dyadic(mask)
    end
end
