using Quaternionic: Quaternion
using Statistics
using Random

"""
    basin_statistics(bf::Matrix{Int}) -> Dict{Int, Float64}

Compute the fraction of pixels belonging to each basin (`0` = boundary/unconverged, `1..3` = roots).
"""
function basin_statistics(bf::Matrix{Int})::Dict{Int,Float64}
    n = Float64(length(bf))
    stats = Dict{Int,Float64}()
    for k in 0:3
        stats[k] = count(==(k), bf) / n
    end
    return stats
end

"""
    basin_entropy(bf::Matrix{Int}; include_boundary::Bool=false) -> Float64

Compute the Shannon basin entropy `S = -Σ p_i * log(p_i)`.
"""
function basin_entropy(bf::Matrix{Int}; include_boundary::Bool=false)::Float64
    stats = basin_statistics(bf)
    keys_use = include_boundary ? (0, 1, 2, 3) : (1, 2, 3)
    total = sum(stats[k] for k in keys_use)
    total <= 0.0 && return 0.0
    S = 0.0
    for k in keys_use
        p = stats[k] / total
        if p > 0.0
            S -= p * log(p)
        end
    end
    return S
end

"""
    spatial_basin_entropy(bf::Matrix{Int}; box_size::Int=8) -> Float64

Compute the Daza-Wagemakers-Georgeot-Guéry-Odelin-Sanjuán spatial basin entropy `S_b`
by partitioning `bf` into `box_size × box_size` boxes and averaging local Shannon entropies.
Higher `S_b` directly quantifies stronger fractal mixing / Wada boundary fragmentation.
"""
function spatial_basin_entropy(bf::Matrix{Int}; box_size::Int=8)::Float64
    w, h = size(bf)
    nx = w ÷ box_size
    ny = h ÷ box_size
    (nx == 0 || ny == 0) && return 0.0
    total_S = 0.0
    n_boxes = nx * ny
    counts = zeros(Int, 4)
    for by in 0:(ny - 1), bx in 0:(nx - 1)
        fill!(counts, 0)
        for j in (by * box_size + 1):((by + 1) * box_size),
            i in (bx * box_size + 1):((bx + 1) * box_size)
            v = bf[i, j]
            if 0 <= v <= 3
                counts[v + 1] += 1
            end
        end
        m = Float64(box_size * box_size)
        box_S = 0.0
        for c in counts
            if c > 0
                p = c / m
                box_S -= p * log(p)
            end
        end
        total_S += box_S
    end
    return total_S / n_boxes
end

"""
    basin_stability(iter_fn::Function, bf::Matrix{Int}, xrange::Tuple{Real,Real}, yrange::Tuple{Real,Real}; eps::Float64=1e-2, n_samples::Int=500, rng=MersenneTwister(42)) -> Float64

Estimate local basin stability: fraction of perturbed samples `(q + ε * noise)` near
the domain that remain in the same basin as `q`.
"""
function basin_stability(
    iter_fn::Function,
    bf::Matrix{Int},
    xrange::Tuple{Real,Real},
    yrange::Tuple{Real,Real};
    eps::Float64=1e-2,
    n_samples::Int=500,
    rng::AbstractRNG=MersenneTwister(42)
)::Float64
    w, h = size(bf)
    xs = range(Float64(xrange[1]), Float64(xrange[2]), length=w)
    ys = range(Float64(yrange[1]), Float64(yrange[2]), length=h)
    same = 0
    for _ in 1:n_samples
        i = rand(rng, 1:w)
        j = rand(rng, 1:h)
        base_b = bf[i, j]
        px = xs[i] + eps * (2.0 * rand(rng) - 1.0)
        py = ys[j] + eps * (2.0 * rand(rng) - 1.0)
        pert_b = iter_fn(Quaternion(px, py, 0.0, 0.0))
        if pert_b == base_b
            same += 1
        end
    end
    return same / n_samples
end

"""
    uncertainty_dimension(bf::Matrix{Int}, grid_resolutions::AbstractVector{Int}=[1, 2, 4, 8, 16]) -> Float64

Estimate the fractal dimension of the basin boundaries from a basin matrix `bf`:
counts boundary pixels (pixels having a neighbor in a different basin) and computes
the box-counting dimension of the boundary set, which is `> 1.0` for fractal boundaries.
"""
function uncertainty_dimension(
    bf::Matrix{Int},
    box_sizes::AbstractVector{Int}=[1, 2, 4, 8, 16]
)::Float64
    w, h = size(bf)
    # Extract boundary mask: pixel differs from any 4-neighbor
    bmask = falses(w, h)
    @inbounds for j in 2:(h - 1), i in 2:(w - 1)
        v = bf[i, j]
        if bf[i - 1, j] != v || bf[i + 1, j] != v || bf[i, j - 1] != v || bf[i, j + 1] != v
            bmask[i, j] = true
        end
    end
    count(bmask) == 0 && return 0.0

    log_inv = Float64[]
    log_cnt = Float64[]
    min_dim = min(w, h)
    for bs in box_sizes
        bs >= min_dim ÷ 2 && continue
        nx = cld(w, bs)
        ny = cld(h, bs)
        occ = 0
        @inbounds for by in 0:(ny - 1), bx in 0:(nx - 1)
            x1 = bx * bs + 1; x2 = min((bx + 1) * bs, w)
            y1 = by * bs + 1; y2 = min((by + 1) * bs, h)
            found = false
            for j in y1:y2, i in x1:x2
                if bmask[i, j]
                    found = true
                    break
                end
            end
            occ += found ? 1 : 0
        end
        if occ > 0
            push!(log_inv, log(Float64(min_dim) / Float64(bs)))
            push!(log_cnt, log(Float64(occ)))
        end
    end
    length(log_cnt) < 2 && return NaN
    mx = mean(log_inv); my = mean(log_cnt)
    num = sum((x - mx) * (y - my) for (x, y) in zip(log_inv, log_cnt))
    den = sum((x - mx)^2 for x in log_inv)
    return den > 1e-15 ? clamp(num / den, 0.0, 2.0) : NaN
end
