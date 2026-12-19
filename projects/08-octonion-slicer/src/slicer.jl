using Octonions
using StaticArrays
using CUDA

const OCT_DIM_NAMES = ("1 (real)", "e1", "e2", "e3", "e4", "e5", "e6", "e7")

"""
    all_28_planes() -> Vector{Tuple{Int,Int}}

Return all `C(8, 2) = 28` distinct 2D coordinate slice planes in 8D octonion space.
"""
function all_28_planes()::Vector{Tuple{Int,Int}}
    return [(i, j) for i in 1:7 for j in (i + 1):8]
end

"""
    octonion_slice(c::Octonion, width::Int, height::Int, xrange, yrange, dim_x::Int=1, dim_y::Int=2, fixed_values::SVector{8,Float64}=SVector(0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0), max_iter::Int=100; scheme=:standard, power=2, d=..., use_gpu=CUDA.functional()) -> Matrix{Int}

Generate a 2D slice of an 8D octonion fractal by varying dimensions `dim_x` and `dim_y`
(`1..8`) while holding the remaining 6 components at `fixed_values`.
Uses GPU acceleration via CUDA when available, with exact CPU fallback using `Octonions.jl`.
"""
function octonion_slice(
    c::Octonion,
    width::Int,
    height::Int,
    xrange::Tuple{Real,Real},
    yrange::Tuple{Real,Real},
    dim_x::Int=1,
    dim_y::Int=2,
    fixed_values::SVector{8,Float64}=SVector{8,Float64}(0, 0, 0, 0, 0, 0, 0, 0),
    max_iter::Int=100;
    scheme::Symbol=:standard,
    power::Int=2,
    d::Octonion=Octonion(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    k::Octonion=DEFAULT_OCT_K,
    use_gpu::Bool=CUDA.functional()
)::Matrix{Int}
    (1 <= dim_x <= 8 && 1 <= dim_y <= 8 && dim_x != dim_y) ||
        throw(ArgumentError("dim_x and dim_y must be distinct integers in 1..8"))

    if use_gpu && CUDA.functional()
        return render_octonion_gpu(
            c, width, height, xrange, yrange, dim_x, dim_y, fixed_values, max_iter;
            scheme=scheme, power=power, d=d, k=k, backend=CUDA.CUDABackend(), T=Float64
        )
    end

    xmin, xmax = Float64(xrange[1]), Float64(xrange[2])
    ymin, ymax = Float64(yrange[1]), Float64(yrange[2])
    dx = width > 1 ? (xmax - xmin) / (width - 1) : 0.0
    dy = height > 1 ? (ymax - ymin) / (height - 1) : 0.0

    out = Matrix{Int}(undef, width, height)
    Threads.@threads for row in 1:height
        vy = ymin + (row - 1) * dy
        @inbounds for col in 1:width
            vx = xmin + (col - 1) * dx
            comps = ntuple(k -> k == dim_x ? vx : (k == dim_y ? vy : fixed_values[k]), 8)
            o0 = Octonion(comps...)
            out[col, row] = octonion_escape(o0, c, max_iter; scheme=scheme, power=power, d=d, k=k)
        end
    end
    return out
end
