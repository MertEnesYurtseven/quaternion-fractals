using Quaternionic: Quaternion
using StaticArrays
using CUDA
using KernelAbstractions

const VALID_PLANES = Dict{Symbol,Tuple{Int,Int}}(
    :xy => (1, 2),
    :xz => (1, 3),
    :xw => (1, 4),
    :yz => (2, 3),
    :yw => (2, 4),
    :zw => (3, 4),
)

"""
    plane_axes(plane::Symbol) -> Tuple{Int,Int}

Map slice plane symbol (`:xy`, `:xz`, `:xw`, `:yz`, `:yw`, `:zw`) to 1-based quaternion
component indices `(ix, iy)` where `1 => real (x), 2 => i (y), 3 => j (z), 4 => k (w)`.
"""
function plane_axes(plane::Symbol)::Tuple{Int,Int}
    haskey(VALID_PLANES, plane) || throw(ArgumentError("Invalid plane :$plane. Expected one of $(collect(keys(VALID_PLANES)))."))
    return VALID_PLANES[plane]
end

@kernel function _julia_slice_kernel!(
    out,
    @Const(ca::Float64), @Const(cb::Float64), @Const(cc::Float64), @Const(cd::Float64),
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32), @Const(ix::Int32), @Const(iy::Int32),
    @Const(max_iter::Int32), @Const(bailout_sq::Float64)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = xmin + (Float64(col) - 1.0) * dx
    vy = ymin + (Float64(row) - 1.0) * dy

    qa = ix == Int32(1) ? vx : (iy == Int32(1) ? vy : 0.0)
    qb = ix == Int32(2) ? vx : (iy == Int32(2) ? vy : 0.0)
    qc = ix == Int32(3) ? vx : (iy == Int32(3) ? vy : 0.0)
    qd = ix == Int32(4) ? vx : (iy == Int32(4) ? vy : 0.0)

    escaped = Int32(-1)
    iter = Int32(1)
    while iter <= max_iter
        a2 = qa * qa
        b2 = qb * qb
        c2 = qc * qc
        d2 = qd * qd
        if a2 + b2 + c2 + d2 > bailout_sq
            escaped = iter
            break
        end
        two_a = 2.0 * qa
        na = a2 - b2 - c2 - d2 + ca
        nb = two_a * qb + cb
        nc = two_a * qc + cc
        nd = two_a * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
        if qa * qa + qb * qb + qc * qc + qd * qd > bailout_sq
            escaped = iter
            break
        end
        iter += Int32(1)
    end
    @inbounds out[idx] = escaped
end

"""
    generate_slice_cpu(plane::Symbol, c::Quaternion, width::Int, height::Int, xrange, yrange, max_iter::Int; bailout_sq::Float64=4.0) -> Matrix{Int}

Generate a 2D escape-time slice of the 4D quaternion Julia set on CPU using multithreading.
Returns a `Matrix{Int}` of size `(width, height)` indexed as `[col, row]` (Makie heatmap convention).
"""
function generate_slice_cpu(
    plane::Symbol, c::Quaternion, width::Int, height::Int,
    xrange::Tuple{Real,Real}, yrange::Tuple{Real,Real}, max_iter::Int;
    bailout_sq::Float64=4.0
)::Matrix{Int}
    ix, iy = plane_axes(plane)
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    xmin, xmax = Float64(xrange[1]), Float64(xrange[2])
    ymin, ymax = Float64(yrange[1]), Float64(yrange[2])
    dx = width > 1 ? (xmax - xmin) / (width - 1) : 0.0
    dy = height > 1 ? (ymax - ymin) / (height - 1) : 0.0

    out = Matrix{Int}(undef, width, height)
    Threads.@threads for row in 1:height
        vy = ymin + (row - 1) * dy
        @inbounds for col in 1:width
            vx = xmin + (col - 1) * dx
            qa = ix == 1 ? vx : (iy == 1 ? vy : 0.0)
            qb = ix == 2 ? vx : (iy == 2 ? vy : 0.0)
            qc = ix == 3 ? vx : (iy == 3 ? vy : 0.0)
            qd = ix == 4 ? vx : (iy == 4 ? vy : 0.0)
            out[col, row] = _julia_iter_components(qa, qb, qc, qd, ca, cb, cc, cd, max_iter, bailout_sq)
        end
    end
    return out
end

"""
    generate_slice_gpu(plane::Symbol, c::Quaternion, width::Int, height::Int, xrange, yrange, max_iter::Int; bailout_sq::Float64=4.0) -> Matrix{Int}

Generate a 2D escape-time slice of the 4D quaternion Julia set on NVIDIA GPU via CUDA + KernelAbstractions.
Falls back to CPU if CUDA is unavailable.
"""
function generate_slice_gpu(
    plane::Symbol, c::Quaternion, width::Int, height::Int,
    xrange::Tuple{Real,Real}, yrange::Tuple{Real,Real}, max_iter::Int;
    bailout_sq::Float64=4.0
)::Matrix{Int}
    if !CUDA.functional()
        return generate_slice_cpu(plane, c, width, height, xrange, yrange, max_iter; bailout_sq=bailout_sq)
    end
    ix, iy = plane_axes(plane)
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    xmin, xmax = Float64(xrange[1]), Float64(xrange[2])
    ymin, ymax = Float64(yrange[1]), Float64(yrange[2])
    dx = width > 1 ? (xmax - xmin) / (width - 1) : 0.0
    dy = height > 1 ? (ymax - ymin) / (height - 1) : 0.0

    n = width * height
    backend = CUDA.CUDABackend()
    d_out = CUDA.zeros(Int32, n)
    kernel = _julia_slice_kernel!(backend, 256)
    kernel(
        d_out, ca, cb, cc, cd, xmin, ymin, dx, dy,
        Int32(width), Int32(ix), Int32(iy), Int32(max_iter), bailout_sq;
        ndrange=n
    )
    KernelAbstractions.synchronize(backend)
    host = Array(d_out)
    CUDA.unsafe_free!(d_out)
    return Int.(reshape(host, width, height))
end

"""
    generate_slice(plane::Symbol, c::Quaternion, width::Int, height::Int, xrange, yrange, max_iter::Int; use_gpu::Bool=CUDA.functional(), bailout_sq::Float64=4.0) -> Matrix{Int}

Generate a 2D slice of the 4D quaternion Julia set, using GPU hardware acceleration when available.
"""
function generate_slice(
    plane::Symbol, c::Quaternion, width::Int, height::Int,
    xrange::Tuple{Real,Real}, yrange::Tuple{Real,Real}, max_iter::Int;
    use_gpu::Bool=CUDA.functional(), bailout_sq::Float64=4.0
)::Matrix{Int}
    if use_gpu && CUDA.functional()
        return generate_slice_gpu(plane, c, width, height, xrange, yrange, max_iter; bailout_sq=bailout_sq)
    else
        return generate_slice_cpu(plane, c, width, height, xrange, yrange, max_iter; bailout_sq=bailout_sq)
    end
end
