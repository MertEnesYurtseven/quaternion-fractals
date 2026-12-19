using Quaternionic: Quaternion
using CUDA
using KernelAbstractions

const _PLANE_MAP = Dict{Symbol,Tuple{Int,Int}}(
    :xy => (1, 2),
    :xz => (1, 3),
    :xw => (1, 4),
    :yz => (2, 3),
    :yw => (2, 4),
    :zw => (3, 4),
)

@kernel function _binary_julia_kernel!(
    mask_out,
    @Const(ca::Float64), @Const(cb::Float64), @Const(cc::Float64), @Const(cd::Float64),
    @Const(f1::Float64), @Const(f2::Float64), @Const(f3::Float64), @Const(f4::Float64),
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

    qa = ix == Int32(1) ? vx : (iy == Int32(1) ? vy : f1)
    qb = ix == Int32(2) ? vx : (iy == Int32(2) ? vy : f2)
    qc = ix == Int32(3) ? vx : (iy == Int32(3) ? vy : f3)
    qd = ix == Int32(4) ? vx : (iy == Int32(4) ? vy : f4)

    inside = true
    iter = Int32(1)
    while iter <= max_iter
        a2 = qa * qa
        b2 = qb * qb
        c2 = qc * qc
        d2 = qd * qd
        if a2 + b2 + c2 + d2 > bailout_sq
            inside = false
            break
        end
        two_a = 2.0 * qa
        na = a2 - b2 - c2 - d2 + ca
        nb = two_a * qb + cb
        nc = two_a * qc + cc
        nd = two_a * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
        if qa * qa + qb * qb + qc * qc + qd * qd > bailout_sq
            inside = false
            break
        end
        iter += Int32(1)
    end
    @inbounds mask_out[idx] = inside
end

"""
    binary_mask(c::Quaternion, grid_size::Int=256, xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), plane::Symbol=:xy, max_iter::Int=100; use_gpu=CUDA.functional(), match_imag=false) -> Matrix{Bool}

Generate a binary mask of the quaternion Julia set slice: `true` for points that do not
escape within `max_iter` iterations (`abs2(q) <= 4.0`), `false` otherwise.
Uses GPU hardware acceleration via CUDA + KernelAbstractions when available.
"""
function binary_mask(
    c::Quaternion,
    grid_size::Int=256,
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    plane::Symbol=:xy,
    max_iter::Int=100;
    use_gpu::Bool=CUDA.functional(),
    match_imag::Bool=false,
    bailout_sq::Float64=4.0
)::Matrix{Bool}
    haskey(_PLANE_MAP, plane) || throw(ArgumentError("Unsupported plane :$plane"))
    ix, iy = _PLANE_MAP[plane]
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    f1 = 0.0
    f2 = match_imag ? cb : 0.0
    f3 = match_imag ? cc : 0.0
    f4 = match_imag ? cd : 0.0

    xmin, xmax = Float64(xrange[1]), Float64(xrange[2])
    ymin, ymax = Float64(yrange[1]), Float64(yrange[2])
    dx = grid_size > 1 ? (xmax - xmin) / (grid_size - 1) : 0.0
    dy = grid_size > 1 ? (ymax - ymin) / (grid_size - 1) : 0.0

    if use_gpu && CUDA.functional()
        n = grid_size * grid_size
        backend = CUDA.CUDABackend()
        d_mask = CUDA.zeros(Bool, n)
        kernel = _binary_julia_kernel!(backend, 256)
        kernel(
            d_mask, ca, cb, cc, cd, f1, f2, f3, f4,
            xmin, ymin, dx, dy, Int32(grid_size), Int32(ix), Int32(iy),
            Int32(max_iter), bailout_sq;
            ndrange=n
        )
        KernelAbstractions.synchronize(backend)
        host = Array(d_mask)
        CUDA.unsafe_free!(d_mask)
        return reshape(host, grid_size, grid_size)
    end

    mask = Matrix{Bool}(undef, grid_size, grid_size)
    Threads.@threads for row in 1:grid_size
        vy = ymin + (row - 1) * dy
        @inbounds for col in 1:grid_size
            vx = xmin + (col - 1) * dx
            qa = ix == 1 ? vx : (iy == 1 ? vy : f1)
            qb = ix == 2 ? vx : (iy == 2 ? vy : f2)
            qc = ix == 3 ? vx : (iy == 3 ? vy : f3)
            qd = ix == 4 ? vx : (iy == 4 ? vy : f4)
            inside = true
            for _ in 1:max_iter
                a2 = qa * qa; b2 = qb * qb; c2 = qc * qc; d2 = qd * qd
                if a2 + b2 + c2 + d2 > bailout_sq
                    inside = false
                    break
                end
                two_a = 2.0 * qa
                na = a2 - b2 - c2 - d2 + ca
                nb = two_a * qb + cb
                nc = two_a * qc + cc
                nd = two_a * qd + cd
                qa, qb, qc, qd = na, nb, nc, nd
                if qa * qa + qb * qb + qc * qc + qd * qd > bailout_sq
                    inside = false
                    break
                end
            end
            mask[col, row] = inside
        end
    end
    return mask
end
