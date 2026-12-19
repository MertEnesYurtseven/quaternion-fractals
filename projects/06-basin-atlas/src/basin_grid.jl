using Quaternionic: Quaternion
using CUDA
using KernelAbstractions

const _BASIN_PLANES = Dict{Symbol,Tuple{Int,Int}}(
    :xy => (1, 2),
    :xz => (1, 3),
    :xw => (1, 4),
    :yz => (2, 3),
    :yw => (2, 4),
    :zw => (3, 4),
)

@kernel function _cubic_basin_kernel!(
    out,
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32), @Const(ix::Int32), @Const(iy::Int32),
    @Const(max_iter::Int32), @Const(tol2::Float64),
    @Const(omega::Float64), @Const(target::Float64),
    @Const(r1a::Float64), @Const(r2a::Float64), @Const(r2b::Float64)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = xmin + Float64(col - Int32(1)) * dx
    vy = ymin + Float64(row - Int32(1)) * dy

    qa = ix == Int32(1) ? vx : (iy == Int32(1) ? vy : 0.0)
    qb = ix == Int32(2) ? vx : (iy == Int32(2) ? vy : 0.0)
    qc = ix == Int32(3) ? vx : (iy == Int32(3) ? vy : 0.0)
    qd = ix == Int32(4) ? vx : (iy == Int32(4) ? vy : 0.0)

    basin = Int32(0)
    if qa*qa + qb*qb + qc*qc + qd*qd >= 1e-18
        one_m_om = 1.0 - omega
        om_tgt = omega * target
        iter = Int32(1)
        while iter <= max_iter
            # Check convergence to 3 complex cube roots (or S^2 sphere for j,k != 0)
            d1 = (qa - r1a)^2 + qb*qb + qc*qc + qd*qd
            d2 = (qa - r2a)^2 + (qb - r2b)^2 + qc*qc + qd*qd
            d3 = (qa - r2a)^2 + (qb + r2b)^2 + qc*qc + qd*qd
            if d1 <= tol2
                basin = Int32(1); break
            elseif d2 <= tol2
                basin = Int32(2); break
            elseif d3 <= tol2
                basin = Int32(3); break
            end

            # q^2 = (a^2 - b^2 - c^2 - d^2, 2ab, 2ac, 2ad)
            s2a = qa*qa - qb*qb - qc*qc - qd*qd
            s2b = 2.0 * qa * qb
            s2c = 2.0 * qa * qc
            s2d = 2.0 * qa * qd
            n2 = s2a*s2a + s2b*s2b + s2c*s2c + s2d*s2d
            if n2 < 1e-24 || !isfinite(n2)
                basin = Int32(0); break
            end
            inv_n2 = om_tgt / n2
            # conj(q^2) / |q^2|^2
            qa = one_m_om * qa + s2a * inv_n2
            qb = one_m_om * qb - s2b * inv_n2
            qc = one_m_om * qc - s2c * inv_n2
            qd = one_m_om * qd - s2d * inv_n2
            if !isfinite(qa*qa + qb*qb + qc*qc + qd*qd)
                basin = Int32(0); break
            end
            iter += Int32(1)
        end
    end
    @inbounds out[idx] = basin
end

function _run_basin_grid(
    xmin::Real, xmax::Real, ymin::Real, ymax::Real,
    grid_size::Int, plane::Symbol, max_iter::Int, tol::Float64;
    omega::Float64,
    eps_pert::Float64=0.0,
    use_gpu::Bool=CUDA.functional()
)::Matrix{Int}
    haskey(_BASIN_PLANES, plane) || throw(ArgumentError("Invalid plane :$plane"))
    ix, iy = _BASIN_PLANES[plane]
    x0, x1 = Float64(xmin), Float64(xmax)
    y0, y1 = Float64(ymin), Float64(ymax)
    dx = grid_size > 1 ? (x1 - x0) / (grid_size - 1) : 0.0
    dy = grid_size > 1 ? (y1 - y0) / (grid_size - 1) : 0.0

    scale = cbrt(1.0 - eps_pert)
    r1a = scale
    r2a = -0.5 * scale
    r2b = (sqrt(3.0) / 2.0) * scale

    if use_gpu && CUDA.functional()
        n = grid_size * grid_size
        backend = CUDA.CUDABackend()
        d_out = CUDA.zeros(Int32, n)
        try
            kernel = _cubic_basin_kernel!(backend, 256)
            kernel(
                d_out, x0, y0, dx, dy, Int32(grid_size), Int32(ix), Int32(iy),
                Int32(max_iter), tol * tol, omega, 1.0 - eps_pert, r1a, r2a, r2b;
                ndrange=n
            )
            KernelAbstractions.synchronize(backend)
            host = Array(d_out)
            return Int.(reshape(host, grid_size, grid_size))
        finally
            CUDA.unsafe_free!(d_out)
        end
    end

    out = Matrix{Int}(undef, grid_size, grid_size)
    Threads.@threads for row in 1:grid_size
        vy = y0 + (row - 1) * dy
        @inbounds for col in 1:grid_size
            vx = x0 + (col - 1) * dx
            qa = ix == 1 ? vx : (iy == 1 ? vy : 0.0)
            qb = ix == 2 ? vx : (iy == 2 ? vy : 0.0)
            qc = ix == 3 ? vx : (iy == 3 ? vy : 0.0)
            qd = ix == 4 ? vx : (iy == 4 ? vy : 0.0)
            out[col, row] = iterate_to_basin(Quaternion(qa, qb, qc, qd), max_iter, tol; omega=omega, eps_pert=eps_pert)
        end
    end
    return out
end

"""
    basin_field(xmin, xmax, ymin, ymax, grid_size=512, plane=:xy, max_iter=100, tol=1e-4; omega=0.18, eps_pert=0.0, use_gpu=CUDA.functional()) -> Matrix{Int}

Compute a 2D basin of attraction atlas for the relaxed cubic map on GPU (with CPU fallback).
"""
function basin_field(
    xmin::Real, xmax::Real, ymin::Real, ymax::Real,
    grid_size::Int=512, plane::Symbol=:xy, max_iter::Int=100, tol::Float64=1e-4;
    omega::Float64=0.18, eps_pert::Float64=0.0, use_gpu::Bool=CUDA.functional()
)::Matrix{Int}
    return _run_basin_grid(xmin, xmax, ymin, ymax, grid_size, plane, max_iter, tol;
        omega=omega, eps_pert=eps_pert, use_gpu=use_gpu)
end

function basin_field(
    xrange::Tuple{Real,Real}, yrange::Tuple{Real,Real},
    grid_size::Int=512, plane::Symbol=:xy, max_iter::Int=100, tol::Float64=1e-4; kwargs...
)::Matrix{Int}
    return basin_field(xrange[1], xrange[2], yrange[1], yrange[2], grid_size, plane, max_iter, tol; kwargs...)
end

"""
    newton_basin_field(xmin, xmax, ymin, ymax, grid_size=512, plane=:xy, max_iter=100, tol=1e-4; eps_pert=0.0, use_gpu=CUDA.functional()) -> Matrix{Int}

Compute a 2D Newton fractal basin atlas for `q^3 - (1 - eps_pert) = 0` on GPU (with CPU fallback).
"""
function newton_basin_field(
    xmin::Real, xmax::Real, ymin::Real, ymax::Real,
    grid_size::Int=512, plane::Symbol=:xy, max_iter::Int=100, tol::Float64=1e-4;
    eps_pert::Float64=0.0, use_gpu::Bool=CUDA.functional()
)::Matrix{Int}
    return _run_basin_grid(xmin, xmax, ymin, ymax, grid_size, plane, max_iter, tol;
        omega=1.0 / 3.0, eps_pert=eps_pert, use_gpu=use_gpu)
end
