using Quaternionic: Quaternion
using CUDA
using KernelAbstractions

@kernel function _lyapunov_grid_kernel!(
    out,
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32),
    @Const(fix1::Float64), @Const(fix2::Float64), @Const(fix3::Float64), @Const(fix4::Float64),
    @Const(n_iter::Int32), @Const(n_transient::Int32),
    @Const(is_param_mode::Bool),
    @Const(clamp_min::Float64), @Const(clamp_max::Float64)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = xmin + Float64(col - Int32(1)) * dx
    vy = ymin + Float64(row - Int32(1)) * dy

    if is_param_mode
        qa, qb, qc, qd = fix1, fix2, fix3, fix4
        ca, cb, cc, cd = vx, vy, 0.0, 0.0
    else
        qa, qb, qc, qd = vx, vy, 0.0, 0.0
        ca, cb, cc, cd = fix1, fix2, fix3, fix4
    end

    bailout_sq = 1e12
    escaped_early = false
    early_val = clamp_max

    k = Int32(1)
    while k <= n_transient
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if r2 > bailout_sq
            escaped_early = true
            # Smooth positive rate for escaping parameter points
            early_val = clamp(log(2.0 * sqrt(r2)) / Float64(k + Int32(1)) + 0.5, 0.1, clamp_max)
            break
        end
        two_a = 2.0 * qa
        na = qa*qa - qb*qb - qc*qc - qd*qd + ca
        nb = two_a * qb + cb
        nc = two_a * qc + cc
        nd = two_a * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
        k += Int32(1)
    end

    if escaped_early
        @inbounds out[idx] = early_val
    else
        v1, v2, v3, v4 = 0.936585811581694, 0.2809757434745082, 0.1873171623163388, 0.0936585811581694
        sum_log = 0.0
        cnt = Int32(0)
        superstable = false
        j = Int32(1)
        while j <= n_iter
            r2 = qa*qa + qb*qb + qc*qc + qd*qd
            if r2 > bailout_sq
                if cnt == Int32(0)
                    sum_log = log(2.0)
                    cnt = Int32(1)
                end
                break
            end
            a2 = 2.0 * qa; b2 = 2.0 * qb; c2 = 2.0 * qc; d2 = 2.0 * qd
            u1 = a2 * v1 - b2 * v2 - c2 * v3 - d2 * v4
            u2 = b2 * v1 + a2 * v2
            u3 = c2 * v1 + a2 * v3
            u4 = d2 * v1 + a2 * v4
            un = sqrt(u1*u1 + u2*u2 + u3*u3 + u4*u4)
            if un <= 1e-300
                superstable = true
                break
            end
            sum_log += log(un)
            cnt += Int32(1)
            inv_un = 1.0 / un
            v1 = u1 * inv_un; v2 = u2 * inv_un; v3 = u3 * inv_un; v4 = u4 * inv_un

            na = qa*qa - qb*qb - qc*qc - qd*qd + ca
            nb = a2 * qb + cb
            nc = a2 * qc + cc
            nd = a2 * qd + cd
            qa, qb, qc, qd = na, nb, nc, nd
            j += Int32(1)
        end

        if superstable
            @inbounds out[idx] = clamp_min
        elseif cnt > Int32(0)
            λ = sum_log / Float64(cnt)
            @inbounds out[idx] = clamp(λ, clamp_min, clamp_max)
        else
            @inbounds out[idx] = clamp_max
        end
    end
end

"""
    lyapunov_field(c_range_x, c_range_y, q0::Quaternion, n_iter::Int=1000, n_transient::Int=200, grid_size::Int=length(c_range_x); mode::Symbol=:parameter, use_gpu::Bool=CUDA.functional(), clamp_range=(-4.0, 4.0)) -> Matrix{Float64}

Compute a 2D Lyapunov exponent grid over `(c_range_x, c_range_y)`:
- `mode = :parameter` (default): sweeps `c = x + y*i` with fixed starting point `q0` (Mandelbrot Lyapunov map).
- `mode = :julia`: sweeps starting point `q0 = x + y*i` with fixed parameter `c = q0` argument (Julia Lyapunov map).
Uses NVIDIA GPU acceleration via CUDA + KernelAbstractions when available, with automatic multithreaded CPU fallback.
"""
function lyapunov_field(
    c_range_x::AbstractVector{<:Real},
    c_range_y::AbstractVector{<:Real},
    q0::Quaternion,
    n_iter::Int=1000,
    n_transient::Int=200,
    grid_size::Int=length(c_range_x);
    mode::Symbol=:parameter,
    use_gpu::Bool=CUDA.functional(),
    clamp_range::Tuple{Float64,Float64}=(-4.0, 4.0)
)::Matrix{Float64}
    w = grid_size
    h = grid_size
    xmin, xmax = Float64(first(c_range_x)), Float64(last(c_range_x))
    ymin, ymax = Float64(first(c_range_y)), Float64(last(c_range_y))
    dx = w > 1 ? (xmax - xmin) / (w - 1) : 0.0
    dy = h > 1 ? (ymax - ymin) / (h - 1) : 0.0
    is_param = (mode == :parameter)
    f1, f2, f3, f4 = Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4])

    if use_gpu && CUDA.functional()
        n = w * h
        backend = CUDA.CUDABackend()
        d_out = CUDA.zeros(Float64, n)
        try
            kernel = _lyapunov_grid_kernel!(backend, 256)
            kernel(
                d_out, xmin, ymin, dx, dy, Int32(w),
                f1, f2, f3, f4, Int32(n_iter), Int32(n_transient),
                is_param, clamp_range[1], clamp_range[2];
                ndrange=n
            )
            KernelAbstractions.synchronize(backend)
            host = Array(d_out)
            return reshape(host, w, h)
        finally
            CUDA.unsafe_free!(d_out)
        end
    end

    out = Matrix{Float64}(undef, w, h)
    Threads.@threads for row in 1:h
        vy = ymin + (row - 1) * dy
        @inbounds for col in 1:w
            vx = xmin + (col - 1) * dx
            λ = if is_param
                lyapunov_at(Quaternion(vx, vy, 0.0, 0.0), q0, n_iter, n_transient)
            else
                lyapunov_at(q0, Quaternion(vx, vy, 0.0, 0.0), n_iter, n_transient)
            end
            out[col, row] = isfinite(λ) ? clamp(λ, clamp_range[1], clamp_range[2]) : (λ < 0 ? clamp_range[1] : clamp_range[2])
        end
    end
    return out
end
