using KernelAbstractions

"""
    escape_time!(out, c_re, c_i, c_j, c_k, x_min, y_min, dx, dy, width, max_iter)

Backend-agnostic KernelAbstractions GPU/CPU kernel computing quaternion Julia set
escape times over the `(real, i)` slice plane with `j = k = 0`.
Stores 1-based escape iteration count in `out[idx]`, or `-1` if unescaped.
"""
@kernel function escape_time!(
    out,
    @Const(c_re::T), @Const(c_i::T), @Const(c_j::T), @Const(c_k::T),
    @Const(x_min::T), @Const(y_min::T),
    @Const(dx::T), @Const(dy::T),
    @Const(width::Int32), @Const(max_iter::Int32)
) where {T<:AbstractFloat}
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = x_min + T(col - Int32(1)) * dx
    vy = y_min + T(row - Int32(1)) * dy

    q = GPUQuaternion{T}(vx, vy, zero(T), zero(T))
    cq = GPUQuaternion{T}(c_re, c_i, c_j, c_k)
    bailout = T(4.0)

    escaped = Int32(-1)
    iter = Int32(1)
    while iter <= max_iter
        if gpu_abs2(q) > bailout
            escaped = iter
            break
        end
        q = gpu_add(gpu_square(q), cq)
        if gpu_abs2(q) > bailout
            escaped = iter
            break
        end
        iter += Int32(1)
    end
    @inbounds out[idx] = escaped
end

"""
    escape_time_tile!(out, row_offset, c_re, c_i, c_j, c_k, x_min, y_min, dx, dy, width, max_iter)

Tiled version of `escape_time!` for rendering huge resolutions without exceeding GPU VRAM.
"""
@kernel function escape_time_tile!(
    out,
    @Const(row_offset::Int32),
    @Const(c_re::T), @Const(c_i::T), @Const(c_j::T), @Const(c_k::T),
    @Const(x_min::T), @Const(y_min::T),
    @Const(dx::T), @Const(dy::T),
    @Const(width::Int32), @Const(max_iter::Int32)
) where {T<:AbstractFloat}
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1) + row_offset

    vx = x_min + T(col - Int32(1)) * dx
    vy = y_min + T(row - Int32(1)) * dy

    q = GPUQuaternion{T}(vx, vy, zero(T), zero(T))
    cq = GPUQuaternion{T}(c_re, c_i, c_j, c_k)
    bailout = T(4.0)

    escaped = Int32(-1)
    iter = Int32(1)
    while iter <= max_iter
        if gpu_abs2(q) > bailout
            escaped = iter
            break
        end
        q = gpu_add(gpu_square(q), cq)
        if gpu_abs2(q) > bailout
            escaped = iter
            break
        end
        iter += Int32(1)
    end
    @inbounds out[idx] = escaped
end
