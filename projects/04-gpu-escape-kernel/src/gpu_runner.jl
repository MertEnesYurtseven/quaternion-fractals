using Quaternionic: Quaternion
using CUDA
using KernelAbstractions

"""
    default_backend()

Return `CUDA.CUDABackend()` when an NVIDIA GPU is available, otherwise `KernelAbstractions.CPU()`.
"""
function default_backend()
    return CUDA.functional() ? CUDA.CUDABackend() : KernelAbstractions.CPU()
end

"""
    GPURenderContext

Pre-allocated reusable device/host buffers for zero-leak real-time GPU rendering.
"""
mutable struct GPURenderContext
    width::Int
    height::Int
    backend::Any
    d_out::Any
    h_out::Matrix{Int32}
end

function GPURenderContext(width::Int, height::Int; backend=default_backend())
    n = width * height
    d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, n) : zeros(Int32, n)
    h_out = Matrix{Int32}(undef, width, height)
    return GPURenderContext(width, height, backend, d_out, h_out)
end

function free_context!(ctx::GPURenderContext)
    if ctx.backend isa CUDA.CUDABackend && ctx.d_out isa CuArray
        CUDA.unsafe_free!(ctx.d_out)
        ctx.d_out = nothing
    end
    return nothing
end

"""
    render_into!(ctx::GPURenderContext, c::Quaternion, max_iter::Int; xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), T=Float32) -> Matrix{Int32}

Render into a pre-allocated `GPURenderContext` with minimal host-device transfer overhead.
"""
function render_into!(
    ctx::GPURenderContext,
    c::Quaternion,
    max_iter::Int;
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    T::Type{F}=Float32
)::Matrix{Int32} where {F<:AbstractFloat}
    w, h = ctx.width, ctx.height
    n = w * h
    xmin, xmax = T(xrange[1]), T(xrange[2])
    ymin, ymax = T(yrange[1]), T(yrange[2])
    dx = w > 1 ? (xmax - xmin) / T(w - 1) : zero(T)
    dy = h > 1 ? (ymax - ymin) / T(h - 1) : zero(T)

    kernel = escape_time!(ctx.backend, 256)
    kernel(
        ctx.d_out,
        T(c[1]), T(c[2]), T(c[3]), T(c[4]),
        xmin, ymin, dx, dy,
        Int32(w), Int32(max_iter);
        ndrange=n
    )
    KernelAbstractions.synchronize(ctx.backend)
    copyto!(vec(ctx.h_out), ctx.d_out)
    return ctx.h_out
end

"""
    render_gpu(c::Quaternion, width::Int, height::Int, max_iter::Int, backend=default_backend(); xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), T=Float64, max_tile_pixels=8_388_608) -> Matrix{Int}

Render a `(width, height)` quaternion Julia set escape-time matrix on `backend`
(`CUDA.CUDABackend()` or `KernelAbstractions.CPU()`). Automatically tiles if the image
exceeds `max_tile_pixels` to prevent CUDA OOM, and frees device buffers immediately.
"""
function render_gpu(
    c::Quaternion,
    width::Int,
    height::Int,
    max_iter::Int,
    backend=default_backend();
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    T::Type{F}=Float64,
    max_tile_pixels::Int=8_388_608
)::Matrix{Int} where {F<:AbstractFloat}
    if backend isa CUDA.CUDABackend && !CUDA.functional()
        backend = KernelAbstractions.CPU()
    end

    xmin, xmax = T(xrange[1]), T(xrange[2])
    ymin, ymax = T(yrange[1]), T(yrange[2])
    dx = width > 1 ? (xmax - xmin) / T(width - 1) : zero(T)
    dy = height > 1 ? (ymax - ymin) / T(height - 1) : zero(T)

    total_pixels = width * height
    if total_pixels <= max_tile_pixels
        d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, total_pixels) : zeros(Int32, total_pixels)
        try
            kernel = escape_time!(backend, 256)
            kernel(
                d_out,
                T(c[1]), T(c[2]), T(c[3]), T(c[4]),
                xmin, ymin, dx, dy,
                Int32(width), Int32(max_iter);
                ndrange=total_pixels
            )
            KernelAbstractions.synchronize(backend)
            host = Array(d_out)
            return Int.(reshape(host, width, height))
        finally
            if backend isa CUDA.CUDABackend
                CUDA.unsafe_free!(d_out)
            end
        end
    else
        # Tiled rendering for very large images (e.g. 4K/8K+)
        rows_per_tile = max(1, max_tile_pixels ÷ width)
        result = Matrix{Int}(undef, width, height)
        tile_buf_len = width * rows_per_tile
        d_tile = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, tile_buf_len) : zeros(Int32, tile_buf_len)
        kernel = escape_time_tile!(backend, 256)
        try
            row_start = 1
            while row_start <= height
                row_end = min(height, row_start + rows_per_tile - 1)
                n_rows = row_end - row_start + 1
                n_pix = width * n_rows
                kernel(
                    d_tile, Int32(row_start - 1),
                    T(c[1]), T(c[2]), T(c[3]), T(c[4]),
                    xmin, ymin, dx, dy,
                    Int32(width), Int32(max_iter);
                    ndrange=n_pix
                )
                KernelAbstractions.synchronize(backend)
                host_tile = Array(@view d_tile[1:n_pix])
                result[:, row_start:row_end] .= Int.(reshape(host_tile, width, n_rows))
                row_start = row_end + 1
            end
        finally
            if backend isa CUDA.CUDABackend
                CUDA.unsafe_free!(d_tile)
            end
        end
        return result
    end
end

"""
    render_cpu(c::Quaternion, width::Int, height::Int, max_iter::Int; xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), T=Float64) -> Matrix{Int}

Straightforward single-threaded nested-loop CPU reference implementation for benchmarking
and exact parity verification against GPU kernels.
"""
function render_cpu(
    c::Quaternion,
    width::Int,
    height::Int,
    max_iter::Int;
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    T::Type{F}=Float64
)::Matrix{Int} where {F<:AbstractFloat}
    xmin, xmax = T(xrange[1]), T(xrange[2])
    ymin, ymax = T(yrange[1]), T(yrange[2])
    dx = width > 1 ? (xmax - xmin) / T(width - 1) : zero(T)
    dy = height > 1 ? (ymax - ymin) / T(height - 1) : zero(T)
    cq = to_gpu_quat(c, T)
    bailout = T(4.0)

    out = Matrix{Int}(undef, width, height)
    @inbounds for row in 1:height
        vy = ymin + T(row - 1) * dy
        for col in 1:width
            vx = xmin + T(col - 1) * dx
            q = GPUQuaternion{T}(vx, vy, zero(T), zero(T))
            escaped = -1
            for iter in 1:max_iter
                if gpu_abs2(q) > bailout
                    escaped = iter
                    break
                end
                q = gpu_add(gpu_square(q), cq)
                if gpu_abs2(q) > bailout
                    escaped = iter
                    break
                end
            end
            out[col, row] = escaped
        end
    end
    return out
end
