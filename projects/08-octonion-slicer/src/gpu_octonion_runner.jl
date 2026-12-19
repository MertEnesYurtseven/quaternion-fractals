using Octonions
using StaticArrays
using CUDA
using KernelAbstractions

# Scheme integer codes for GPU kernel dispatch (zero dynamic dispatch)
const _OCT_SCHEME_ID = Dict{Symbol,Int32}(
    :standard    => Int32(1),
    :cubic       => Int32(2),
    :power       => Int32(3),
    :mixed_left  => Int32(4),
    :mixed_right => Int32(5),
    :noncomm_sq  => Int32(6),
    :assoc_left  => Int32(7),
    :assoc_right => Int32(8),
)

@kernel function _octonion_slice_kernel!(
    out,
    @Const(cq::GPUOctonion{T}),
    @Const(dq::GPUOctonion{T}),
    @Const(kq::GPUOctonion{T}),
    @Const(f0::T), @Const(f1::T), @Const(f2::T), @Const(f3::T),
    @Const(f4::T), @Const(f5::T), @Const(f6::T), @Const(f7::T),
    @Const(xmin::T), @Const(ymin::T), @Const(dx::T), @Const(dy::T),
    @Const(width::Int32), @Const(dim_x::Int32), @Const(dim_y::Int32),
    @Const(max_iter::Int32), @Const(scheme_id::Int32), @Const(power::Int32)
) where {T<:AbstractFloat}
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = xmin + T(col - Int32(1)) * dx
    vy = ymin + T(row - Int32(1)) * dy

    a0 = dim_x == Int32(1) ? vx : (dim_y == Int32(1) ? vy : f0)
    a1 = dim_x == Int32(2) ? vx : (dim_y == Int32(2) ? vy : f1)
    a2 = dim_x == Int32(3) ? vx : (dim_y == Int32(3) ? vy : f2)
    a3 = dim_x == Int32(4) ? vx : (dim_y == Int32(4) ? vy : f3)
    a4 = dim_x == Int32(5) ? vx : (dim_y == Int32(5) ? vy : f4)
    a5 = dim_x == Int32(6) ? vx : (dim_y == Int32(6) ? vy : f5)
    a6 = dim_x == Int32(7) ? vx : (dim_y == Int32(7) ? vy : f6)
    a7 = dim_x == Int32(8) ? vx : (dim_y == Int32(8) ? vy : f7)

    o = GPUOctonion{T}(a0, a1, a2, a3, a4, a5, a6, a7)
    bailout = T(4.0)
    escaped = Int32(-1)
    iter = Int32(1)
    while iter <= max_iter
        if gpu_oabs2(o) > bailout
            escaped = iter
            break
        end
        if scheme_id == Int32(1)
            o = gpu_oadd(gpu_osquare(o), cq)
        elseif scheme_id == Int32(2)
            o = gpu_oadd(gpu_omul(gpu_osquare(o), o), cq)
        elseif scheme_id == Int32(3)
            o = gpu_oadd(gpu_opow(o, power), cq)
        elseif scheme_id == Int32(4)
            o = gpu_oadd(gpu_omul(gpu_omul(o, cq), o), cq)
        elseif scheme_id == Int32(5)
            o = gpu_oadd(gpu_omul(o, gpu_omul(cq, o)), cq)
        elseif scheme_id == Int32(6)
            o = gpu_oadd(gpu_omul(gpu_osquare(o), cq), cq)
        elseif scheme_id == Int32(7)
            o = gpu_oadd(gpu_omul(gpu_omul(gpu_osquare(o), cq), dq), kq)
        else
            o = gpu_oadd(gpu_omul(gpu_osquare(o), gpu_omul(cq, dq)), kq)
        end
        if gpu_oabs2(o) > bailout
            escaped = iter
            break
        end
        iter += Int32(1)
    end
    @inbounds out[idx] = escaped
end

"""
    render_octonion_gpu(c, width, height, xrange, yrange, dim_x, dim_y, fixed_values, max_iter; scheme=:standard, power=2, d=..., backend=..., T=Float64) -> Matrix{Int}

Run the KernelAbstractions octonion escape-time kernel on GPU (CUDA) or CPU backend.
"""
function render_octonion_gpu(
    c::Octonion,
    width::Int,
    height::Int,
    xrange::Tuple{Real,Real},
    yrange::Tuple{Real,Real},
    dim_x::Int,
    dim_y::Int,
    fixed_values::SVector{8,Float64},
    max_iter::Int;
    scheme::Symbol=:standard,
    power::Int=2,
    d::Octonion=Octonion(0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    k::Octonion=DEFAULT_OCT_K,
    backend=CUDA.functional() ? CUDA.CUDABackend() : KernelAbstractions.CPU(),
    T::Type{F}=Float64
)::Matrix{Int} where {F<:AbstractFloat}
    haskey(_OCT_SCHEME_ID, scheme) || throw(ArgumentError("Unknown scheme :$scheme"))
    if backend isa CUDA.CUDABackend && !CUDA.functional()
        backend = KernelAbstractions.CPU()
    end

    xmin, xmax = T(xrange[1]), T(xrange[2])
    ymin, ymax = T(yrange[1]), T(yrange[2])
    dx = width > 1 ? (xmax - xmin) / T(width - 1) : zero(T)
    dy = height > 1 ? (ymax - ymin) / T(height - 1) : zero(T)
    cq = to_gpu_octonion(c, T)
    dq = to_gpu_octonion(d, T)
    kq = to_gpu_octonion(k, T)

    n = width * height
    d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, n) : zeros(Int32, n)
    try
        kernel = _octonion_slice_kernel!(backend, 256)
        kernel(
            d_out, cq, dq, kq,
            T(fixed_values[1]), T(fixed_values[2]), T(fixed_values[3]), T(fixed_values[4]),
            T(fixed_values[5]), T(fixed_values[6]), T(fixed_values[7]), T(fixed_values[8]),
            xmin, ymin, dx, dy, Int32(width), Int32(dim_x), Int32(dim_y),
            Int32(max_iter), _OCT_SCHEME_ID[scheme], Int32(power);
            ndrange=n
        )
        KernelAbstractions.synchronize(backend)
        host = Array(d_out)
        return Int.(reshape(host, width, height))
    finally
        if backend isa CUDA.CUDABackend
            CUDA.unsafe_free!(d_out)
        end
    end
end

"""
    benchmark_octonion_gpu(c; width=1024, height=1024, max_iter=80, scheme=:assoc_left)

Compare CPU vs. CUDA GPU rendering time for octonion fractals (64 mults per product).
"""
function benchmark_octonion_gpu(
    c::Octonion;
    width::Int=1024,
    height::Int=1024,
    max_iter::Int=80,
    scheme::Symbol=:assoc_left
)
    fixed = SVector{8,Float64}(0, 0, 0, 0, 0, 0, 0, 0)
    # Warmup
    render_octonion_gpu(c, 32, 32, (-2.0, 2.0), (-2.0, 2.0), 1, 2, fixed, max_iter; scheme=scheme, backend=KernelAbstractions.CPU())
    if CUDA.functional()
        render_octonion_gpu(c, 32, 32, (-2.0, 2.0), (-2.0, 2.0), 1, 2, fixed, max_iter; scheme=scheme, backend=CUDA.CUDABackend())
    end
    t_cpu = @elapsed res_cpu = render_octonion_gpu(c, width, height, (-2.0, 2.0), (-2.0, 2.0), 1, 2, fixed, max_iter; scheme=scheme, backend=KernelAbstractions.CPU())
    t_gpu = CUDA.functional() ? (@elapsed res_gpu = render_octonion_gpu(c, width, height, (-2.0, 2.0), (-2.0, 2.0), 1, 2, fixed, max_iter; scheme=scheme, backend=CUDA.CUDABackend())) : NaN
    speedup = CUDA.functional() ? t_cpu / max(t_gpu, 1e-9) : NaN
    @info "Project 08 Octonion GPU benchmark" width height scheme t_cpu_ms=round(t_cpu*1000;digits=2) t_gpu_ms=round(t_gpu*1000;digits=2) speedup=round(speedup;digits=2)
    return (t_cpu=t_cpu, t_gpu=t_gpu, speedup=speedup)
end
