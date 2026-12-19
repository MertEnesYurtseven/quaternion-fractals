using Octonions

"""
    GPUOctonion{T<:Real}

Plain-old-data (isbits) 8D octonion struct compatible with CUDA / KernelAbstractions GPU kernels.
Exact Cayley-Dickson multiplication signs match `Octonions.jl` v0.2.3 bit-for-bit.
"""
struct GPUOctonion{T<:Real}
    a0::T
    a1::T
    a2::T
    a3::T
    a4::T
    a5::T
    a6::T
    a7::T
end

@inline function to_gpu_octonion(o::Octonion, ::Type{T}=Float64)::GPUOctonion{T} where {T<:Real}
    return GPUOctonion{T}(T(o.s), T(o.v1), T(o.v2), T(o.v3), T(o.v4), T(o.v5), T(o.v6), T(o.v7))
end

@inline function gpu_oadd(x::GPUOctonion{T}, y::GPUOctonion{T})::GPUOctonion{T} where {T<:Real}
    return GPUOctonion{T}(
        x.a0 + y.a0, x.a1 + y.a1, x.a2 + y.a2, x.a3 + y.a3,
        x.a4 + y.a4, x.a5 + y.a5, x.a6 + y.a6, x.a7 + y.a7,
    )
end

@inline function gpu_oabs2(x::GPUOctonion{T})::T where {T<:Real}
    return x.a0*x.a0 + x.a1*x.a1 + x.a2*x.a2 + x.a3*x.a3 +
           x.a4*x.a4 + x.a5*x.a5 + x.a6*x.a6 + x.a7*x.a7
end

@inline function gpu_osquare(x::GPUOctonion{T})::GPUOctonion{T} where {T<:Real}
    two_a0 = x.a0 + x.a0
    return GPUOctonion{T}(
        x.a0*x.a0 - x.a1*x.a1 - x.a2*x.a2 - x.a3*x.a3 - x.a4*x.a4 - x.a5*x.a5 - x.a6*x.a6 - x.a7*x.a7,
        two_a0 * x.a1,
        two_a0 * x.a2,
        two_a0 * x.a3,
        two_a0 * x.a4,
        two_a0 * x.a5,
        two_a0 * x.a6,
        two_a0 * x.a7,
    )
end

"""
    gpu_omul(x::GPUOctonion{T}, y::GPUOctonion{T}) -> GPUOctonion{T}

Full 64-multiplication octonion product matching `Octonions.jl`'s exact Fano-plane table.
"""
@inline function gpu_omul(x::GPUOctonion{T}, y::GPUOctonion{T})::GPUOctonion{T} where {T<:Real}
    c0 = x.a0*y.a0 - x.a1*y.a1 - x.a2*y.a2 - x.a3*y.a3 - x.a4*y.a4 - x.a5*y.a5 - x.a6*y.a6 - x.a7*y.a7
    c1 = x.a0*y.a1 + x.a1*y.a0 + x.a2*y.a3 - x.a3*y.a2 - x.a4*y.a7 - x.a5*y.a6 + x.a6*y.a5 + x.a7*y.a4
    c2 = x.a0*y.a2 - x.a1*y.a3 + x.a2*y.a0 + x.a3*y.a1 + x.a4*y.a6 - x.a5*y.a7 - x.a6*y.a4 + x.a7*y.a5
    c3 = x.a0*y.a3 + x.a1*y.a2 - x.a2*y.a1 + x.a3*y.a0 - x.a4*y.a5 + x.a5*y.a4 - x.a6*y.a7 + x.a7*y.a6
    c4 = x.a0*y.a4 + x.a1*y.a7 - x.a2*y.a6 + x.a3*y.a5 + x.a4*y.a0 - x.a5*y.a3 + x.a6*y.a2 - x.a7*y.a1
    c5 = x.a0*y.a5 + x.a1*y.a6 + x.a2*y.a7 - x.a3*y.a4 + x.a4*y.a3 + x.a5*y.a0 - x.a6*y.a1 - x.a7*y.a2
    c6 = x.a0*y.a6 - x.a1*y.a5 + x.a2*y.a4 + x.a3*y.a7 - x.a4*y.a2 + x.a5*y.a1 + x.a6*y.a0 - x.a7*y.a3
    c7 = x.a0*y.a7 - x.a1*y.a4 - x.a2*y.a5 - x.a3*y.a6 + x.a4*y.a1 + x.a5*y.a2 + x.a6*y.a3 + x.a7*y.a0
    return GPUOctonion{T}(c0, c1, c2, c3, c4, c5, c6, c7)
end

@inline function gpu_opow(o::GPUOctonion{T}, p::Int32)::GPUOctonion{T} where {T<:Real}
    if p == Int32(2)
        return gpu_osquare(o)
    elseif p == Int32(3)
        return gpu_omul(gpu_osquare(o), o)
    end
    res = GPUOctonion{T}(one(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
    base = o
    k = p
    while k > Int32(0)
        if (k & Int32(1)) == Int32(1)
            res = gpu_omul(res, base)
        end
        k = k >> Int32(1)
        if k > Int32(0)
            base = gpu_osquare(base)
        end
    end
    return res
end
