using Quaternionic: Quaternion

"""
    GPUQuaternion{T<:Real}

Plain-old-data (isbits) quaternion struct compatible with CUDA and KernelAbstractions GPU kernels.
Represents `q = a + b*i + c*j + d*k`.
"""
struct GPUQuaternion{T<:Real}
    a::T
    b::T
    c::T
    d::T
end

@inline gpu_qzero(::Type{T}=Float64) where {T<:Real} = GPUQuaternion{T}(zero(T), zero(T), zero(T), zero(T))
@inline gpu_qone(::Type{T}=Float64) where {T<:Real} = GPUQuaternion{T}(one(T), zero(T), zero(T), zero(T))

@inline function to_gpu_quat(q::Quaternion, ::Type{T}=Float64)::GPUQuaternion{T} where {T<:Real}
    return GPUQuaternion{T}(T(q[1]), T(q[2]), T(q[3]), T(q[4]))
end

@inline function gpu_add(q1::GPUQuaternion{T}, q2::GPUQuaternion{T})::GPUQuaternion{T} where {T<:Real}
    return GPUQuaternion{T}(q1.a + q2.a, q1.b + q2.b, q1.c + q2.c, q1.d + q2.d)
end

@inline function gpu_mul(q1::GPUQuaternion{T}, q2::GPUQuaternion{T})::GPUQuaternion{T} where {T<:Real}
    return GPUQuaternion{T}(
        q1.a * q2.a - q1.b * q2.b - q1.c * q2.c - q1.d * q2.d,
        q1.a * q2.b + q1.b * q2.a + q1.c * q2.d - q1.d * q2.c,
        q1.a * q2.c - q1.b * q2.d + q1.c * q2.a + q1.d * q2.b,
        q1.a * q2.d + q1.b * q2.c - q1.c * q2.b + q1.d * q2.a,
    )
end

@inline function gpu_square(q::GPUQuaternion{T})::GPUQuaternion{T} where {T<:Real}
    two_a = (q.a + q.a)
    return GPUQuaternion{T}(
        q.a * q.a - q.b * q.b - q.c * q.c - q.d * q.d,
        two_a * q.b,
        two_a * q.c,
        two_a * q.d,
    )
end

@inline function gpu_abs2(q::GPUQuaternion{T})::T where {T<:Real}
    return q.a * q.a + q.b * q.b + q.c * q.c + q.d * q.d
end
