using Quaternionic: Quaternion
using StaticArrays

"""
    julia_iteration(q::Quaternion, c::Quaternion, max_iter::Int; bailout_sq::Float64=4.0) -> Int

Iterate the quaternion quadratic map `q -> q^2 + c` up to `max_iter` steps.
Bails out when `abs2(q) > bailout_sq` (default 4.0, corresponding to escape radius 2).
Returns the 1-based escape iteration count, or `-1` if `max_iter` is reached without escaping.
"""
@inline function julia_iteration(q::Quaternion, c::Quaternion, max_iter::Int; bailout_sq::Float64=4.0)::Int
    qa = Float64(q[1])
    qb = Float64(q[2])
    qc = Float64(q[3])
    qd = Float64(q[4])
    ca = Float64(c[1])
    cb = Float64(c[2])
    cc = Float64(c[3])
    cd = Float64(c[4])
    return _julia_iter_components(qa, qb, qc, qd, ca, cb, cc, cd, max_iter, bailout_sq)
end

"""
    julia_iteration_sv(q::SVector{4,Float64}, c::SVector{4,Float64}, max_iter::Int; bailout_sq::Float64=4.0) -> Int

Fast `SVector{4,Float64}` variant of `julia_iteration`.
"""
@inline function julia_iteration_sv(q::SVector{4,Float64}, c::SVector{4,Float64}, max_iter::Int; bailout_sq::Float64=4.0)::Int
    return _julia_iter_components(q[1], q[2], q[3], q[4], c[1], c[2], c[3], c[4], max_iter, bailout_sq)
end

@inline function _julia_iter_components(
    qa::T, qb::T, qc::T, qd::T,
    ca::T, cb::T, cc::T, cd::T,
    max_iter::Int, bailout_sq::T
)::Int where {T<:AbstractFloat}
    @inbounds for iter in 1:max_iter
        # q^2 = (a^2 - b^2 - c^2 - d^2) + 2ab*i + 2ac*j + 2ad*k
        a2 = qa * qa
        b2 = qb * qb
        c2 = qc * qc
        d2 = qd * qd
        if a2 + b2 + c2 + d2 > bailout_sq
            return iter
        end
        two_a = T(2) * qa
        na = a2 - b2 - c2 - d2 + ca
        nb = two_a * qb + cb
        nc = two_a * qc + cc
        nd = two_a * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
        if qa * qa + qb * qb + qc * qc + qd * qd > bailout_sq
            return iter
        end
    end
    return -1
end
