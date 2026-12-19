using Quaternionic: Quaternion
using StaticArrays
using LinearAlgebra

"""
    quat_mul_components(a1, b1, c1, d1, a2, b2, c2, d2) -> NTuple{4,T}

Pure component-wise quaternion multiplication (non-commutative Hamilton product).
"""
@inline function quat_mul_components(a1::T, b1::T, c1::T, d1::T, a2::T, b2::T, c2::T, d2::T) where {T}
    return (
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    )
end

"""
    quat_diff_step(q::Quaternion{T}, dq::Quaternion{T}) -> Quaternion{T}

Exact non-commutative quaternion chain rule for `f(q) = q^2`:
`Df[q](dq) = q * dq + dq * q`.
"""
@inline function quat_diff_step(q::Quaternion, dq::Quaternion)
    return q * dq + dq * q
end

"""
    jacobian_hand(q0::Quaternion, c::Quaternion, n_steps::Int) -> Tuple{Quaternion{Float64}, SMatrix{4,4,Float64,16}}

Iterate `q -> q^2 + c` for `n_steps` and simultaneously propagate the exact 4×4 Jacobian
using the non-commutative quaternion chain rule `dq_m = q * dq_m + dq_m * q` applied to
each of the 4 basis directions `{1, i, j, k}`.
"""
function jacobian_hand(q0::Quaternion, c::Quaternion, n_steps::Int)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    cq = Quaternion(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))

    dq1 = Quaternion(1.0, 0.0, 0.0, 0.0)
    dq2 = Quaternion(0.0, 1.0, 0.0, 0.0)
    dq3 = Quaternion(0.0, 0.0, 1.0, 0.0)
    dq4 = Quaternion(0.0, 0.0, 0.0, 1.0)

    for _ in 1:n_steps
        dq1 = q * dq1 + dq1 * q
        dq2 = q * dq2 + dq2 * q
        dq3 = q * dq3 + dq3 * q
        dq4 = q * dq4 + dq4 * q
        q = q * q + cq
    end

    J = SMatrix{4,4,Float64,16}(
        dq1[1], dq1[2], dq1[3], dq1[4],
        dq2[1], dq2[2], dq2[3], dq2[4],
        dq3[1], dq3[2], dq3[3], dq3[4],
        dq4[1], dq4[2], dq4[3], dq4[4],
    )
    return q, J
end

"""
    spectral_norm_4x4(J::SMatrix{4,4,Float64,16}) -> Float64

Compute the spectral norm (largest singular value) of a 4×4 Jacobian matrix `J`.
"""
@inline function spectral_norm_4x4(J::SMatrix{4,4,Float64,16})::Float64
    svals = svdvals(J)
    return Float64(svals[1])
end

"""
    distance_hand(q0::Quaternion, c::Quaternion, max_iter::Int=64, bailout::Float64=4.0) -> Float64

Hand-coded quaternion Julia / Mandelbulb distance estimator using the exact non-commutative
quaternion derivative `dq = q*dq + dq*q` propagated across all 4 basis directions.
Returns `0.5 * |q| * log(|q|) / ||J||_2` upon escape, or `0.0` if the point remains bounded.
"""
function distance_hand(
    q0::Quaternion,
    c::Quaternion,
    max_iter::Int=64,
    bailout::Float64=4.0
)::Float64
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    cq = Quaternion(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))
    bailout_sq = bailout * bailout

    # Quick check if already beyond bailout at iteration 0
    r2_0 = abs2(q)
    if r2_0 > bailout_sq
        r0 = sqrt(r2_0)
        return 0.5 * r0 * log(r0)
    end

    dq1 = Quaternion(1.0, 0.0, 0.0, 0.0)
    dq2 = Quaternion(0.0, 1.0, 0.0, 0.0)
    dq3 = Quaternion(0.0, 0.0, 1.0, 0.0)
    dq4 = Quaternion(0.0, 0.0, 0.0, 1.0)

    escaped = false
    for _ in 1:max_iter
        dq1 = q * dq1 + dq1 * q
        dq2 = q * dq2 + dq2 * q
        dq3 = q * dq3 + dq3 * q
        dq4 = q * dq4 + dq4 * q
        q = q * q + cq

        r2 = abs2(q)
        if !isfinite(r2)
            return 0.0
        end
        if r2 > bailout_sq
            escaped = true
            break
        end
    end

    if !escaped
        return 0.0
    end

    r = abs(q)
    if r <= 1.0 || !isfinite(r)
        return 0.0
    end

    J = SMatrix{4,4,Float64,16}(
        dq1[1], dq1[2], dq1[3], dq1[4],
        dq2[1], dq2[2], dq2[3], dq2[4],
        dq3[1], dq3[2], dq3[3], dq3[4],
        dq4[1], dq4[2], dq4[3], dq4[4],
    )
    jnorm = spectral_norm_4x4(J)
    if jnorm <= 1e-15 || !isfinite(jnorm)
        return 0.0
    end
    return 0.5 * r * log(r) / jnorm
end
