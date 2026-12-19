using Quaternionic: Quaternion
using StaticArrays
using LinearAlgebra

"""
    jacobian_matrix(q::Quaternion) -> SMatrix{4,4,Float64,16}

Return the 4×4 real Jacobian matrix of `f(q) = q^2` in the `{1, i, j, k}` basis:
`D[h] = q*h + h*q`.
"""
@inline function jacobian_matrix(q::Quaternion)::SMatrix{4,4,Float64,16}
    a2 = 2.0 * Float64(q[1])
    b2 = 2.0 * Float64(q[2])
    c2 = 2.0 * Float64(q[3])
    d2 = 2.0 * Float64(q[4])
    return SMatrix{4,4,Float64,16}(
        a2, b2, c2, d2,
        -b2, a2, 0.0, 0.0,
        -c2, 0.0, a2, 0.0,
        -d2, 0.0, 0.0, a2,
    )
end

"""
    jacobian_singular_values(q::Quaternion) -> SVector{4,Float64}

Analytic singular values of the 4×4 Jacobian of `q^2`:
`J^T J = diag(4|q|^2, 4a^2 I_3 + 4 v v^T)`, yielding exact singular values
`{2|q|, 2|q|, 2|a|, 2|a|}` (sorted descending).
"""
@inline function jacobian_singular_values(q::Quaternion)::SVector{4,Float64}
    s_big = 2.0 * abs(q)
    s_small = 2.0 * abs(real(q))
    return SVector{4,Float64}(s_big, s_big, s_small, s_small)
end

"""
    jacobian_norm(q::Quaternion) -> Float64

Exact spectral norm (largest singular value) of the 4×4 Jacobian of `f(q) = q^2`:
`||J(q)||_2 = 2 * sqrt(a^2 + b^2 + c^2 + d^2) = 2 * |q|`.
"""
@inline function jacobian_norm(q::Quaternion)::Float64
    return 2.0 * sqrt(Float64(q[1])^2 + Float64(q[2])^2 + Float64(q[3])^2 + Float64(q[4])^2)
end

"""
    jacobian_norm_power(q::Quaternion; n_steps::Int=12) -> Float64

Power-iteration estimate of the spectral norm of `jacobian_matrix(q)` for verification.
"""
function jacobian_norm_power(q::Quaternion; n_steps::Int=12)::Float64
    J = jacobian_matrix(q)
    v = SVector{4,Float64}(1.0, 0.0, 0.0, 0.0)
    sigma = 0.0
    for _ in 1:n_steps
        u = J * v
        un = norm(u)
        un <= 1e-30 && return 0.0
        sigma = un
        w = J' * (u / un)
        wn = norm(w)
        wn <= 1e-30 && return sigma
        v = w / wn
    end
    return sigma
end

"""
    jacobian_log_abs_det(q::Quaternion) -> Float64

Exact `log|det(J(q))|` for `f(q) = q^2`: since singular values are `{2|q|, 2|q|, 2|a|, 2|a|}`,
`|det(J)| = 16 * a^2 * |q|^2`.
"""
@inline function jacobian_log_abs_det(q::Quaternion)::Float64
    a = abs(Float64(q[1]))
    r = abs(q)
    val = 16.0 * a * a * r * r
    return val > 0.0 ? log(val) : -Inf
end
