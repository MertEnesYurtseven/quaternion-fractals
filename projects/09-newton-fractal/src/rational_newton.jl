using Quaternionic: Quaternion
using ForwardDiff

"""
    cyclotomic5(q::Quaternion{T}) -> Quaternion{T}

The 5th cyclotomic polynomial `f(q) = q^4 + q^3 + q^2 + q + 1`, whose complex roots are
`e^{2πik/5}` for `k = 1, 2, 3, 4` (skipping `q = 1`).
"""
@inline function cyclotomic5(q::Quaternion{T}) where {T}
    q2 = q * q
    q3 = q2 * q
    q4 = q2 * q2
    return q4 + q3 + q2 + q + one(q)
end

const ROOTS_CYCLOTOMIC5 = [
    Quaternion(cos(2π * k / 5), sin(2π * k / 5), 0.0, 0.0) for k in 1:4
]

"""
    rational_poly_ratio(q::Quaternion{T}) -> Quaternion{T}

Rational quaternion map `p(q) * inv(p'(q))` for `p(q) = q^3 - 1`, i.e., `(q^3 - 1) * inv(3*q^2)`.
Demonstrates ForwardDiff automatic differentiation on rational quaternion functions.
"""
@inline function rational_poly_ratio(q::Quaternion{T}) where {T}
    num = q^3 - one(q)
    den = T(3) * (q * q)
    return num * inv(den)
end

"""
    rational_newton_solve(q0::Quaternion, f::Function; max_iter::Int=80, tol::Float64=1e-10) -> Tuple{Quaternion{Float64}, Int, Bool}

Solve `f(q) = 0` for any smooth or rational quaternion function `f` using ForwardDiff Newton.
Returns `(q_final, iters, converged)`.
"""
function rational_newton_solve(q0::Quaternion, f::Function; max_iter::Int=80, tol::Float64=1e-10)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    for iter in 1:max_iter
        if abs(f(q)) < tol
            return q, iter - 1, true
        end
        q = newton_step_autodiff(q; f=f)
        if !isfinite(abs2(q))
            return q, iter, false
        end
    end
    return q, max_iter, abs(f(q)) < tol
end
