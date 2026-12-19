using Quaternionic: Quaternion
using ForwardDiff
using StaticArrays
using LinearAlgebra

"""
    f_poly_qn(q::Quaternion{T}, n::Int=3) -> Quaternion{T}

Generic quaternion polynomial `f(q) = q^n - 1` compatible with `ForwardDiff.Dual`.
"""
@inline function f_poly_qn(q::Quaternion{T}, n::Int=3) where {T}
    return q^n - one(q)
end

"""
    f_exp_minus_one(q::Quaternion{T}) -> Quaternion{T}

Generic quaternion transcendental function `exp(q) - 1` compatible with `ForwardDiff.Dual`.
"""
@inline function f_exp_minus_one(q::Quaternion{T}) where {T}
    return exp(q) - one(q)
end

"""
    jacobian_forwarddiff(f::Function, q::Quaternion) -> SMatrix{4,4,Float64,16}

Compute the exact 4×4 real Jacobian of any generic quaternion function `f(q)` using
`ForwardDiff.jacobian` on `SVector{4}`.
"""
function jacobian_forwarddiff(f::Function, q::Quaternion)::SMatrix{4,4,Float64,16}
    q_sv = q_to_sv(q)
    f_vec(x::SVector{4,T}) where {T} = begin
        r = f(Quaternion(x[1], x[2], x[3], x[4]))
        SVector{4,T}(r[1], r[2], r[3], r[4])
    end
    return SMatrix{4,4,Float64,16}(ForwardDiff.jacobian(f_vec, q_sv))
end

"""
    newton_step_autodiff(q::Quaternion; f::Function=q -> f_poly_qn(q, 3), eps_sing::Float64=1e-12) -> Quaternion{Float64}

Perform one 4D quaternion Newton step `q_{k+1} = q_k - J^{-1} * f(q_k)` with `J` computed
automatically via `ForwardDiff.jacobian`. Handles singular Jacobians gracefully.
"""
function newton_step_autodiff(
    q::Quaternion;
    f::Function=q -> f_poly_qn(q, 3),
    eps_sing::Float64=1e-12
)::Quaternion{Float64}
    qf = Quaternion(Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4]))
    J = jacobian_forwarddiff(f, qf)
    if !all(isfinite, J) || abs(det(J)) < eps_sing
        qf = qf + Quaternion(1e-7, 1.3e-7, 0.0, 0.0)
        J = jacobian_forwarddiff(f, qf)
        if !all(isfinite, J) || abs(det(J)) < eps_sing
            return Quaternion(NaN, NaN, NaN, NaN)
        end
    end
    y = q_to_sv(f(qf))
    delta = J \ y
    return qf - sv_to_q(delta)
end
