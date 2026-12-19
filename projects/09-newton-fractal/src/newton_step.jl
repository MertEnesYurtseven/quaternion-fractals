using Quaternionic: Quaternion
using StaticArrays
using LinearAlgebra

"""
    q_to_sv(q::Quaternion) -> SVector{4,Float64}
    sv_to_q(v::AbstractVector) -> Quaternion{Float64}

Convert between `Quaternionic.Quaternion` and 4-component `SVector{4,Float64}`.
"""
@inline q_to_sv(q::Quaternion) = SVector{4,Float64}(Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4]))
@inline sv_to_q(v::AbstractVector) = Quaternion(v[1], v[2], v[3], v[4])

"""
    analytic_jacobian_qn(q::Quaternion, n::Int=3) -> SMatrix{4,4,Float64,16}

Exact 4×4 real Jacobian matrix of `f(q) = q^n - 1` at `q`, derived from the
non-commutative Fréchet derivative:
`D_q[h] = Σ_{m=0}^{n-1} q^m * h * q^{n-1-m}` (for `n = 3`: `q^2*h + q*h*q + h*q^2`).
"""
function analytic_jacobian_qn(q::Quaternion, n::Int=3)::SMatrix{4,4,Float64,16}
    qf = Quaternion(Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4]))
    # Precompute powers q^0, q^1, ..., q^(n-1)
    pows = Vector{Quaternion{Float64}}(undef, n)
    pows[1] = Quaternion(1.0, 0.0, 0.0, 0.0)
    for k in 2:n
        pows[k] = pows[k - 1] * qf
    end
    basis = (
        Quaternion(1.0, 0.0, 0.0, 0.0),
        Quaternion(0.0, 1.0, 0.0, 0.0),
        Quaternion(0.0, 0.0, 1.0, 0.0),
        Quaternion(0.0, 0.0, 0.0, 1.0),
    )
    cols = ntuple(4) do j
        h = basis[j]
        acc = Quaternion(0.0, 0.0, 0.0, 0.0)
        for m in 0:(n - 1)
            acc += pows[m + 1] * h * pows[n - m]
        end
        q_to_sv(acc)
    end
    return SMatrix{4,4,Float64,16}(
        cols[1][1], cols[1][2], cols[1][3], cols[1][4],
        cols[2][1], cols[2][2], cols[2][3], cols[2][4],
        cols[3][1], cols[3][2], cols[3][3], cols[3][4],
        cols[4][1], cols[4][2], cols[4][3], cols[4][4],
    )
end

"""
    newton_step_analytic(q::Quaternion; n::Int=3, eps_sing::Float64=1e-12) -> Quaternion{Float64}

Perform one 4D quaternion Newton step `q_{k+1} = q_k - J^{-1} * (q_k^n - 1)` using the
analytic 4×4 Jacobian. If `J` is singular, perturbs `q` slightly and retries.
"""
function newton_step_analytic(q::Quaternion; n::Int=3, eps_sing::Float64=1e-12)::Quaternion{Float64}
    qf = Quaternion(Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4]))
    J = analytic_jacobian_qn(qf, n)
    if abs(det(J)) < eps_sing
        qf = qf + Quaternion(1e-7, 1.3e-7, 0.0, 0.0)
        J = analytic_jacobian_qn(qf, n)
        if abs(det(J)) < eps_sing
            return Quaternion(NaN, NaN, NaN, NaN)
        end
    end
    res = q_to_sv(qf^n - one(qf))
    delta = J \ res
    return qf - sv_to_q(delta)
end
