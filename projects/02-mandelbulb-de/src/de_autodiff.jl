using Quaternionic: Quaternion
using ForwardDiff
using StaticArrays
using LinearAlgebra

"""
    iterate_quat_generic(q_vec::SVector{4,T}, c_vec::SVector{4,Float64}, n_steps::Int) -> SVector{4,T}

Generic over `T <: Real` (including `ForwardDiff.Dual`) quaternion iteration `q -> q^2 + c`
for a fixed `n_steps`, using `Quaternion{T}` internally.
"""
function iterate_quat_generic(q_vec::SVector{4,T}, c_vec::SVector{4,Float64}, n_steps::Int)::SVector{4,T} where {T<:Real}
    q = Quaternion(q_vec[1], q_vec[2], q_vec[3], q_vec[4])
    cq = Quaternion(T(c_vec[1]), T(c_vec[2]), T(c_vec[3]), T(c_vec[4]))
    for _ in 1:n_steps
        q = q * q + cq
    end
    return SVector{4,T}(q[1], q[2], q[3], q[4])
end

"""
    jacobian_autodiff(q0::Quaternion, c::Quaternion, n_steps::Int) -> Tuple{Quaternion{Float64}, SMatrix{4,4,Float64,16}}

Compute the iterate `q_n` and exact 4×4 Jacobian `∂q_n / ∂q_0` using `ForwardDiff.jacobian`.
"""
function jacobian_autodiff(q0::Quaternion, c::Quaternion, n_steps::Int)
    q0_vec = SVector{4,Float64}(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    c_vec  = SVector{4,Float64}(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))
    f(x) = iterate_quat_generic(x, c_vec, n_steps)
    qf_vec = f(q0_vec)
    J = ForwardDiff.jacobian(f, q0_vec)
    return Quaternion(qf_vec[1], qf_vec[2], qf_vec[3], qf_vec[4]), SMatrix{4,4,Float64,16}(J)
end

"""
    distance_autodiff(q0::Quaternion, c::Quaternion, max_iter::Int=64, bailout::Float64=4.0) -> Float64

Distance estimator using `ForwardDiff.jacobian` to compute the 4×4 derivative of the
quaternion map `q -> q^2 + c`. Finds the escape iteration count first to prevent dual-number
overflow, then differentiates the exact `n_escape`-step composition.
"""
function distance_autodiff(
    q0::Quaternion,
    c::Quaternion,
    max_iter::Int=64,
    bailout::Float64=4.0
)::Float64
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    cq = Quaternion(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))
    bailout_sq = bailout * bailout

    r2_0 = abs2(q)
    if r2_0 > bailout_sq
        r0 = sqrt(r2_0)
        return 0.5 * r0 * log(r0)
    end

    n_escape = 0
    for iter in 1:max_iter
        q = q * q + cq
        r2 = abs2(q)
        if !isfinite(r2)
            return 0.0
        end
        if r2 > bailout_sq
            n_escape = iter
            break
        end
    end

    if n_escape == 0
        return 0.0
    end

    qf, J = jacobian_autodiff(q0, c, n_escape)
    r = abs(qf)
    if r <= 1.0 || !isfinite(r)
        return 0.0
    end
    if !all(isfinite, J)
        return 0.0
    end
    jnorm = Float64(svdvals(J)[1])
    if jnorm <= 1e-15 || !isfinite(jnorm)
        return 0.0
    end
    return 0.5 * r * log(r) / jnorm
end
