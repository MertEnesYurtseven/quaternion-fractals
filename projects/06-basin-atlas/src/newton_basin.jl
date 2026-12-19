using Quaternionic: Quaternion
using CUDA
using KernelAbstractions

"""
    newton_step_quat(q::Quaternion; eps_pert::Float64=0.0) -> Quaternion{Float64}

Exact 4D quaternion Newton step for `f(q) = q^3 - (1 - eps_pert) = 0` without building
the 4×4 matrix explicitly.
Because `f(q)` lies in the commutative subalgebra `span{1, q}`, the Fréchet derivative
`D_q[h] = q^2*h + q*h*q + h*q^2` reduces on `span{1, q}` to `3 q^2 h`, giving the exact
quaternion inverse step:
`q_{n+1} = q - (1/3) * q^{-2} * (q^3 - (1 - eps_pert)) = (2/3) * q + ((1 - eps_pert)/3) * q^{-2}`.
"""
@inline function newton_step_quat(q::Quaternion; eps_pert::Float64=0.0)::Quaternion{Float64}
    q2 = q * q
    n2 = abs2(q2)
    if n2 < 1e-24 || !isfinite(n2)
        return Quaternion(NaN, NaN, NaN, NaN)
    end
    q_inv2 = conj(q2) / n2
    return (2.0 / 3.0) * q + ((1.0 - eps_pert) / 3.0) * q_inv2
end

"""
    newton_iterate_to_basin(q0::Quaternion, max_iter::Int=100, tol::Float64=1e-4; eps_pert::Float64=0.0) -> Int

Run quaternion Newton's method for `q^3 - (1 - eps_pert) = 0` and return the converged root
index (`1`, `2`, `3`) or `0` if non-convergent / singular (`q0 = 0`).
"""
function newton_iterate_to_basin(
    q0::Quaternion,
    max_iter::Int=100,
    tol::Float64=1e-4;
    eps_pert::Float64=0.0
)::Int
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    if abs2(q) < 1e-18
        return 0
    end
    roots = eps_pert == 0.0 ? CUBE_ROOTS : cube_roots_perturbed(eps_pert)
    for _ in 1:max_iter
        r = which_root(q, tol; roots=roots)
        if r != 0
            return r
        end
        q = newton_step_quat(q; eps_pert=eps_pert)
        if !isfinite(abs2(q)) || abs2(q) > 1e12
            return 0
        end
    end
    return which_root(q, tol; roots=roots)
end
