using Quaternionic: Quaternion

"""
    direct_cubic_iterate(q0::Quaternion, max_iter::Int=100; bailout::Float64=1e6) -> Tuple{Quaternion{Float64}, Bool}

Directly iterate the raw cubic map `q -> q^3 - 1` up to `max_iter` times.
Returns `(q_final, bounded)`. For `q0 = 0`: `0 -> -1 -> -2 -> -9 -> ...` diverges (`bounded = false`).
"""
function direct_cubic_iterate(q0::Quaternion, max_iter::Int=100; bailout::Float64=1e6)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    one_q = Quaternion(1.0, 0.0, 0.0, 0.0)
    b2 = bailout * bailout
    for _ in 1:max_iter
        q = (q * q) * q - one_q
        if !isfinite(abs2(q)) || abs2(q) > b2
            return q, false
        end
    end
    return q, true
end

"""
    iterate_to_basin(q0::Quaternion, max_iter::Int=100, tol::Float64=1e-4; omega::Float64=0.18, eps_pert::Float64=0.0) -> Int

Iterate the relaxed cubic root-finding map for `q^3 - (1 - eps_pert) = 0`:
`q_{n+1} = (1 - omega) * q_n + omega * (1 - eps_pert) * q_n^{-2}`.
- Preserves exact 3-fold rotational symmetry in the complex subalgebra.
- Converges linearly to the 3 cube roots of `(1 - eps_pert)` with smoother boundaries than Newton (`omega = 1/3`).
- Returns `1`, `2`, `3` for the basin of attraction, or `0` for boundary / non-converging (including `q0 = 0`).
"""
function iterate_to_basin(
    q0::Quaternion,
    max_iter::Int=100,
    tol::Float64=1e-4;
    omega::Float64=0.18,
    eps_pert::Float64=0.0
)::Int
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    if abs2(q) < 1e-18
        return 0
    end
    roots = eps_pert == 0.0 ? CUBE_ROOTS : cube_roots_perturbed(eps_pert)
    target = 1.0 - eps_pert
    for _ in 1:max_iter
        r = which_root(q, tol; roots=roots)
        if r != 0
            return r
        end
        q2 = q * q
        n2 = abs2(q2)
        if n2 < 1e-24 || !isfinite(n2)
            return 0
        end
        q_inv2 = conj(q2) / n2
        q = (1.0 - omega) * q + (omega * target) * q_inv2
        if !isfinite(abs2(q)) || abs2(q) > 1e12
            return 0
        end
    end
    return which_root(q, tol; roots=roots)
end
