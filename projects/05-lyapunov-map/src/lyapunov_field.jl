using Quaternionic: Quaternion
using DynamicalSystems
using ChaosTools
using StaticArrays
using LinearAlgebra

"""
    lyapunov_at(c::Quaternion, q0::Quaternion, n_iter::Int=1000, n_transient::Int=200; bailout_sq::Float64=1e12) -> Float64

Compute the maximal Lyapunov exponent `λ` for the quaternion map `q -> q^2 + c` starting at `q0`.
- Runs `n_transient` transient iterations first.
- Propagates a unit 4D tangent vector through the exact Jacobian `J(q_k)` over `n_iter` steps
  and averages `log(||J(q_k) v||)`.
- Handles superstable attractors (e.g., `c = 0, |q0| < 1` where `q_k -> 0` and `λ -> -Inf`).
- Handles escaping orbits without overflow by stopping cleanly at `bailout_sq` and returning
  the positive divergence rate.
"""
function lyapunov_at(
    c::Quaternion,
    q0::Quaternion,
    n_iter::Int=1000,
    n_transient::Int=200;
    bailout_sq::Float64=1e12
)::Float64
    qa, qb, qc, qd = Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4])
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])

    # Transient iterations
    for k in 1:n_transient
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if r2 > bailout_sq
            # Escaping orbit: positive Lyapunov exponent based on growth rate
            return log(max(2.0 * sqrt(r2), 1.0 + 1e-12))
        end
        two_a = 2.0 * qa
        na = qa*qa - qb*qb - qc*qc - qd*qd + ca
        nb = two_a * qb + cb
        nc = two_a * qc + cc
        nd = two_a * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
    end

    # Tangent vector propagation in R^4
    # Initial tangent vector along (1, 0.3, 0.2, 0.1) normalized so it excites all directions
    v1, v2, v3, v4 = 0.936585811581694, 0.2809757434745082, 0.1873171623163388, 0.0936585811581694
    sum_log = 0.0
    count = 0

    for _ in 1:n_iter
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if r2 > bailout_sq
            if count == 0
                return log(max(2.0 * sqrt(r2), 1.0 + 1e-12))
            else
                return max(sum_log / count, log(2.0))
            end
        end

        # u = J(q) * v
        a2 = 2.0 * qa; b2 = 2.0 * qb; c2 = 2.0 * qc; d2 = 2.0 * qd
        u1 = a2 * v1 - b2 * v2 - c2 * v3 - d2 * v4
        u2 = b2 * v1 + a2 * v2
        u3 = c2 * v1 + a2 * v3
        u4 = d2 * v1 + a2 * v4
        un = sqrt(u1*u1 + u2*u2 + u3*u3 + u4*u4)

        if un <= 1e-300
            # Superstable cycle/fixed point (e.g. c = 0, q_k -> 0)
            return -Inf
        end
        sum_log += log(un)
        count += 1
        inv_un = 1.0 / un
        v1 = u1 * inv_un; v2 = u2 * inv_un; v3 = u3 * inv_un; v4 = u4 * inv_un

        # Advance orbit
        na = qa*qa - qb*qb - qc*qc - qd*qd + ca
        nb = a2 * qb + cb
        nc = a2 * qc + cc
        nd = a2 * qd + cd
        qa, qb, qc, qd = na, nb, nc, nd
    end

    return count > 0 ? (sum_log / count) : NaN
end

"""
    lyapunov_chaostools(c::Quaternion, q0::Quaternion, n_iter::Int=1000, n_transient::Int=200) -> Float64

Compute the maximal Lyapunov exponent using `ChaosTools.lyapunov` on a `DeterministicIteratedMap`.
"""
function lyapunov_chaostools(
    c::Quaternion,
    q0::Quaternion,
    n_iter::Int=1000,
    n_transient::Int=200
)::Float64
    ds = make_quaternion_ds(q0, c)
    return Float64(ChaosTools.lyapunov(ds, n_iter; Ttr=n_transient))
end

"""
    lyapunov_spectrum_at(c::Quaternion, q0::Quaternion, n_iter::Int=1000, n_transient::Int=200) -> SVector{4,Float64}

Compute all 4 Lyapunov exponents using `ChaosTools.lyapunovspectrum` with the exact analytic
quaternion Jacobian via `TangentDynamicalSystem`.
"""
function lyapunov_spectrum_at(
    c::Quaternion,
    q0::Quaternion,
    n_iter::Int=1000,
    n_transient::Int=200
)::SVector{4,Float64}
    # Quick check for escaping or superstable orbits before calling TangentDynamicalSystem
    qa, qb, qc, qd = Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4])
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    for _ in 1:min(n_transient, 100)
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if r2 > 1e10
            val = log(max(2.0 * sqrt(r2), 2.0))
            return SVector{4,Float64}(val, val, val, val)
        end
        two_a = 2.0 * qa
        qa, qb, qc, qd = qa*qa - qb*qb - qc*qc - qd*qd + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
    end
    if qa*qa + qb*qb + qc*qc + qd*qd < 1e-24
        return SVector{4,Float64}(-Inf, -Inf, -Inf, -Inf)
    end

    ds = make_quaternion_ds(q0, c)
    tands = TangentDynamicalSystem(ds; J=julia_jacobian)
    spec = ChaosTools.lyapunovspectrum(tands, n_iter; Ttr=n_transient)
    return SVector{4,Float64}(spec[1], spec[2], spec[3], spec[4])
end

"""
    kolmogorov_sinai_entropy(spectrum::SVector{4,Float64}) -> Float64

Pesin's identity estimate of Kolmogorov-Sinai entropy: `h_KS = Σ max(0, λ_i)`.
"""
@inline function kolmogorov_sinai_entropy(spectrum::SVector{4,Float64})::Float64
    s = 0.0
    for λ in spectrum
        if isfinite(λ) && λ > 0.0
            s += λ
        end
    end
    return s
end
