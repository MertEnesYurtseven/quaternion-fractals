using Quaternionic: Quaternion
using DynamicalSystems
using ChaosTools
using StaticArrays

"""
    julia_rule(u::SVector{4,Float64}, p::SVector{4,Float64}, n) -> SVector{4,Float64}

Discrete dynamical system rule for the quaternion Julia map `q -> q^2 + c`,
represented on `SVector{4,Float64}` for full compatibility with `DynamicalSystems` and `ChaosTools`.
"""
@inline function julia_rule(u::SVector{4,Float64}, p::SVector{4,Float64}, n)::SVector{4,Float64}
    a, b, c, d = u[1], u[2], u[3], u[4]
    two_a = 2.0 * a
    return SVector{4,Float64}(
        a * a - b * b - c * c - d * d + p[1],
        two_a * b + p[2],
        two_a * c + p[3],
        two_a * d + p[4],
    )
end

"""
    julia_jacobian(u::SVector{4,Float64}, p::SVector{4,Float64}, n) -> SMatrix{4,4,Float64,16}

Analytic 4×4 Jacobian of `q -> q^2 + c` at `u = (a, b, c, d)` in the `{1, i, j, k}` basis.
"""
@inline function julia_jacobian(u::SVector{4,Float64}, p::SVector{4,Float64}, n)::SMatrix{4,4,Float64,16}
    a2 = 2.0 * u[1]
    b2 = 2.0 * u[2]
    c2 = 2.0 * u[3]
    d2 = 2.0 * u[4]
    return SMatrix{4,4,Float64,16}(
        a2, b2, c2, d2,
        -b2, a2, 0.0, 0.0,
        -c2, 0.0, a2, 0.0,
        -d2, 0.0, 0.0, a2,
    )
end

"""
    make_quaternion_ds(q0::Quaternion, c::Quaternion) -> DeterministicIteratedMap

Construct a `DynamicalSystems.DeterministicIteratedMap` (equivalent to `DiscreteDynamicalSystem`)
for `q -> q^2 + c` starting at `q0` with parameter `c`.
"""
function make_quaternion_ds(q0::Quaternion, c::Quaternion)
    u0 = SVector{4,Float64}(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    p  = SVector{4,Float64}(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))
    return DeterministicIteratedMap(julia_rule, u0, p)
end

"""
    manual_orbit(q0::Quaternion, c::Quaternion, n_steps::Int) -> Vector{Quaternion{Float64}}

Directly iterate `q -> q^2 + c` for `n_steps` using `Quaternionic.Quaternion` arithmetic,
returning the trajectory `[q_0, q_1, ..., q_{n_steps}]`.
"""
function manual_orbit(q0::Quaternion, c::Quaternion, n_steps::Int)::Vector{Quaternion{Float64}}
    traj = Vector{Quaternion{Float64}}(undef, n_steps + 1)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    cq = Quaternion(Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]))
    traj[1] = q
    for k in 1:n_steps
        q = q * q + cq
        traj[k + 1] = q
    end
    return traj
end
