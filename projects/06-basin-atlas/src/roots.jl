using Quaternionic: Quaternion

const R1 = Quaternion(1.0, 0.0, 0.0, 0.0)
const R2 = Quaternion(-0.5, sqrt(3.0) / 2.0, 0.0, 0.0)
const R3 = Quaternion(-0.5, -sqrt(3.0) / 2.0, 0.0, 0.0)
const CUBE_ROOTS = (R1, R2, R3)

"""
    cube_roots_perturbed(eps_pert::Float64=0.0) -> NTuple{3,Quaternion{Float64}}

Return the three cube roots of `(1 - eps_pert)` in the `(real, i)` quaternion plane.
When `eps_pert == 0.0`, these are the standard cube roots of unity `1, e^{±2πi/3}`.
"""
function cube_roots_perturbed(eps_pert::Float64=0.0)
    scale = cbrt(1.0 - eps_pert)
    return (
        Quaternion(scale, 0.0, 0.0, 0.0),
        Quaternion(-0.5 * scale, (sqrt(3.0) / 2.0) * scale, 0.0, 0.0),
        Quaternion(-0.5 * scale, -(sqrt(3.0) / 2.0) * scale, 0.0, 0.0),
    )
end

"""
    which_root(q::Quaternion, tol::Float64=1e-4; roots=CUBE_ROOTS) -> Int

Return `1`, `2`, or `3` for the root in `roots` closest to `q` if within quaternion
distance `tol`, or `0` if `q` is not within `tol` of any root.
"""
@inline function which_root(q::Quaternion, tol::Float64=1e-4; roots=CUBE_ROOTS)::Int
    tol2 = tol * tol
    d1 = abs2(q - roots[1])
    d2 = abs2(q - roots[2])
    d3 = abs2(q - roots[3])
    best_idx = 1
    best_d2 = d1
    if d2 < best_d2
        best_d2 = d2
        best_idx = 2
    end
    if d3 < best_d2
        best_d2 = d3
        best_idx = 3
    end
    return best_d2 <= tol2 ? best_idx : 0
end
