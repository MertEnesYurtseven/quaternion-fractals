using Quaternionic
using Quaternionic: Quaternion
using StaticArrays

"""
    rotate_vec3(q::Quaternion, v::SVector{3,Float64}) -> SVector{3,Float64}

Rotate a 3D vector `v` by unit-normalized quaternion `q` via `q * (0 + v) * inv(q)`.
"""
@inline function rotate_vec3(q::Quaternion, v::SVector{3,Float64})::SVector{3,Float64}
    n = abs(q)
    n < 1e-12 && return v
    qn = q / n
    vq = Quaternion(0.0, v[1], v[2], v[3])
    rot = qn * vq * conj(qn)
    return SVector{3,Float64}(rot[2], rot[3], rot[4])
end

"""
    rotation_basin_field(grid_size::Int=256; max_iter::Int=60, tol::Float64=1e-3) -> Matrix{Int}

Construct a 2D slice of quaternion rotation basins: interpret each starting quaternion `q`
as a 3D rotation operator and apply the quaternion cubic Newton map `q_{n+1} = (2/3)q + (1/3)q^{-2}`,
classifying the converged 3D rotation state by its action on a test vector `v = (1, 0, 0)`
against the 3 cyclic 120° rotations around the `(1, 1, 1)` axis (or the 3 cube roots of unity).
"""
function rotation_basin_field(grid_size::Int=256; max_iter::Int=60, tol::Float64=1e-3)::Matrix{Int}
    # Three target 3D rotation states: 0°, 120°, 240° about the x-axis (i-axis)
    # In spinor/quaternion representation these correspond to q^3 = 1 in span{1, i}
    v_probe = SVector{3,Float64}(0.0, 1.0, 0.0)
    targets = (
        rotate_vec3(R1, v_probe),
        rotate_vec3(R2, v_probe),
        rotate_vec3(R3, v_probe),
    )

    xs = range(-2.0, 2.0, length=grid_size)
    ys = range(-2.0, 2.0, length=grid_size)
    bf = Matrix{Int}(undef, grid_size, grid_size)

    Threads.@threads for j in 1:grid_size
        y = ys[j]
        @inbounds for i in 1:grid_size
            x = xs[i]
            # Slice with non-zero j-component to probe genuine 3D quaternion rotations
            q = Quaternion(x, y, 0.15, 0.0)
            basin = 0
            for _ in 1:max_iter
                q = newton_step_quat(q)
                if !isfinite(abs2(q))
                    break
                end
                v_out = rotate_vec3(q, v_probe)
                d1 = sum(abs2, v_out - targets[1])
                d2 = sum(abs2, v_out - targets[2])
                d3 = sum(abs2, v_out - targets[3])
                if d1 < tol
                    basin = 1; break
                elseif d2 < tol
                    basin = 2; break
                elseif d3 < tol
                    basin = 3; break
                end
            end
            bf[i, j] = basin
        end
    end
    return bf
end
