using Quaternionic: Quaternion
using StaticArrays
using LinearAlgebra
using CUDA
using KernelAbstractions

"""
    ray_march(origin, direction, c::Quaternion, max_steps::Int=128, max_iter::Int=64; kwargs...) -> Float64

Sphere-trace along a 3D ray `pos(t) = origin + t * direction` in the 3D slice `(x, y, z, w_slice)`
of 4D quaternion space using the distance estimator `de_fn` (`distance_hand` or `distance_autodiff`).
Returns hit distance `t` if surface is reached (`d < hit_eps`), or `Inf` if the ray misses.
"""
function ray_march(
    origin::SVector{3,Float64},
    direction::SVector{3,Float64},
    c::Quaternion,
    max_steps::Int=128,
    max_iter::Int=64;
    de_fn::Function=distance_hand,
    bailout::Float64=4.0,
    hit_eps::Float64=1e-4,
    max_distance::Float64=12.0,
    min_step::Float64=1e-4,
    max_step::Float64=0.5,
    w_slice::Float64=0.0
)::Float64
    dir = normalize(direction)
    t = 0.0
    for _ in 1:max_steps
        pos = origin + t * dir
        q = Quaternion(pos[1], pos[2], pos[3], w_slice)
        d = de_fn(q, c, max_iter, bailout)
        if !isfinite(d)
            return Inf
        end
        if d < hit_eps
            return t
        end
        t += clamp(d, min_step, max_step)
        if t > max_distance
            return Inf
        end
    end
    return Inf
end

# ==============================================================================
# GPU-accelerated ray marching kernel (KernelAbstractions + CUDA)
# Uses the exact 4x4 quaternion Jacobian propagated via dq_m = q*dq_m + dq_m*q
# and Frobenius/power-iteration spectral norm on GPU.
# ==============================================================================

@inline function _gpu_qmul(a1::Float64, b1::Float64, c1::Float64, d1::Float64,
                           a2::Float64, b2::Float64, c2::Float64, d2::Float64)
    return (
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
    )
end

@inline function _gpu_diff_col(qa::Float64, qb::Float64, qc::Float64, qd::Float64,
                               ha::Float64, hb::Float64, hc::Float64, hd::Float64)
    # q*h + h*q = (2*(qa*ha - qb*hb - qc*hc - qd*hd), 2*(qa*hb + qb*ha), 2*(qa*hc + qc*ha), 2*(qa*hd + qd*ha))
    return (
        2.0 * (qa * ha - qb * hb - qc * hc - qd * hd),
        2.0 * (qa * hb + qb * ha),
        2.0 * (qa * hc + qc * ha),
        2.0 * (qa * hd + qd * ha),
    )
end

@inline function _gpu_spectral_norm_4x4(
    j11::Float64, j21::Float64, j31::Float64, j41::Float64,
    j12::Float64, j22::Float64, j32::Float64, j42::Float64,
    j13::Float64, j23::Float64, j33::Float64, j43::Float64,
    j14::Float64, j24::Float64, j34::Float64, j44::Float64
)::Float64
    # Power iteration on J^T J for largest singular value (12 steps converges to <1e-10)
    # Initialize with column of largest norm
    n1 = j11*j11 + j21*j21 + j31*j31 + j41*j41
    n2 = j12*j12 + j22*j22 + j32*j32 + j42*j42
    n3 = j13*j13 + j23*j23 + j33*j33 + j43*j43
    n4 = j14*j14 + j24*j24 + j34*j34 + j44*j44
    v1, v2, v3, v4 = 1.0, 0.0, 0.0, 0.0
    m = n1
    if n2 > m; m = n2; v1, v2, v3, v4 = 0.0, 1.0, 0.0, 0.0; end
    if n3 > m; m = n3; v1, v2, v3, v4 = 0.0, 0.0, 1.0, 0.0; end
    if n4 > m; m = n4; v1, v2, v3, v4 = 0.0, 0.0, 0.0, 1.0; end
    if m <= 1e-30
        return 0.0
    end
    sigma = 0.0
    for _ in 1:24
        # u = J * v
        u1 = j11*v1 + j12*v2 + j13*v3 + j14*v4
        u2 = j21*v1 + j22*v2 + j23*v3 + j24*v4
        u3 = j31*v1 + j32*v2 + j33*v3 + j34*v4
        u4 = j41*v1 + j42*v2 + j43*v3 + j44*v4
        un = sqrt(u1*u1 + u2*u2 + u3*u3 + u4*u4)
        if un <= 1e-30
            return 0.0
        end
        sigma = un
        inv_u = 1.0 / un
        u1 *= inv_u; u2 *= inv_u; u3 *= inv_u; u4 *= inv_u
        # v = J^T * u
        w1 = j11*u1 + j21*u2 + j31*u3 + j41*u4
        w2 = j12*u1 + j22*u2 + j32*u3 + j42*u4
        w3 = j13*u1 + j23*u2 + j33*u3 + j43*u4
        w4 = j14*u1 + j24*u2 + j34*u3 + j44*u4
        wn = sqrt(w1*w1 + w2*w2 + w3*w3 + w4*w4)
        if wn <= 1e-30
            return sigma
        end
        inv_w = 1.0 / wn
        v1 = w1 * inv_w; v2 = w2 * inv_w; v3 = w3 * inv_w; v4 = w4 * inv_w
    end
    return sigma
end

@inline function _gpu_distance_hand(
    qa::Float64, qb::Float64, qc::Float64, qd::Float64,
    ca::Float64, cb::Float64, cc::Float64, cd::Float64,
    max_iter::Int32, bailout_sq::Float64
)::Float64
    r2_0 = qa*qa + qb*qb + qc*qc + qd*qd
    if r2_0 > bailout_sq
        r0 = sqrt(r2_0)
        return 0.5 * r0 * log(r0)
    end

    j11, j21, j31, j41 = 1.0, 0.0, 0.0, 0.0
    j12, j22, j32, j42 = 0.0, 1.0, 0.0, 0.0
    j13, j23, j33, j43 = 0.0, 0.0, 1.0, 0.0
    j14, j24, j34, j44 = 0.0, 0.0, 0.0, 1.0

    escaped = false
    iter = Int32(1)
    while iter <= max_iter
        j11, j21, j31, j41 = _gpu_diff_col(qa, qb, qc, qd, j11, j21, j31, j41)
        j12, j22, j32, j42 = _gpu_diff_col(qa, qb, qc, qd, j12, j22, j32, j42)
        j13, j23, j33, j43 = _gpu_diff_col(qa, qb, qc, qd, j13, j23, j33, j43)
        j14, j24, j34, j44 = _gpu_diff_col(qa, qb, qc, qd, j14, j24, j34, j44)

        na = qa*qa - qb*qb - qc*qc - qd*qd + ca
        nb = 2.0*qa*qb + cb
        nc = 2.0*qa*qc + cc
        nd = 2.0*qa*qd + cd
        qa, qb, qc, qd = na, nb, nc, nd

        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if !isfinite(r2)
            return 0.0
        end
        if r2 > bailout_sq
            escaped = true
            break
        end
        iter += Int32(1)
    end

    if !escaped
        return 0.0
    end
    r = sqrt(qa*qa + qb*qb + qc*qc + qd*qd)
    if r <= 1.0 || !isfinite(r)
        return 0.0
    end
    jnorm = _gpu_spectral_norm_4x4(
        j11, j21, j31, j41,
        j12, j22, j32, j42,
        j13, j23, j33, j43,
        j14, j24, j34, j44
    )
    if jnorm <= 1e-15 || !isfinite(jnorm)
        return 0.0
    end
    return 0.5 * r * log(r) / jnorm
end

@kernel function _ray_march_gpu_kernel!(
    depth_out,
    @Const(dx_arr), @Const(dy_arr), @Const(dz_arr),
    @Const(ox::Float64), @Const(oy::Float64), @Const(oz::Float64),
    @Const(ca::Float64), @Const(cb::Float64), @Const(cc::Float64), @Const(cd::Float64),
    @Const(w_slice::Float64),
    @Const(max_steps::Int32), @Const(max_iter::Int32),
    @Const(bailout_sq::Float64), @Const(hit_eps::Float64),
    @Const(max_distance::Float64), @Const(min_step::Float64)
)
    idx = @index(Global)
    @inbounds rdx = dx_arr[idx]
    @inbounds rdy = dy_arr[idx]
    @inbounds rdz = dz_arr[idx]
    rlen = sqrt(rdx*rdx + rdy*rdy + rdz*rdz)
    rdx /= rlen; rdy /= rlen; rdz /= rlen

    t = 0.0
    hit = Inf
    step = Int32(1)
    while step <= max_steps
        px = ox + t * rdx
        py = oy + t * rdy
        pz = oz + t * rdz
        d = _gpu_distance_hand(px, py, pz, w_slice, ca, cb, cc, cd, max_iter, bailout_sq)
        if !isfinite(d)
            hit = Inf
            break
        end
        if d < hit_eps
            hit = t
            break
        end
        step_size = d > min_step ? d : min_step
        if step_size > 0.5
            step_size = 0.5
        end
        t += step_size
        if t > max_distance
            hit = Inf
            break
        end
        step += Int32(1)
    end
    @inbounds depth_out[idx] = hit
end
