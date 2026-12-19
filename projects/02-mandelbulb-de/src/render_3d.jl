using Quaternionic: Quaternion
using StaticArrays
using LinearAlgebra
using GLMakie
using CUDA
using KernelAbstractions
using Random

"""
    make_ray_grid(width, height; eye, target, up, fov_deg, jitter, rng) -> Matrix{SVector{3,Float64}}

Generate a 2D camera ray direction grid of size `(width, height)`.
Camera defaults to `(0, 0, -5)` looking at the origin `(0, 0, 0)` with up `(0, 1, 0)`.
Supports optional sub-pixel jittering (`jitter > 0`) to prevent voxel boundary artifacts.
"""
function make_ray_grid(
    width::Int,
    height::Int;
    eye::SVector{3,Float64}=SVector(0.0, 0.0, -5.0),
    target::SVector{3,Float64}=SVector(0.0, 0.0, 0.0),
    up::SVector{3,Float64}=SVector(0.0, 1.0, 0.0),
    fov_deg::Float64=45.0,
    jitter::Float64=0.0,
    rng::AbstractRNG=MersenneTwister(42)
)::Matrix{SVector{3,Float64}}
    forward = normalize(target - eye)
    right = normalize(cross(forward, up))
    cam_up = cross(right, forward)

    aspect = width / height
    scale = tand(fov_deg / 2.0)

    dirs = Matrix{SVector{3,Float64}}(undef, width, height)
    for j in 1:height, i in 1:width
        jx = jitter > 0.0 ? (rand(rng) - 0.5) * jitter : 0.0
        jy = jitter > 0.0 ? (rand(rng) - 0.5) * jitter : 0.0
        ndc_x = (2.0 * ((i - 0.5 + jx) / width) - 1.0) * aspect * scale
        ndc_y = (2.0 * ((j - 0.5 + jy) / height) - 1.0) * scale
        dirs[i, j] = normalize(forward + ndc_x * right + ndc_y * cam_up)
    end
    return dirs
end

"""
    render_depth(direction_grid, c::Quaternion; origin, de_fn, max_steps, max_iter, bailout, hit_eps, max_distance, w_slice, use_gpu) -> Matrix{Float64}

Cast rays across `direction_grid` and return a grayscale depth matrix (`Inf` for background misses).
Uses CUDA GPU acceleration when `use_gpu=true` and `de_fn === distance_hand` and CUDA is available.
"""
function render_depth(
    direction_grid::Matrix{SVector{3,Float64}},
    c::Quaternion;
    origin::SVector{3,Float64}=SVector(0.0, 0.0, -5.0),
    de_fn::Function=distance_hand,
    max_steps::Int=128,
    max_iter::Int=64,
    bailout::Float64=4.0,
    hit_eps::Float64=1e-4,
    max_distance::Float64=12.0,
    min_step::Float64=1e-4,
    w_slice::Float64=0.0,
    use_gpu::Bool=(de_fn === distance_hand && CUDA.functional())
)::Matrix{Float64}
    w, h = size(direction_grid)
    if use_gpu && de_fn === distance_hand && CUDA.functional()
        n = w * h
        dx_h = Vector{Float64}(undef, n)
        dy_h = Vector{Float64}(undef, n)
        dz_h = Vector{Float64}(undef, n)
        @inbounds for idx in 1:n
            d = direction_grid[idx]
            dx_h[idx] = d[1]
            dy_h[idx] = d[2]
            dz_h[idx] = d[3]
        end
        d_dx = CuArray(dx_h)
        d_dy = CuArray(dy_h)
        d_dz = CuArray(dz_h)
        d_out = CUDA.zeros(Float64, n)
        backend = CUDA.CUDABackend()
        kernel = _ray_march_gpu_kernel!(backend, 256)
        kernel(
            d_out, d_dx, d_dy, d_dz,
            origin[1], origin[2], origin[3],
            Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4]),
            w_slice,
            Int32(max_steps), Int32(max_iter),
            bailout * bailout, hit_eps, max_distance, min_step;
            ndrange=n
        )
        KernelAbstractions.synchronize(backend)
        host = Array(d_out)
        CUDA.unsafe_free!(d_dx)
        CUDA.unsafe_free!(d_dy)
        CUDA.unsafe_free!(d_dz)
        CUDA.unsafe_free!(d_out)
        return reshape(host, w, h)
    end

    depth = Matrix{Float64}(undef, w, h)
    Threads.@threads for j in 1:h
        @inbounds for i in 1:w
            depth[i, j] = ray_march(
                origin, direction_grid[i, j], c, max_steps, max_iter;
                de_fn=de_fn, bailout=bailout, hit_eps=hit_eps,
                max_distance=max_distance, min_step=min_step, w_slice=w_slice
            )
        end
    end
    return depth
end

"""
    estimate_normal(pos::SVector{3,Float64}, c::Quaternion, de_fn::Function, max_iter::Int, bailout::Float64, w_slice::Float64; eps::Float64=1e-3) -> SVector{3,Float64}

Estimate the surface normal via central finite differences of the distance estimator.
"""
function estimate_normal(
    pos::SVector{3,Float64},
    c::Quaternion,
    de_fn::Function,
    max_iter::Int,
    bailout::Float64,
    w_slice::Float64;
    eps::Float64=1e-3
)::SVector{3,Float64}
    gx = de_fn(Quaternion(pos[1] + eps, pos[2], pos[3], w_slice), c, max_iter, bailout) -
         de_fn(Quaternion(pos[1] - eps, pos[2], pos[3], w_slice), c, max_iter, bailout)
    gy = de_fn(Quaternion(pos[1], pos[2] + eps, pos[3], w_slice), c, max_iter, bailout) -
         de_fn(Quaternion(pos[1], pos[2] - eps, pos[3], w_slice), c, max_iter, bailout)
    gz = de_fn(Quaternion(pos[1], pos[2], pos[3] + eps, w_slice), c, max_iter, bailout) -
         de_fn(Quaternion(pos[1], pos[2], pos[3] - eps, w_slice), c, max_iter, bailout)
    g = SVector(gx, gy, gz)
    n = norm(g)
    return n > 1e-12 ? g / n : SVector(0.0, 0.0, -1.0)
end

"""
    estimate_ao(pos, normal, c, de_fn, max_iter, bailout, w_slice) -> Float64

Sample 5 steps along the surface normal to compute soft ambient occlusion in `[0, 1]`.
"""
function estimate_ao(
    pos::SVector{3,Float64},
    normal::SVector{3,Float64},
    c::Quaternion,
    de_fn::Function,
    max_iter::Int,
    bailout::Float64,
    w_slice::Float64
)::Float64
    occ = 0.0
    weight = 1.0
    for k in 1:5
        h = 0.03 + 0.08 * k
        p = pos + h * normal
        d = de_fn(Quaternion(p[1], p[2], p[3], w_slice), c, max_iter, bailout)
        occ += weight * max(0.0, h - d)
        weight *= 0.65
    end
    return clamp(1.0 - 2.0 * occ, 0.1, 1.0)
end

"""
    render_shaded(direction_grid, depth_map, c::Quaternion; origin, de_fn, max_iter, bailout, w_slice) -> Matrix{RGB{Float32}}

Shade hit points from `depth_map` with Lambertian diffuse + Blinn-Phong specular + ambient occlusion.
"""
function render_shaded(
    direction_grid::Matrix{SVector{3,Float64}},
    depth_map::Matrix{Float64},
    c::Quaternion;
    origin::SVector{3,Float64}=SVector(0.0, 0.0, -5.0),
    de_fn::Function=distance_hand,
    max_iter::Int=64,
    bailout::Float64=4.0,
    w_slice::Float64=0.0,
    light_dir::SVector{3,Float64}=normalize(SVector(0.6, 0.8, -0.7))
)::Matrix{GLMakie.RGB{Float32}}
    w, h = size(depth_map)
    img = Matrix{GLMakie.RGB{Float32}}(undef, w, h)
    bg = GLMakie.RGB{Float32}(0.04f0, 0.05f0, 0.08f0)

    Threads.@threads for j in 1:h
        @inbounds for i in 1:w
            t = depth_map[i, j]
            if !isfinite(t)
                img[i, j] = bg
                continue
            end
            dir = direction_grid[i, j]
            hit_pos = origin + t * dir
            nrm = estimate_normal(hit_pos, c, de_fn, max_iter, bailout, w_slice)
            ao = estimate_ao(hit_pos, nrm, c, de_fn, max_iter, bailout, w_slice)

            diff = max(0.0, dot(nrm, light_dir))
            half_vec = normalize(light_dir - dir)
            spec = max(0.0, dot(nrm, half_vec))^24

            # Subtle normal-based iridescent base tint
            base_r = 0.35 + 0.35 * (0.5 + 0.5 * nrm[1])
            base_g = 0.45 + 0.30 * (0.5 + 0.5 * nrm[2])
            base_b = 0.65 + 0.25 * (0.5 + 0.5 * (-nrm[3]))

            lit = (0.18 + 0.82 * diff) * ao
            r = clamp(base_r * lit + 0.35 * spec * ao, 0.0, 1.0)
            g = clamp(base_g * lit + 0.35 * spec * ao, 0.0, 1.0)
            b = clamp(base_b * lit + 0.40 * spec * ao, 0.0, 1.0)
            img[i, j] = GLMakie.RGB{Float32}(r, g, b)
        end
    end
    return img
end
