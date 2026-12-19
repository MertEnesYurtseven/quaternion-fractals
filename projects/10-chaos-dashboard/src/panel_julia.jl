using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

const _DASH_PLANES = Dict{Symbol,Tuple{Int,Int}}(
    :xy => (1, 2),
    :xz => (1, 3),
    :xw => (1, 4),
    :yz => (2, 3),
    :yw => (2, 4),
    :zw => (3, 4),
)

@kernel function _dash_julia_kernel!(
    out,
    @Const(ca::Float64), @Const(cb::Float64), @Const(cc::Float64), @Const(cd::Float64),
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32), @Const(ix::Int32), @Const(iy::Int32),
    @Const(max_iter::Int32)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    vx = xmin + Float64(col - Int32(1)) * dx
    vy = ymin + Float64(row - Int32(1)) * dy

    qa = ix == Int32(1) ? vx : (iy == Int32(1) ? vy : 0.0)
    qb = ix == Int32(2) ? vx : (iy == Int32(2) ? vy : 0.0)
    qc = ix == Int32(3) ? vx : (iy == Int32(3) ? vy : 0.0)
    qd = ix == Int32(4) ? vx : (iy == Int32(4) ? vy : 0.0)

    escaped = Int32(-1)
    iter = Int32(1)
    while iter <= max_iter
        a2 = qa*qa; b2 = qb*qb; c2 = qc*qc; d2 = qd*qd
        if a2 + b2 + c2 + d2 > 4.0
            escaped = iter; break
        end
        two_a = 2.0 * qa
        qa, qb, qc, qd = a2 - b2 - c2 - d2 + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
        if qa*qa + qb*qb + qc*qc + qd*qd > 4.0
            escaped = iter; break
        end
        iter += Int32(1)
    end
    @inbounds out[idx] = escaped
end

"""
    julia_escape_single(q::Quaternion, c::Quaternion, max_iter::Int) -> Int

Single-point escape-time query for interactive hover tooltips.
"""
@inline function julia_escape_single(q::Quaternion, c::Quaternion, max_iter::Int)::Int
    qa, qb, qc, qd = Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4])
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    for iter in 1:max_iter
        a2 = qa*qa; b2 = qb*qb; c2 = qc*qc; d2 = qd*qd
        if a2 + b2 + c2 + d2 > 4.0
            return iter
        end
        two_a = 2.0 * qa
        qa, qb, qc, qd = a2 - b2 - c2 - d2 + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
        if qa*qa + qb*qb + qc*qc + qd*qd > 4.0
            return iter
        end
    end
    return -1
end

"""
    make_slice_quaternion(vx, vy, plane) -> Quaternion{Float64}

Construct the 4D quaternion corresponding to 2D coordinates `(vx, vy)` in `plane`.
"""
@inline function make_slice_quaternion(vx::Float64, vy::Float64, plane::Symbol)::Quaternion{Float64}
    ix, iy = _DASH_PLANES[plane]
    qa = ix == 1 ? vx : (iy == 1 ? vy : 0.0)
    qb = ix == 2 ? vx : (iy == 2 ? vy : 0.0)
    qc = ix == 3 ? vx : (iy == 3 ? vy : 0.0)
    qd = ix == 4 ? vx : (iy == 4 ? vy : 0.0)
    return Quaternion(qa, qb, qc, qd)
end

"""
    compute_julia_into!(raw_buf::Matrix{Int32}, img_buf::Matrix{Float32}, c, xlim, ylim, plane, max_iter; use_gpu=CUDA.functional())

Recompute the Julia set slice in-place into pre-allocated buffers (GPU-accelerated via CUDA
with automatic CPU fallback).
"""
function compute_julia_into!(
    raw_buf::Matrix{Int32},
    img_buf::Matrix{Float32},
    c::Quaternion,
    xlim::Tuple{Float64,Float64},
    ylim::Tuple{Float64,Float64},
    plane::Symbol,
    max_iter::Int;
    use_gpu::Bool=CUDA.functional()
)
    w, h = size(raw_buf)
    ix, iy = _DASH_PLANES[plane]
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    dx = w > 1 ? (xlim[2] - xlim[1]) / (w - 1) : 0.0
    dy = h > 1 ? (ylim[2] - ylim[1]) / (h - 1) : 0.0

    if use_gpu && CUDA.functional()
        n = w * h
        backend = CUDA.CUDABackend()
        d_out = CUDA.zeros(Int32, n)
        try
            kernel = _dash_julia_kernel!(backend, 256)
            kernel(d_out, ca, cb, cc, cd, xlim[1], ylim[1], dx, dy, Int32(w), Int32(ix), Int32(iy), Int32(max_iter); ndrange=n)
            KernelAbstractions.synchronize(backend)
            copyto!(vec(raw_buf), d_out)
        finally
            CUDA.unsafe_free!(d_out)
        end
    else
        Threads.@threads for row in 1:h
            vy = ylim[1] + (row - 1) * dy
            @inbounds for col in 1:w
                vx = xlim[1] + (col - 1) * dx
                qa = ix == 1 ? vx : (iy == 1 ? vy : 0.0)
                qb = ix == 2 ? vx : (iy == 2 ? vy : 0.0)
                qc = ix == 3 ? vx : (iy == 3 ? vy : 0.0)
                qd = ix == 4 ? vx : (iy == 4 ? vy : 0.0)
                escaped = Int32(-1)
                for iter in 1:max_iter
                    a2 = qa*qa; b2 = qb*qb; c2 = qc*qc; d2 = qd*qd
                    if a2 + b2 + c2 + d2 > 4.0
                        escaped = Int32(iter); break
                    end
                    two_a = 2.0 * qa
                    qa, qb, qc, qd = a2 - b2 - c2 - d2 + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
                    if qa*qa + qb*qb + qc*qc + qd*qd > 4.0
                        escaped = Int32(iter); break
                    end
                end
                raw_buf[col, row] = escaped
            end
        end
    end

    denom = Float32(max(max_iter, 1))
    @inbounds for idx in eachindex(raw_buf)
        v = raw_buf[idx]
        img_buf[idx] = v < 0 ? 0.0f0 : Float32(v) / denom
    end
    return img_buf
end

"""
    build_julia_panel(fig, position, obs::DashboardObservables) -> NamedTuple

Build Panel 1: interactive 2D Quaternion Julia Set slice heatmap with crosshair marker
and hover tooltip label.
"""
function build_julia_panel(fig::Figure, position, obs::DashboardObservables)
    gl = position isa GridLayout ? position : GridLayout(position)
    title_obs = lift(obs.c, obs.slice_plane, obs.use_gpu) do c, pl, gpu
        b = gpu ? "GPU" : "CPU"
        return "1. Julia Set (:$pl, $b) | c=$(round(c[1];digits=2))+$(round(c[2];digits=2))i"
    end
    ax = Axis(
        gl[1, 1];
        title=title_obs,
        xlabel="Axis 1",
        ylabel="Axis 2",
        aspect=DataAspect(),
        backgroundcolor=:black,
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    hm = heatmap!(ax, obs.julia_xs, obs.julia_ys, obs.julia_img; colormap=:inferno, colorrange=(0.0f0, 1.0f0))
    scatter!(ax, obs.selected_marker; color=:cyan, marker=:cross, markersize=14, strokewidth=1.5)
    Colorbar(gl[1, 2], hm; label="Escape", labelcolor=:white, ticklabelcolor=:white)
    Label(gl[2, 1:2], obs.hover_text; color=:lightgray, fontsize=11, tellwidth=false)
    return (layout=gl, ax=ax, heatmap=hm)
end
