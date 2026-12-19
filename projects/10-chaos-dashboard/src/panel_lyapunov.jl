using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

@kernel function _dash_lyapunov_kernel!(
    out,
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32),
    @Const(cj::Float64), @Const(ck::Float64),
    @Const(n_iter::Int32), @Const(n_transient::Int32)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)

    ca = xmin + Float64(col - Int32(1)) * dx
    cb = ymin + Float64(row - Int32(1)) * dy
    cc = cj
    cd = ck

    qa, qb, qc, qd = 0.0, 0.0, 0.0, 0.0
    bailout_sq = 1e10
    escaped = false
    early_val = 2.5

    k = Int32(1)
    while k <= n_transient
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        if r2 > bailout_sq
            escaped = true
            early_val = clamp(log(2.0 * sqrt(r2)) / Float64(k + Int32(1)) + 0.4, 0.1, 2.5)
            break
        end
        two_a = 2.0 * qa
        qa, qb, qc, qd = qa*qa - qb*qb - qc*qc - qd*qd + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
        k += Int32(1)
    end

    if escaped
        @inbounds out[idx] = early_val
    else
        v1, v2, v3, v4 = 0.936585811581694, 0.2809757434745082, 0.1873171623163388, 0.0936585811581694
        sum_log = 0.0
        cnt = Int32(0)
        superstable = false
        j = Int32(1)
        while j <= n_iter
            r2 = qa*qa + qb*qb + qc*qc + qd*qd
            if r2 > bailout_sq
                if cnt == Int32(0)
                    sum_log = log(2.0); cnt = Int32(1)
                end
                break
            end
            a2 = 2.0 * qa; b2 = 2.0 * qb; c2 = 2.0 * qc; d2 = 2.0 * qd
            u1 = a2*v1 - b2*v2 - c2*v3 - d2*v4
            u2 = b2*v1 + a2*v2
            u3 = c2*v1 + a2*v3
            u4 = d2*v1 + a2*v4
            un = sqrt(u1*u1 + u2*u2 + u3*u3 + u4*u4)
            if un <= 1e-300
                superstable = true; break
            end
            sum_log += log(un)
            cnt += Int32(1)
            inv_un = 1.0 / un
            v1 = u1*inv_un; v2 = u2*inv_un; v3 = u3*inv_un; v4 = u4*inv_un
            qa, qb, qc, qd = qa*qa - qb*qb - qc*qc - qd*qd + ca, a2*qb + cb, a2*qc + cc, a2*qd + cd
            j += Int32(1)
        end
        @inbounds out[idx] = superstable ? -2.5 : (cnt > Int32(0) ? clamp(sum_log / Float64(cnt), -2.5, 2.5) : 2.5)
    end
end

"""
    compute_lyapunov_param_map(lxs, lys; cj=0.0, ck=0.0, n_iter=200, n_transient=60, use_gpu=CUDA.functional()) -> Matrix{Float64}

Compute the 2D parameter-plane Lyapunov exponent map (sweeping `Re(c)` and `Im_i(c)` with
fixed `c_j, c_k`, starting from `q0 = 0`) on GPU with automatic CPU fallback.
"""
function compute_lyapunov_param_map(
    lxs::Vector{Float64},
    lys::Vector{Float64};
    cj::Float64=0.0,
    ck::Float64=0.0,
    n_iter::Int=200,
    n_transient::Int=60,
    use_gpu::Bool=CUDA.functional()
)::Matrix{Float64}
    w, h = length(lxs), length(lys)
    dx = w > 1 ? (lxs[end] - lxs[1]) / (w - 1) : 0.0
    dy = h > 1 ? (lys[end] - lys[1]) / (h - 1) : 0.0
    backend = (use_gpu && CUDA.functional()) ? CUDA.CUDABackend() : KernelAbstractions.CPU()
    n = w * h
    d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Float64, n) : zeros(Float64, n)
    try
        kernel = _dash_lyapunov_kernel!(backend, 256)
        kernel(d_out, lxs[1], lys[1], dx, dy, Int32(w), cj, ck, Int32(n_iter), Int32(n_transient); ndrange=n)
        KernelAbstractions.synchronize(backend)
        return reshape(Array(d_out), w, h)
    finally
        if backend isa CUDA.CUDABackend
            CUDA.unsafe_free!(d_out)
        end
    end
end

"""
    compute_orbit_lyapunov(c::Quaternion, q0::Quaternion; n_iter=300, n_transient=80) -> Float64

Compute the Lyapunov exponent of a single orbit starting at `q0` for parameter `c`.
"""
function compute_orbit_lyapunov(c::Quaternion, q0::Quaternion; n_iter::Int=300, n_transient::Int=80)::Float64
    qa, qb, qc, qd = Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4])
    ca, cb, cc, cd = Float64(c[1]), Float64(c[2]), Float64(c[3]), Float64(c[4])
    for _ in 1:n_transient
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        r2 > 1e10 && return log(2.0 * sqrt(r2))
        two_a = 2.0 * qa
        qa, qb, qc, qd = qa*qa - qb*qb - qc*qc - qd*qd + ca, two_a*qb + cb, two_a*qc + cc, two_a*qd + cd
    end
    v1, v2, v3, v4 = 0.936585811581694, 0.2809757434745082, 0.1873171623163388, 0.0936585811581694
    sum_log = 0.0; cnt = 0
    for _ in 1:n_iter
        r2 = qa*qa + qb*qb + qc*qc + qd*qd
        r2 > 1e10 && return cnt > 0 ? max(sum_log / cnt, log(2.0)) : log(2.0 * sqrt(r2))
        a2 = 2.0*qa; b2 = 2.0*qb; c2 = 2.0*qc; d2 = 2.0*qd
        u1 = a2*v1 - b2*v2 - c2*v3 - d2*v4
        u2 = b2*v1 + a2*v2
        u3 = c2*v1 + a2*v3
        u4 = d2*v1 + a2*v4
        un = sqrt(u1*u1 + u2*u2 + u3*u3 + u4*u4)
        un <= 1e-300 && return -Inf
        sum_log += log(un); cnt += 1
        inv_un = 1.0 / un
        v1 = u1*inv_un; v2 = u2*inv_un; v3 = u3*inv_un; v4 = u4*inv_un
        qa, qb, qc, qd = qa*qa - qb*qb - qc*qc - qd*qd + ca, a2*qb + cb, a2*qc + cc, a2*qd + cd
    end
    return cnt > 0 ? sum_log / cnt : NaN
end

"""
    build_lyapunov_panel(fig, position, obs::DashboardObservables) -> NamedTuple

Build Panel 2: parameter-plane Lyapunov exponent map (`Re(c)` vs `Im_i(c)`) with diverging
`:coolwarm` colormap, live parameter cursor, `λ = 0` reference contour, and clicked-orbit λ readout.
"""
function build_lyapunov_panel(fig::Figure, position, obs::DashboardObservables)
    gl = position isa GridLayout ? position : GridLayout(position)
    ax = Axis(
        gl[1, 1];
        title="2. Lyapunov Parameter Map (Blue=Stable, Red=Chaotic)",
        xlabel="Re(c)",
        ylabel="Im_i(c)",
        aspect=DataAspect(),
        titlecolor=:white,
        xlabelcolor=:white,
        ylabelcolor=:white,
        xticklabelcolor=:white,
        yticklabelcolor=:white,
    )
    hm = heatmap!(ax, obs.lyap_xs, obs.lyap_ys, obs.lyap_grid; colormap=:coolwarm, colorrange=(-2.5, 2.5))
    hlines!(ax, [0.0]; color=(:yellow, 0.5), linestyle=:dash, linewidth=1.0)
    c_pt = lift(obs.c) do c
        Point2f[Point2f(Float32(c[1]), Float32(c[2]))]
    end
    scatter!(ax, c_pt; color=:lime, marker=:star5, markersize=15, strokecolor=:black, strokewidth=1.0)
    Colorbar(gl[1, 2], hm; label="λ", labelcolor=:white, ticklabelcolor=:white)
    Label(gl[2, 1:2], obs.selected_lyap_text; color=:lightgray, fontsize=11, tellwidth=false)
    return (layout=gl, ax=ax, heatmap=hm)
end
