using Quaternionic: Quaternion
using CUDA
using KernelAbstractions
using GLMakie

# Inline GPU quaternion power and inverse for arbitrary degree n >= 2
@inline function _gpu_qn_mul(a1::Float64, b1::Float64, c1::Float64, d1::Float64,
                             a2::Float64, b2::Float64, c2::Float64, d2::Float64)
    return (
        a1*a2 - b1*b2 - c1*c2 - d1*d2,
        a1*b2 + b1*a2 + c1*d2 - d1*c2,
        a1*c2 - b1*d2 + c1*a2 + d1*b2,
        a1*d2 + b1*c2 - c1*b2 + d1*a2,
    )
end

@inline function _gpu_qn_pow(qa::Float64, qb::Float64, qc::Float64, qd::Float64, p::Int32)
    ra, rb, rc, rd = 1.0, 0.0, 0.0, 0.0
    ba, bb, bc, bd = qa, qb, qc, qd
    k = p
    while k > Int32(0)
        if (k & Int32(1)) == Int32(1)
            ra, rb, rc, rd = _gpu_qn_mul(ra, rb, rc, rd, ba, bb, bc, bd)
        end
        k = k >> Int32(1)
        if k > Int32(0)
            ba, bb, bc, bd = _gpu_qn_mul(ba, bb, bc, bd, ba, bb, bc, bd)
        end
    end
    return (ra, rb, rc, rd)
end

@inline function _gpu_newton_qn_classify(
    qa::Float64, qb::Float64, qc::Float64, qd::Float64,
    degree::Int32, max_iter::Int32, tol2::Float64
)::Int32
    if qa*qa + qb*qb + qc*qc + qd*qd < 1e-18
        return Int32(0)
    end
    n_f = Float64(degree)
    c1 = (n_f - 1.0) / n_f
    c2 = 1.0 / n_f
    pm1 = degree - Int32(1)
    two_pi_over_n = 2.0 * Float64(pi) / n_f

    iter = Int32(1)
    while iter <= max_iter
        # Compute q^(n-1)
        pa, pb, pc, pd = _gpu_qn_pow(qa, qb, qc, qd, pm1)
        # Residual f(q) = q^n - 1
        fa, fb, fc, fd = _gpu_qn_mul(pa, pb, pc, pd, qa, qb, qc, qd)
        fa -= 1.0
        if fa*fa + fb*fb + fc*fc + fd*fd < tol2
            # Classify converged root: angle in (real, i) plane (or real root vs imaginary sphere)
            imag_norm = sqrt(qb*qb + qc*qc + qd*qd)
            # For complex roots in (1, i) plane, angle = atan(qb, qa); for 3D slice with j,k != 0,
            # classify by angle of (qa, qb) projected onto nearest n-th root of unity!
            ang = atan(qb, qa)
            if ang < 0.0
                ang += 2.0 * Float64(pi)
            end
            k_idx = Int32(floor(ang / two_pi_over_n + 0.5)) % degree
            return k_idx + Int32(1)
        end
        n2 = pa*pa + pb*pb + pc*pc + pd*pd
        if n2 < 1e-24 || !isfinite(n2)
            return Int32(0)
        end
        inv_n2 = c2 / n2
        # Exact 4D quaternion Newton step: q_{k+1} = ((n-1)/n) q + (1/n) conj(q^(n-1))/|q^(n-1)|^2
        qa = c1 * qa + pa * inv_n2
        qb = c1 * qb - pb * inv_n2
        qc = c1 * qc - pc * inv_n2
        qd = c1 * qd - pd * inv_n2
        if !isfinite(qa*qa + qb*qb + qc*qc + qd*qd)
            return Int32(0)
        end
        iter += Int32(1)
    end
    return Int32(0)
end

@kernel function _newton_2d_kernel!(
    out,
    @Const(xmin::Float64), @Const(ymin::Float64),
    @Const(dx::Float64), @Const(dy::Float64),
    @Const(width::Int32), @Const(degree::Int32),
    @Const(max_iter::Int32), @Const(tol2::Float64),
    @Const(z_fixed::Float64), @Const(w_fixed::Float64)
)
    idx = @index(Global)
    col = (idx - Int32(1)) % width + Int32(1)
    row = (idx - Int32(1)) ÷ width + Int32(1)
    vx = xmin + Float64(col - Int32(1)) * dx
    vy = ymin + Float64(row - Int32(1)) * dy
    @inbounds out[idx] = _gpu_newton_qn_classify(vx, vy, z_fixed, w_fixed, degree, max_iter, tol2)
end

@kernel function _newton_3d_kernel!(
    out,
    @Const(xmin::Float64), @Const(ymin::Float64), @Const(zmin::Float64),
    @Const(dx::Float64), @Const(dy::Float64), @Const(dz::Float64),
    @Const(nx::Int32), @Const(ny::Int32),
    @Const(w_fixed::Float64), @Const(degree::Int32),
    @Const(max_iter::Int32), @Const(tol2::Float64)
)
    idx = @index(Global)
    xy = nx * ny
    k = (idx - Int32(1)) ÷ xy + Int32(1)
    rem = (idx - Int32(1)) % xy
    j = rem ÷ nx + Int32(1)
    i = rem % nx + Int32(1)

    vx = xmin + Float64(i - Int32(1)) * dx
    vy = ymin + Float64(j - Int32(1)) * dy
    vz = zmin + Float64(k - Int32(1)) * dz
    @inbounds out[idx] = _gpu_newton_qn_classify(vx, vy, vz, w_fixed, degree, max_iter, tol2)
end

"""
    newton_field_2d(xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), grid_size=512; n=3, max_iter=80, tol=1e-5, z_fixed=0.0, w_fixed=0.0, use_gpu=CUDA.functional()) -> Matrix{Int}

Compute a 2D Newton fractal basin grid for `q^n - 1 = 0` on GPU (with CPU fallback).
"""
function newton_field_2d(
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    grid_size::Int=512;
    n::Int=3,
    max_iter::Int=80,
    tol::Float64=1e-5,
    z_fixed::Float64=0.0,
    w_fixed::Float64=0.0,
    use_gpu::Bool=CUDA.functional()
)::Matrix{Int}
    x0, x1 = Float64(xrange[1]), Float64(xrange[2])
    y0, y1 = Float64(yrange[1]), Float64(yrange[2])
    dx = grid_size > 1 ? (x1 - x0) / (grid_size - 1) : 0.0
    dy = grid_size > 1 ? (y1 - y0) / (grid_size - 1) : 0.0
    backend = (use_gpu && CUDA.functional()) ? CUDA.CUDABackend() : KernelAbstractions.CPU()
    npix = grid_size * grid_size
    d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, npix) : zeros(Int32, npix)
    try
        kernel = _newton_2d_kernel!(backend, 256)
        kernel(d_out, x0, y0, dx, dy, Int32(grid_size), Int32(n), Int32(max_iter), tol * tol, z_fixed, w_fixed; ndrange=npix)
        KernelAbstractions.synchronize(backend)
        return Int.(reshape(Array(d_out), grid_size, grid_size))
    finally
        if backend isa CUDA.CUDABackend
            CUDA.unsafe_free!(d_out)
        end
    end
end

"""
    newton_field_3d(xrange=(-2.0, 2.0), yrange=(-2.0, 2.0), zrange=(-2.0, 2.0), grid_size=64, w_fixed=0.0, max_iter=60; n=3, tol=1e-5, use_gpu=CUDA.functional()) -> Array{Int,3}

Compute a 3D volumetric slice `(Re, i, j)` with `k = w_fixed` of the 4D quaternion Newton
fractal for `q^n - 1 = 0` on GPU (with CPU fallback).
"""
function newton_field_3d(
    xrange::Tuple{Real,Real}=(-2.0, 2.0),
    yrange::Tuple{Real,Real}=(-2.0, 2.0),
    zrange::Tuple{Real,Real}=(-2.0, 2.0),
    grid_size::Int=64,
    w_fixed::Float64=0.0,
    max_iter::Int=60;
    n::Int=3,
    tol::Float64=1e-5,
    use_gpu::Bool=CUDA.functional()
)::Array{Int,3}
    x0, x1 = Float64(xrange[1]), Float64(xrange[2])
    y0, y1 = Float64(yrange[1]), Float64(yrange[2])
    z0, z1 = Float64(zrange[1]), Float64(zrange[2])
    dx = grid_size > 1 ? (x1 - x0) / (grid_size - 1) : 0.0
    dy = grid_size > 1 ? (y1 - y0) / (grid_size - 1) : 0.0
    dz = grid_size > 1 ? (z1 - z0) / (grid_size - 1) : 0.0

    backend = (use_gpu && CUDA.functional()) ? CUDA.CUDABackend() : KernelAbstractions.CPU()
    nvox = grid_size^3
    d_out = backend isa CUDA.CUDABackend ? CUDA.zeros(Int32, nvox) : zeros(Int32, nvox)
    try
        kernel = _newton_3d_kernel!(backend, 256)
        kernel(d_out, x0, y0, z0, dx, dy, dz, Int32(grid_size), Int32(grid_size), w_fixed, Int32(n), Int32(max_iter), tol * tol; ndrange=nvox)
        KernelAbstractions.synchronize(backend)
        return Int.(reshape(Array(d_out), grid_size, grid_size, grid_size))
    finally
        if backend isa CUDA.CUDABackend
            CUDA.unsafe_free!(d_out)
        end
    end
end

"""
    extract_boundary_volume(field::Array{Int,3}) -> Array{Float32,3}

Extract a 3D binary boundary indicator volume where `1.0f0` marks voxels adjacent to
at least one neighbor belonging to a different Newton basin.
"""
function extract_boundary_volume(field::Array{Int,3})::Array{Float32,3}
    nx, ny, nz = size(field)
    b = zeros(Float32, nx, ny, nz)
    @inbounds for k in 2:(nz - 1), j in 2:(ny - 1), i in 2:(nx - 1)
        v = field[i, j, k]
        if field[i - 1, j, k] != v || field[i + 1, j, k] != v ||
           field[i, j - 1, k] != v || field[i, j + 1, k] != v ||
           field[i, j, k - 1] != v || field[i, j, k + 1] != v
            b[i, j, k] = 1.0f0
        end
    end
    return b
end

function plot_newton_2d(
    field::Matrix{Int};
    n::Int=3,
    title::AbstractString="Quaternion Newton Fractal (q^$n - 1 = 0)",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    fig = Figure(size=(740, 680), backgroundcolor=:gray10)
    ax = Axis(fig[1, 1]; title=title, xlabel="Re(q)", ylabel="Im_i(q)", aspect=DataAspect(),
        titlecolor=:white, xlabelcolor=:white, ylabelcolor=:white, xticklabelcolor=:white, yticklabelcolor=:white)
    heatmap!(ax, Float32.(field); colormap=:Set1_5, colorrange=(0.0f0, Float32(max(n, 4))))
    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end

function plot_newton_3d(
    field::Array{Int,3};
    title::AbstractString="3D Quaternion Newton Basin Volume",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    fig = Figure(size=(820, 720))
    ax = Axis3(fig[1, 1]; title=title, xlabel="Re", ylabel="i", zlabel="j")
    volume!(ax, Float32.(field); algorithm=:mip, colormap=:turbo)
    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end

function plot_newton_isosurface(
    field::Array{Int,3};
    title::AbstractString="3D Quaternion Newton Basin Boundary Surface",
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)::Figure
    bvol = extract_boundary_volume(field)
    fig = Figure(size=(820, 720))
    ax = Axis3(fig[1, 1]; title=title, xlabel="Re", ylabel="i", zlabel="j")
    contour!(ax, bvol; levels=[0.5f0], alpha=0.45, colormap=:plasma)
    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end
    return fig
end
