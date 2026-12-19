using Quaternionic: Quaternion
using StaticArrays
using GLMakie

function _bench_loop_quat_sq(q0::Quaternion{Float64}, n::Int)
    q = q0
    acc = 0.0
    for i in 1:n
        r = q^2
        acc += r[1]
        q = Quaternion(0.5 + 1e-7 * (i & 255), -0.3, 0.2, 0.1)
    end
    return acc
end

function _bench_loop_sym_sq(fn, q0::SVector{4,Float64}, n::Int)
    a, b, c, d = q0[1], q0[2], q0[3], q0[4]
    acc = 0.0
    for i in 1:n
        r = fn(a, b, c, d)
        acc += r[1]
        a = 0.5 + 1e-7 * (i & 255)
    end
    return acc
end

function _bench_loop_static_sq(q0::SVector{4,Float64}, n::Int)
    q = q0
    acc = 0.0
    for i in 1:n
        r = fast_square(q)
        acc += r[1]
        q = SVector{4,Float64}(0.5 + 1e-7 * (i & 255), -0.3, 0.2, 0.1)
    end
    return acc
end

function _bench_loop_quat_cb(q0::Quaternion{Float64}, n::Int)
    q = q0
    acc = 0.0
    for i in 1:n
        r = q^3
        acc += r[1]
        q = Quaternion(0.5 + 1e-7 * (i & 255), -0.3, 0.2, 0.1)
    end
    return acc
end

function _bench_loop_sym_cb(fn, q0::SVector{4,Float64}, n::Int)
    a, b, c, d = q0[1], q0[2], q0[3], q0[4]
    acc = 0.0
    for i in 1:n
        r = fn(a, b, c, d)
        acc += r[1]
        a = 0.5 + 1e-7 * (i & 255)
    end
    return acc
end

function _bench_loop_static_cb(q0::SVector{4,Float64}, n::Int)
    q = q0
    acc = 0.0
    for i in 1:n
        r = fast_cube(q)
        acc += r[1]
        q = SVector{4,Float64}(0.5 + 1e-7 * (i & 255), -0.3, 0.2, 0.1)
    end
    return acc
end

"""
    check_zero_alloc_square(q::SVector{4,Float64}) -> Int
    check_zero_alloc_cube(q::SVector{4,Float64}) -> Int

Measure heap bytes allocated by a single call to `fast_square` or `fast_cube` inside a
typed function (avoiding REPL global boxing). Should return `0`.
"""
check_zero_alloc_square(q::SVector{4,Float64}) = @allocated fast_square(q)
check_zero_alloc_cube(q::SVector{4,Float64})   = @allocated fast_cube(q)

"""
    benchmark_comparison(n_iter::Int=1_000_000; save_path=nothing, show_window=false)

Benchmark `q^2` and `q^3` across 3 implementations:
1. `Quaternionic.Quaternion`
2. Symbolic-generated via `Symbolics.build_function`
3. Compiled `StaticArrays` (`fast_square` / `fast_cube`)
Generates a GLMakie barplot comparing runtimes and allocations.
"""
function benchmark_comparison(
    n_iter::Int=1_000_000;
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    gen = generate_symbolic_functions()
    q_lib = Quaternion(0.5, -0.3, 0.2, 0.1)
    q_sv  = SVector{4,Float64}(0.5, -0.3, 0.2, 0.1)

    # Warmup
    _bench_loop_quat_sq(q_lib, 100)
    _bench_loop_sym_sq(gen.quat_square_components, q_sv, 100)
    _bench_loop_static_sq(q_sv, 100)
    _bench_loop_quat_cb(q_lib, 100)
    _bench_loop_sym_cb(gen.quat_cube_components, q_sv, 100)
    _bench_loop_static_cb(q_sv, 100)

    t_lib_sq    = @elapsed _bench_loop_quat_sq(q_lib, n_iter)
    t_sym_sq    = @elapsed _bench_loop_sym_sq(gen.quat_square_components, q_sv, n_iter)
    t_static_sq = @elapsed _bench_loop_static_sq(q_sv, n_iter)

    t_lib_cb    = @elapsed _bench_loop_quat_cb(q_lib, n_iter)
    t_sym_cb    = @elapsed _bench_loop_sym_cb(gen.quat_cube_components, q_sv, n_iter)
    t_static_cb = @elapsed _bench_loop_static_cb(q_sv, n_iter)

    alloc_static_sq = check_zero_alloc_square(q_sv)
    alloc_static_cb = check_zero_alloc_cube(q_sv)

    @info "Project 07 Benchmark (n_iter=$n_iter)" q2_ms=(lib=round(t_lib_sq*1e3;digits=2), sym=round(t_sym_sq*1e3;digits=2), static=round(t_static_sq*1e3;digits=2)) q3_ms=(lib=round(t_lib_cb*1e3;digits=2), sym=round(t_sym_cb*1e3;digits=2), static=round(t_static_cb*1e3;digits=2)) alloc_static_sq alloc_static_cb

    fig = Figure(size=(980, 480))
    labels = ["Quaternionic", "Symbolics\nbuild_function", "StaticArrays\ncompiled"]
    ax1 = Axis(fig[1, 1]; title="q² Runtime ($(n_iter) iters)", ylabel="Time (ms)", xticks=(1:3, labels))
    barplot!(ax1, 1:3, [t_lib_sq, t_sym_sq, t_static_sq] .* 1000; color=[:steelblue, :darkorange, :seagreen])

    ax2 = Axis(fig[1, 2]; title="q³ Runtime ($(n_iter) iters)", ylabel="Time (ms)", xticks=(1:3, labels))
    barplot!(ax2, 1:3, [t_lib_cb, t_sym_cb, t_static_cb] .* 1000; color=[:steelblue, :darkorange, :seagreen])

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end

    return (
        t_lib_sq=t_lib_sq, t_sym_sq=t_sym_sq, t_static_sq=t_static_sq,
        t_lib_cb=t_lib_cb, t_sym_cb=t_sym_cb, t_static_cb=t_static_cb,
        alloc_static_sq=alloc_static_sq, alloc_static_cb=alloc_static_cb,
        fig=fig,
    )
end
