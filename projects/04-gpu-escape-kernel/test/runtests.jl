using Test
using Quaternionic
using Quaternionic: Quaternion
using CUDA, KernelAbstractions, GLMakie

include(joinpath(@__DIR__, "..", "src", "gpu_types.jl"))
include(joinpath(@__DIR__, "..", "src", "escape_kernel.jl"))
include(joinpath(@__DIR__, "..", "src", "gpu_runner.jl"))
include(joinpath(@__DIR__, "..", "src", "benchmark.jl"))
include(joinpath(@__DIR__, "..", "src", "backend_compare.jl"))
include(joinpath(@__DIR__, "..", "src", "gpu_gui.jl"))

@testset "Project 04 — GPU Escape-Time Fractal Kernel" begin
    @testset "GPUQuaternion arithmetic matches Quaternionic" begin
        q1 = Quaternion(0.7, -0.3, 0.5, 0.2)
        q2 = Quaternion(-0.4, 0.8, -0.1, 0.6)
        g1 = to_gpu_quat(q1, Float64)
        g2 = to_gpu_quat(q2, Float64)

        gm = gpu_mul(g1, g2)
        qm = q1 * q2
        @test isapprox(gm.a, qm[1]; atol=1e-14)
        @test isapprox(gm.b, qm[2]; atol=1e-14)
        @test isapprox(gm.c, qm[3]; atol=1e-14)
        @test isapprox(gm.d, qm[4]; atol=1e-14)

        gs = gpu_square(g1)
        qs = q1^2
        @test isapprox(gs.a, qs[1]; atol=1e-14)
        @test isapprox(gs.b, qs[2]; atol=1e-14)
        @test isapprox(gs.c, qs[3]; atol=1e-14)
        @test isapprox(gs.d, qs[4]; atol=1e-14)
        @test isapprox(gpu_abs2(g1), abs2(q1); atol=1e-14)
    end

    @testset "Pixel-perfect CPU vs GPU match (64x64 and 256x256)" begin
        c = Quaternion(-0.8, 0.156, 0.0, 0.0)
        r_cpu = render_cpu(c, 64, 64, 100; T=Float64)
        r_gpu = render_gpu(c, 64, 64, 100; T=Float64)
        @test r_cpu == r_gpu

        cmp = compare_backends(c, 256, 256, 100; T=Float64)
        @test cmp.exact_match
        @test cmp.mismatches == 0
    end

    @testset "Tiled rendering & 4K (3840x2160) ndrange > GPU thread count" begin
        c = Quaternion(-0.8, 0.156, 0.0, 0.0)
        # Force tiling at a small threshold and verify identical output to untiled
        r_untiled = render_gpu(c, 128, 128, 80; T=Float64, max_tile_pixels=1_000_000)
        r_tiled   = render_gpu(c, 128, 128, 80; T=Float64, max_tile_pixels=2048)
        @test r_untiled == r_tiled

        # 4K UHD launch
        r_4k = render_gpu(c, 3840, 2160, 80; T=Float32)
        @test size(r_4k) == (3840, 2160)
        @test any(r_4k .== -1) && any(r_4k .> 0)
    end

    @testset "100 consecutive renders stress test & memory stability" begin
        c0 = Quaternion(-0.8, 0.156, 0.0, 0.0)
        ctx = GPURenderContext(512, 512)
        render_into!(ctx, c0, 100; T=Float32) # warmup
        mem_before = CUDA.functional() ? CUDA.used_memory() : 0
        for k in 1:100
            ck = Quaternion(-0.8 + 0.002 * k, 0.156, 0.0, 0.0)
            out = render_into!(ctx, ck, 100; T=Float32)
            @test size(out) == (512, 512)
        end
        if CUDA.functional()
            CUDA.reclaim()
            mem_after = CUDA.used_memory()
            # No runaway memory leak (< 32 MB delta)
            @test mem_after - mem_before < 32 * 1024 * 1024
        end
        free_context!(ctx)
    end

    @testset "Benchmark plot and GPU GUI" begin
        c = Quaternion(-0.8, 0.156, 0.0, 0.0)
        out_dir = joinpath(@__DIR__, "..", "output")
        b = benchmark(c, [128, 256, 512, 1024]; max_iter=100, save_path=joinpath(out_dir, "gpu_benchmark.png"), show_window=false)
        @test isfile(joinpath(out_dir, "gpu_benchmark.png"))
        if CUDA.functional()
            @test b.speedups[end] > 5.0
        end

        fig, st = explore_gpu(c; width=640, height=360, max_iter=100, show_window=false)
        st.c_re[] = -0.4
        @test st.fps[] > 1.0
        save(joinpath(out_dir, "gpu_julia_hd.png"), fig)
        @test isfile(joinpath(out_dir, "gpu_julia_hd.png"))
        free_context!(st.ctx[])
    end
end
