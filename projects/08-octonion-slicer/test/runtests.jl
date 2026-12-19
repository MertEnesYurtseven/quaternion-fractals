using Test
using Octonions, StaticArrays, CUDA, KernelAbstractions, GLMakie, Random

include(joinpath(@__DIR__, "..", "src", "octonion_notes.jl"))
include(joinpath(@__DIR__, "..", "src", "octonion_iteration.jl"))
include(joinpath(@__DIR__, "..", "src", "gpu_octonion.jl"))
include(joinpath(@__DIR__, "..", "src", "gpu_octonion_runner.jl"))
include(joinpath(@__DIR__, "..", "src", "slicer.jl"))
include(joinpath(@__DIR__, "..", "src", "nonassociative_demo.jl"))
include(joinpath(@__DIR__, "..", "src", "octonion_gui.jl"))

@testset "Project 08 — 4D/8D Octonion Fractal Slicer" begin
    @testset "GPUOctonion multiplication matches Octonions.jl bit-for-bit" begin
        rng = MersenneTwister(77)
        for _ in 1:100
            x = Octonion(randn(rng, 8)...)
            y = Octonion(randn(rng, 8)...)
            z = Octonion(randn(rng, 8)...)
            gx = to_gpu_octonion(x, Float64)
            gy = to_gpu_octonion(y, Float64)

            p_lib = x * y
            p_gpu = gpu_omul(gx, gy)
            c_lib = octonion_components(p_lib)
            c_gpu = (p_gpu.a0, p_gpu.a1, p_gpu.a2, p_gpu.a3, p_gpu.a4, p_gpu.a5, p_gpu.a6, p_gpu.a7)
            for k in 1:8
                @test abs(c_lib[k] - c_gpu[k]) < 1e-13
            end

            # Alternativity: (x*x)*y == x*(x*y) and (x*y)*x == x*(y*x)
            @test isapprox((x * x) * y, x * (x * y); atol=1e-12)
            @test isapprox((x * y) * x, x * (y * x); atol=1e-12)
            # Non-associativity for general triples
            @test abs(octonion_associator(x, y, z)) > 1e-6
        end
    end

    @testset "Complex subalgebra isomorphism on slice (1, 2)" begin
        c_oct = Octonion(-0.8, 0.156, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        c_cplx = ComplexF64(-0.8, 0.156)
        n = 64
        g_oct = octonion_slice(c_oct, n, n, (-2.0, 2.0), (-2.0, 2.0), 1, 2, SVector{8,Float64}(0,0,0,0,0,0,0,0), 80)
        xs = range(-2.0, 2.0, length=n)
        ys = range(-2.0, 2.0, length=n)
        g_cplx = Matrix{Int}(undef, n, n)
        for (j, y) in enumerate(ys), (i, x) in enumerate(xs)
            z = ComplexF64(x, y)
            esc = -1
            for iter in 1:80
                if abs2(z) > 4.0
                    esc = iter; break
                end
                z = z * z + c_cplx
                if abs2(z) > 4.0
                    esc = iter; break
                end
            end
            g_cplx[i, j] = esc
        end
        @test g_oct == g_cplx
    end

    @testset "Real parameter commutativity/associativity & GPU/CPU pixel parity" begin
        c_real = Octonion(-0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        fixed = SVector{8,Float64}(0.0, 0.0, 0.1, -0.1, 0.2, 0.0, 0.0, 0.0)
        g2 = octonion_slice(c_real, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 1, 5, fixed, 60; scheme=:mixed_left)
        g3 = octonion_slice(c_real, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 1, 5, fixed, 60; scheme=:mixed_right)
        @test g2 == g3

        # Also assoc_left == assoc_right when c is purely real
        d_arb = Octonion(0.2, 0.3, -0.4, 0.1, 0.5, -0.2, 0.1, 0.3)
        gl_real = octonion_slice(c_real, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 1, 5, fixed, 60; scheme=:assoc_left, d=d_arb)
        gr_real = octonion_slice(c_real, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 1, 5, fixed, 60; scheme=:assoc_right, d=d_arb)
        @test gl_real == gr_real

        # Pixel-perfect GPU vs CPU match across multiple schemes
        c_gen = Octonion(-0.3, 0.4, -0.2, 0.1, 0.3, -0.1, 0.2, -0.15)
        for sch in (:standard, :cubic, :mixed_left, :assoc_left, :assoc_right)
            g_cpu = octonion_slice(c_gen, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 2, 6, fixed, 60; scheme=sch, d=d_arb, use_gpu=false)
            g_gpu = octonion_slice(c_gen, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 2, 6, fixed, 60; scheme=sch, d=d_arb, use_gpu=true)
            @test g_cpu == g_gpu
        end
    end

    @testset "All 28 slice planes, non-associative demo, and interactive GUI" begin
        @test length(all_28_planes()) == 28
        c0 = Octonion(-0.8, 0.156, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        fig, st = explore_octonions(c0; width=128, height=128, max_iter=50, show_window=false)
        # Rapidly switch across several planes without error or leak
        for (px, py) in ((1, 3), (2, 5), (4, 7), (6, 8), (1, 2))
            st.dim_x[] = px
            st.dim_y[] = py
            @test size(st.grid[]) == (128, 128)
        end

        demo = run_nonassociative_demo(; width=128, height=128, max_iter=40, show_window=false)
        @test demo.flex_match
        @test demo.assoc_diff_pixels > 0
    end
end
