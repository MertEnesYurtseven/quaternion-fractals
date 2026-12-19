using Test
using Quaternionic
using Quaternionic: Quaternion
using StaticArrays, CUDA, GLMakie

include(joinpath(@__DIR__, "..", "src", "escape_time.jl"))
include(joinpath(@__DIR__, "..", "src", "slice_grid.jl"))
include(joinpath(@__DIR__, "..", "src", "gui.jl"))

@testset "Project 01 — Quaternion Julia Set Explorer" begin
    @testset "Core escape-time algorithm" begin
        # Known connected Julia set: c = -0.8 + 0.156i, q0 = 0 stays bounded
        c_conn = Quaternion(-0.8, 0.156, 0.0, 0.0)
        @test julia_iteration(Quaternion(0.0, 0.0, 0.0, 0.0), c_conn, 200) == -1

        # Far point escapes immediately at iteration 1
        @test julia_iteration(Quaternion(3.0, 0.0, 0.0, 0.0), c_conn, 100) == 1

        # SVector version matches Quaternion version
        q_test = Quaternion(0.3, -0.4, 0.2, 0.1)
        @test julia_iteration(q_test, c_conn, 100) ==
              julia_iteration_sv(SVector(0.3, -0.4, 0.2, 0.1), SVector(-0.8, 0.156, 0.0, 0.0), 100)

        # Edge case: c far from origin -> all pixels escape at iter 1
        c_far = Quaternion(10.0, 0.0, 0.0, 0.0)
        g_far = generate_slice(:xy, c_far, 32, 32, (-2.0, 2.0), (-2.0, 2.0), 50)
        @test all(g_far .== 1)

        # Edge case: c=0, max_iter=1 leaves inner region unescaped
        g_low = generate_slice(:xy, Quaternion(0.0, 0.0, 0.0, 0.0), 32, 32, (-0.5, 0.5), (-0.5, 0.5), 1)
        @test all(g_low .== -1)
    end

    @testset "Known point test: c = 0 (filled circle)" begin
        c0 = Quaternion(0.0, 0.0, 0.0, 0.0)
        n = 129
        g = generate_slice(:xy, c0, n, n, (-2.0, 2.0), (-2.0, 2.0), 100)
        xs = range(-2.0, 2.0, length=n)
        ys = range(-2.0, 2.0, length=n)
        # For z -> z^2, filled Julia set is unit disk |z| <= 1 (diameter 2); |z| > 1 escapes
        for (i, x) in enumerate(xs), (j, y) in enumerate(ys)
            r = hypot(x, y)
            if r < 0.95
                @test g[i, j] == -1
            elseif r > 1.05
                @test g[i, j] > 0
            end
        end
        # Verify circular symmetry
        @test g == reverse(g, dims=1)
        @test g == reverse(g, dims=2)
    end

    @testset "Convergence test: c = -2 (real-line segment [-2, 2])" begin
        cm2 = Quaternion(-2.0, 0.0, 0.0, 0.0)
        # Points on real axis [-2, 2] stay bounded
        for x in (-2.0, -1.5, -1.0, 0.0, 1.0, 1.5, 2.0)
            @test julia_iteration(Quaternion(x, 0.0, 0.0, 0.0), cm2, 100) == -1
        end
        # Points outside [-2, 2] on real axis escape
        @test julia_iteration(Quaternion(2.05, 0.0, 0.0, 0.0), cm2, 100) > 0
        @test julia_iteration(Quaternion(-2.05, 0.0, 0.0, 0.0), cm2, 100) > 0
        # Points off the real axis in :xy slice escape for c = -2
        @test julia_iteration(Quaternion(0.0, 0.2, 0.0, 0.0), cm2, 100) > 0
    end

    @testset "All 6 slice planes and CPU/GPU parity" begin
        c = Quaternion(-0.4, 0.6, 0.1, -0.2)
        for pl in (:xy, :xz, :xw, :yz, :yw, :zw)
            g_cpu = generate_slice_cpu(pl, c, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 80)
            g_gpu = generate_slice_gpu(pl, c, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 80)
            @test size(g_cpu) == (64, 64)
            @test g_cpu == g_gpu
        end
    end

    @testset "Timing benchmark: 512x512 < 500ms on CPU & GPU acceleration" begin
        c = Quaternion(-0.8, 0.156, 0.0, 0.0)
        # Warmup
        generate_slice_cpu(:xy, c, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 100)
        t_cpu = @elapsed generate_slice_cpu(:xy, c, 512, 512, (-2.0, 2.0), (-2.0, 2.0), 100)
        @info "Project 01 CPU 512x512 time" seconds=round(t_cpu; digits=4)
        @test t_cpu < 0.5

        if CUDA.functional()
            generate_slice_gpu(:xy, c, 64, 64, (-2.0, 2.0), (-2.0, 2.0), 100)
            t_gpu = @elapsed generate_slice_gpu(:xy, c, 512, 512, (-2.0, 2.0), (-2.0, 2.0), 100)
            @info "Project 01 GPU 512x512 time" seconds=round(t_gpu; digits=4) speedup=round(t_cpu / t_gpu; digits=2)
            @test t_gpu < 0.5
        end
    end

    @testset "Interactive GUI & PNG export" begin
        c0 = Quaternion(-0.8, 0.156, 0.0, 0.0)
        fig, st = explore(c0; width=256, height=256, max_iter=100, show_window=false)
        @test size(st.grid[]) == (256, 256)
        # Test updating sliders & plane dynamically
        st.c_re[] = -0.4
        st.plane[] = :xz
        @test st.c[] == Quaternion(-0.4, 0.156, 0.0, 0.0)
        @test size(st.grid[]) == (256, 256)
        out_path = save_julia_figure(fig; dir=joinpath(@__DIR__, "..", "output"))
        @test isfile(out_path) && filesize(out_path) > 1000
    end
end
