using Test
using Quaternionic
using Quaternionic: Quaternion
using DynamicalSystems, ChaosTools, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie

include(joinpath(@__DIR__, "..", "src", "quaternion_ds.jl"))
include(joinpath(@__DIR__, "..", "src", "jacobian_norm.jl"))
include(joinpath(@__DIR__, "..", "src", "lyapunov_field.jl"))
include(joinpath(@__DIR__, "..", "src", "lyapunov_grid.jl"))
include(joinpath(@__DIR__, "..", "src", "lyapunov_plot.jl"))

@testset "Project 05 — Lyapunov Map of Quaternion Julia Sets" begin
    @testset "Phase 1: DynamicalSystems trajectory matches manual iteration" begin
        q0 = Quaternion(0.1, -0.2, 0.15, -0.05)
        c  = Quaternion(-0.5, 0.2, 0.05, 0.0)
        ds = make_quaternion_ds(q0, c)
        tr, _ = trajectory(ds, 100)
        man = manual_orbit(q0, c, 100)
        @test length(tr) == length(man) == 101
        for k in 1:101
            @test isapprox(tr[k][1], man[k][1]; atol=1e-12)
            @test isapprox(tr[k][2], man[k][2]; atol=1e-12)
            @test isapprox(tr[k][3], man[k][3]; atol=1e-12)
            @test isapprox(tr[k][4], man[k][4]; atol=1e-12)
        end
    end

    @testset "Phase 3: Analytic Jacobian singular values and spectral norm vs SVD" begin
        for q in (
            Quaternion(1.2, -0.5, 0.3, 0.7),
            Quaternion(0.0, 0.4, -0.6, 0.2),
            Quaternion(-0.8, 0.1, 0.0, 0.0),
        )
            J = jacobian_matrix(q)
            s_svd = svdvals(J)
            s_ana = jacobian_singular_values(q)
            @test isapprox(collect(s_ana), collect(s_svd); atol=1e-12)
            @test isapprox(jacobian_norm(q), s_svd[1]; atol=1e-12)
            @test isapprox(jacobian_norm_power(q; n_steps=20), s_svd[1]; atol=1e-10)
            if abs(real(q)) > 1e-8
                @test isapprox(jacobian_log_abs_det(q), log(abs(det(J))); atol=1e-12)
            end
        end
    end

    @testset "Known values: c = 0 (superstable -Inf) and c = -2 (chaotic ln 2)" begin
        # c = 0, q0 inside unit ball -> converges to 0 -> superstable λ = -Inf
        λ_super = lyapunov_at(Quaternion(0.0, 0.0, 0.0, 0.0), Quaternion(0.2, 0.1, 0.0, 0.0), 500, 100)
        @test λ_super == -Inf || λ_super < -50.0

        # c = -2 on real line [-2, 2]: x -> x^2 - 2 has exact Lyapunov exponent ln(2) ≈ 0.693147
        λ_m2 = lyapunov_at(Quaternion(-2.0, 0.0, 0.0, 0.0), Quaternion(0.3, 0.0, 0.0, 0.0), 4000, 500)
        @info "c = -2 Lyapunov exponent (exact = ln(2) ≈ 0.6931)" computed=λ_m2
        @test isapprox(λ_m2, log(2.0); atol=0.03)

        # Period-2 superstable cycle at c = -1: 0 -> -1 -> 0 -> -1 -> ...
        # At c = -0.9 (near period-2), λ < 0 (stable)
        λ_stable = lyapunov_at(Quaternion(-0.9, 0.0, 0.0, 0.0), Quaternion(0.0, 0.0, 0.0, 0.0), 1000, 300)
        @test isfinite(λ_stable) && λ_stable < 0.0

        # Full 4D Lyapunov spectrum + Kolmogorov-Sinai entropy via ChaosTools
        spec = lyapunov_spectrum_at(Quaternion(-2.0, 0.0, 0.0, 0.0), Quaternion(0.3, 0.0, 0.0, 0.0), 2000, 500)
        @test length(spec) == 4
        @test isapprox(spec[1], log(2.0); atol=0.05)
        @test kolmogorov_sinai_entropy(spec) > 0.5
    end

    @testset "GPU vs CPU Lyapunov grid consistency & boundary correspondence" begin
        cx = range(-2.0, 0.6, length=64)
        cy = range(-1.3, 1.3, length=64)
        q0 = Quaternion(0.0, 0.0, 0.0, 0.0)
        lm_cpu = lyapunov_field(cx, cy, q0, 300, 100, 64; use_gpu=false)
        lm_gpu = lyapunov_field(cx, cy, q0, 300, 100, 64; use_gpu=true)
        @test !any(isnan, lm_cpu)
        @test !any(isnan, lm_gpu)
        # Interior points (negative λ) and exterior points (positive λ) should both be present
        @test any(lm_gpu .< -0.5)
        @test any(lm_gpu .> 0.5)
        # Agreement on stable interior points
        interior = (lm_cpu .< -0.2) .& (lm_gpu .< -0.2)
        @test count(interior) > 100
        @test maximum(abs.(lm_cpu[interior] .- lm_gpu[interior])) < 0.15
    end

    @testset "Plotting outputs" begin
        out_dir = joinpath(@__DIR__, "..", "output")
        cx = range(-2.0, 0.6, length=128)
        cy = range(-1.3, 1.3, length=128)
        lm = lyapunov_field(cx, cy, Quaternion(0.0, 0.0, 0.0, 0.0), 300, 100, 128)
        p1 = joinpath(out_dir, "test_lyap.png")
        p2 = joinpath(out_dir, "test_cmp.png")
        plot_lyapunov_map(lm, cx, cy; save_path=p1, show_window=false)
        plot_escape_time_comparison(cx, cy; grid_size=128, n_iter=200, n_transient=50, save_path=p2, show_window=false)
        @test isfile(p1) && filesize(p1) > 1000
        @test isfile(p2) && filesize(p2) > 1000
        rm(p1); rm(p2)
    end
end
