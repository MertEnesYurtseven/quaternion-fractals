using Test
using Quaternionic
using Quaternionic: Quaternion
using ForwardDiff, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie, Random

include(joinpath(@__DIR__, "..", "src", "newton_step.jl"))
include(joinpath(@__DIR__, "..", "src", "forwarddiff_newton.jl"))
include(joinpath(@__DIR__, "..", "src", "root_detection.jl"))
include(joinpath(@__DIR__, "..", "src", "jacobian_compare.jl"))
include(joinpath(@__DIR__, "..", "src", "newton_3d_slice.jl"))
include(joinpath(@__DIR__, "..", "src", "newton_variants.jl"))
include(joinpath(@__DIR__, "..", "src", "rational_newton.jl"))

@testset "Project 09 — Quaternion Newton Fractal with Autodiff" begin
    @testset "Known convergence: q = 1.1 -> root 1 in ~5 iterations" begin
        r, iters = newton_iterate(Quaternion(1.1, 0.0, 0.0, 0.0), 50, 1e-10, ROOTS_Q3)
        @test r == 1
        @test iters <= 7
    end

    @testset "Analytic vs ForwardDiff Jacobian match to 1e-12 for random quaternions" begin
        rng = MersenneTwister(2026)
        for n in (3, 4)
            f = q -> f_poly_qn(q, n)
            for _ in 1:30
                q = Quaternion(randn(rng), randn(rng), randn(rng), randn(rng))
                Ja = analytic_jacobian_qn(q, n)
                Jd = jacobian_forwarddiff(f, q)
                @test opnorm(Ja - Jd, Inf) < 1e-11
            end
        end

        cmp = compare_newton(Quaternion(0.8, 0.5, 0.0, 0.0); n=3)
        @test cmp.same_root
        @test cmp.iter_diff <= 1
        @test cmp.jac_err < 1e-12
    end

    @testset "q^4 - 1 = 0 has 4 basins with 90° rotational symmetry and n-fold symmetry" begin
        f4 = newton_field_2d((-2.0, 2.0), (-2.0, 2.0), 129; n=4, max_iter=80)
        # All 4 basins exist
        for k in 1:4
            @test count(==(k), f4) > 1000
        end
        # Exact 90° rotational symmetry: rotating grid by 90° permutes basins 1->2->3->4->1
        perm4 = Dict(0 => 0, 1 => 2, 2 => 3, 3 => 4, 4 => 1)
        # (x, y) -> (-y, x) maps index (i, j) -> (N+1-j, i)
        N = 129
        mismatches = 0
        for j in 1:N, i in 1:N
            v_orig = f4[i, j]
            v_rot  = f4[N + 1 - j, i]
            if v_orig != 0 && v_rot != 0 && v_rot != perm4[v_orig]
                mismatches += 1
            end
        end
        @test mismatches == 0

        # GPU vs CPU 2D & 3D parity
        f3_cpu = newton_field_2d((-2.0, 2.0), (-2.0, 2.0), 64; n=3, use_gpu=false)
        f3_gpu = newton_field_2d((-2.0, 2.0), (-2.0, 2.0), 64; n=3, use_gpu=true)
        @test f3_cpu == f3_gpu

        v3d = newton_field_3d((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), 32, 0.0, 50; n=3)
        @test size(v3d) == (32, 32, 32)
        bvol = extract_boundary_volume(v3d)
        @test count(>(0.0f0), bvol) > 100
    end

    @testset "Newton variants: Halley converges faster than Standard Newton & Damped" begin
        q0 = Quaternion(1.4, 0.3, 0.1, 0.0)
        res = compare_convergence_rates(q0; max_iter=30, show_window=false)
        @test res.standard.hist[end] < 1e-12
        @test res.halley.hist[end] < 1e-12
        @test res.broyden.hist[end] < 1e-10
        @test res.damped.hist[end] < 1e-10
        # Halley (cubic) takes <= iterations than Standard Newton (quadratic)
        @test length(res.halley.hist) <= length(res.standard.hist)
        @test length(res.standard.hist) < length(res.damped.hist)
    end

    @testset "Rational & Cyclotomic5 & Transcendental exp(q)-1 Newton" begin
        # Cyclotomic5: q^4 + q^3 + q^2 + q + 1 = 0
        q_sol, _, conv = rational_newton_solve(Quaternion(0.4, 0.8, 0.2, -0.1), cyclotomic5)
        @test conv
        @test abs(cyclotomic5(q_sol)) < 1e-9

        # Rational function (q^3 - 1) / (3 q^2) = 0
        q_rat, _, conv_rat = rational_newton_solve(Quaternion(1.3, 0.2, 0.0, 0.0), rational_poly_ratio)
        @test conv_rat
        @test abs(q_rat - Quaternion(1.0, 0.0, 0.0, 0.0)) < 1e-8

        # Transcendental exp(q) - 1 = 0 (roots at 2πk*û for any unit imaginary û!)
        q_exp, _, conv_exp = rational_newton_solve(Quaternion(0.2, 0.3, 0.1, 0.0), f_exp_minus_one)
        @test conv_exp
        @test abs(f_exp_minus_one(q_exp)) < 1e-9
    end
end
