using Test
using Statistics
using Quaternionic
using Quaternionic: Quaternion
using ForwardDiff, StaticArrays, LinearAlgebra, CUDA, KernelAbstractions, GLMakie

include(joinpath(@__DIR__, "..", "src", "de_hand.jl"))
include(joinpath(@__DIR__, "..", "src", "de_autodiff.jl"))
include(joinpath(@__DIR__, "..", "src", "ray_march.jl"))
include(joinpath(@__DIR__, "..", "src", "render_3d.jl"))
include(joinpath(@__DIR__, "..", "src", "compare.jl"))

@testset "Project 02 — Mandelbulb Distance Estimator" begin
    @testset "Non-commutative quaternion Jacobian: hand vs ForwardDiff" begin
        c = Quaternion(-0.2, 0.6, 0.2, 0.15)
        for q0 in (
            Quaternion(0.5, 0.3, -0.4, 0.2),
            Quaternion(-0.8, 0.1, 0.5, -0.3),
            Quaternion(1.1, -0.2, 0.3, 0.4),
        )
            qh, Jh = jacobian_hand(q0, c, 6)
            qa, Ja = jacobian_autodiff(q0, c, 6)
            @test isapprox(qh, qa; rtol=1e-12, atol=1e-12)
            @test isapprox(Jh, Ja; rtol=1e-12, atol=1e-11)
        end
    end

    @testset "Distance estimator parity: hand vs ForwardDiff (< 1e-6)" begin
        c = Quaternion(-0.2, 0.6, 0.2, 0.2)
        max_err = 0.0
        for x in range(-1.8, 1.8, length=9), y in range(-1.8, 1.8, length=9), z in (-0.7, 0.0, 0.7)
            q0 = Quaternion(x, y, z, 0.1)
            dh = distance_hand(q0, c, 24, 4.0)
            da = distance_autodiff(q0, c, 24, 4.0)
            @test !isnan(dh) && !isnan(da)
            err = abs(dh - da)
            max_err = max(max_err, err)
            @test err < 1e-6
        end
        @info "Project 02 max pointwise DE diff (hand vs autodiff)" max_err
    end

    @testset "Sphere verification for c = 0" begin
        c0 = Quaternion(0.0, 0.0, 0.0, 0.0)
        origin = SVector(0.0, 0.0, -5.0)
        # For q -> q^2 + 0, the filled Julia set is the unit sphere |q| <= 1 (diameter = 2.0)
        t_center = ray_march(origin, SVector(0.0, 0.0, 1.0), c0, 200, 32; de_fn=distance_hand, hit_eps=1e-4)
        @test isfinite(t_center)
        hit_pt = origin + t_center * SVector(0.0, 0.0, 1.0)
        @test isapprox(norm(hit_pt), 1.0; atol=2e-3)

        # Check spherical symmetry across multiple ray directions around the sphere
        radii = Float64[]
        for ang in range(-0.15, 0.15, length=7)
            for dir in (normalize(SVector(sin(ang), 0.0, cos(ang))),
                        normalize(SVector(0.0, sin(ang), cos(ang))))
                t = ray_march(origin, dir, c0, 200, 32; de_fn=distance_hand, hit_eps=1e-4)
                @test isfinite(t)
                push!(radii, norm(origin + t * dir))
            end
        end
        @test maximum(abs.(radii .- 1.0)) < 5e-3
    end

    @testset "GPU vs CPU ray marching parity and 200x200 render sanity" begin
        c = Quaternion(-0.2, 0.6, 0.2, 0.2)
        dirs = make_ray_grid(64, 64; eye=SVector(0.0, 0.0, -3.5))
        d_cpu = render_depth(dirs, c; origin=SVector(0.0, 0.0, -3.5), de_fn=distance_hand, max_steps=96, max_iter=20, use_gpu=false)
        @test !any(isnan, d_cpu)
        @test count(isfinite, d_cpu) > 50

        if CUDA.functional()
            d_gpu = render_depth(dirs, c; origin=SVector(0.0, 0.0, -3.5), de_fn=distance_hand, max_steps=96, max_iter=20, use_gpu=true)
            @test !any(isnan, d_gpu)
            both_hit = isfinite.(d_cpu) .& isfinite.(d_gpu)
            @test count(both_hit) > 50
            diffs = abs.(d_cpu[both_hit] .- d_gpu[both_hit])
            @test median(diffs) < 1e-6
            @test maximum(diffs) < 5e-3
        end

        # Full 200x200 side-by-side comparison and PNG output
        out_path = joinpath(@__DIR__, "..", "output", "mandelbulb_de_comparison.png")
        res = compare_de_methods(c; width=200, height=200, max_steps=96, max_iter=20, save_path=out_path, show_window=false)
        @test !any(isnan, res.depth_hand)
        @test !any(isnan, res.depth_auto)
        @test res.max_diff < 1e-6
        @test isfile(out_path) && filesize(out_path) > 1000
    end
end
