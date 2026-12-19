using Test
using Quaternionic
using Quaternionic: Quaternion
using ChaosTools, DynamicalSystems, GLMakie, CUDA, KernelAbstractions, StaticArrays

include(joinpath(@__DIR__, "..", "src", "roots.jl"))
include(joinpath(@__DIR__, "..", "src", "basin_iteration.jl"))
include(joinpath(@__DIR__, "..", "src", "newton_basin.jl"))
include(joinpath(@__DIR__, "..", "src", "basin_grid.jl"))
include(joinpath(@__DIR__, "..", "src", "basin_stats.jl"))
include(joinpath(@__DIR__, "..", "src", "basin_plot.jl"))
include(joinpath(@__DIR__, "..", "src", "rotation_basins.jl"))

@testset "Project 06 — Basin of Attraction Atlas" begin
    @testset "Roots and known points" begin
        @test which_root(R1) == 1
        @test which_root(R2) == 2
        @test which_root(R3) == 3
        @test which_root(Quaternion(0.0, 0.0, 0.0, 0.0)) == 0

        # Direct cubic map at q = 0 diverges: 0 -> -1 -> -2 -> -9 -> ...
        _, bounded = direct_cubic_iterate(Quaternion(0.0, 0.0, 0.0, 0.0), 20)
        @test !bounded

        # Starting at q = 0 must NOT converge to any root
        @test iterate_to_basin(Quaternion(0.0, 0.0, 0.0, 0.0), 100, 1e-4) == 0
        @test newton_iterate_to_basin(Quaternion(0.0, 0.0, 0.0, 0.0), 100, 1e-4) == 0

        # Starting at q = 1.5 converges to root r1 = 1
        @test iterate_to_basin(Quaternion(1.5, 0.0, 0.0, 0.0), 100, 1e-4) == 1
        @test newton_iterate_to_basin(Quaternion(1.5, 0.0, 0.0, 0.0), 100, 1e-4) == 1
    end

    @testset "3-fold rotational symmetry in complex plane" begin
        ω = Quaternion(-0.5, sqrt(3.0) / 2.0, 0.0, 0.0) # 120° rotation
        perm = Dict(0 => 0, 1 => 2, 2 => 3, 3 => 1)
        for q in (
            Quaternion(1.3, 0.4, 0.0, 0.0),
            Quaternion(-0.7, 0.9, 0.0, 0.0),
            Quaternion(0.2, -1.1, 0.0, 0.0),
            Quaternion(-1.2, -0.3, 0.0, 0.0),
        )
            b0 = newton_iterate_to_basin(q, 100, 1e-5)
            b1 = newton_iterate_to_basin(ω * q, 100, 1e-5)
            b2 = newton_iterate_to_basin(ω * ω * q, 100, 1e-5)
            @test b1 == perm[b0]
            @test b2 == perm[b1]
        end
    end

    @testset "GPU vs CPU parity and fractal boundary dimension > 1" begin
        nf_cpu = newton_basin_field(-2.0, 2.0, -2.0, 2.0, 128, :xy, 80, 1e-4; use_gpu=false)
        nf_gpu = newton_basin_field(-2.0, 2.0, -2.0, 2.0, 128, :xy, 80, 1e-4; use_gpu=true)
        @test nf_cpu == nf_gpu

        # High-resolution Newton basin atlas for fractal boundary dimension check
        nf = newton_basin_field(-2.0, 2.0, -2.0, 2.0, 512, :xy, 100, 1e-4)
        stats = basin_statistics(nf)
        # By 3-fold symmetry, all 3 basins should have roughly equal area (~1/3 each)
        @test isapprox(stats[1], stats[2]; atol=0.05)
        @test isapprox(stats[2], stats[3]; atol=0.05)

        bdim = uncertainty_dimension(nf)
        @info "Project 06 Newton boundary fractal dimension" bdim spatial_entropy=spatial_basin_entropy(nf)
        @test bdim > 1.05

        # Basin stability in [0, 1]
        stab = basin_stability(q -> newton_iterate_to_basin(q, 80, 1e-4), nf, (-2.0, 2.0), (-2.0, 2.0); n_samples=200)
        @test 0.0 <= stab <= 1.0
    end

    @testset "Rotation basins and plotting" begin
        rf = rotation_basin_field(64)
        @test size(rf) == (64, 64)
        @test any(==(1), rf)
    end
end
