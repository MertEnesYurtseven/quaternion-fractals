using Test
using Quaternionic
using Quaternionic: Quaternion
using FractalDimensions, GLMakie, CUDA, KernelAbstractions, StaticArrays

include(joinpath(@__DIR__, "..", "src", "binary_julia.jl"))
include(joinpath(@__DIR__, "..", "src", "dimension_wrapper.jl"))
include(joinpath(@__DIR__, "..", "src", "sweep.jl"))
include(joinpath(@__DIR__, "..", "src", "plot_dimension.jl"))
include(joinpath(@__DIR__, "..", "src", "convergence.jl"))

@testset "Project 03 — Fractal Dimension vs. Parameter" begin
    @testset "Unit test: c = 0 filled circle has dimension ≈ 2.0" begin
        c0 = Quaternion(0.0, 0.0, 0.0, 0.0)
        mask = binary_mask(c0, 257, (-2.0, 2.0), (-2.0, 2.0), :xy, 100)
        # Area fraction of unit disk inside [-2, 2]^2 is π / 16 ≈ 0.1963
        frac = count(mask) / length(mask)
        @test isapprox(frac, π / 16; atol=0.02)

        d_fd = compute_dimension(mask; method=:fractaldimensions)
        d_dy = compute_dimension(mask; method=:dyadic)
        @info "c = 0 disk dimension" fractaldimensions=d_fd dyadic=d_dy
        @test 1.8 <= d_fd <= 2.0
        @test 1.8 <= d_dy <= 2.0
    end

    @testset "Unit test: c = -2 real-line segment [-2, 2] has dimension ≈ 1.0" begin
        cm2 = Quaternion(-2.0, 0.0, 0.0, 0.0)
        # Odd grid size ensures y = 0 row is sampled directly
        mask = binary_mask(cm2, 257, (-2.0, 2.0), (-2.0, 2.0), :xy, 100)
        @test count(mask) >= 200
        d_fd = compute_dimension(mask; method=:fractaldimensions)
        d_dy = compute_dimension(mask; method=:dyadic)
        @info "c = -2 segment dimension" fractaldimensions=d_fd dyadic=d_dy
        @test 0.85 <= d_fd <= 1.15
        @test 0.85 <= d_dy <= 1.15
    end

    @testset "Edge cases: empty mask and full mask" begin
        c_far = Quaternion(5.0, 0.0, 0.0, 0.0)
        m_empty = binary_mask(c_far, 64, (-2.0, 2.0), (-2.0, 2.0), :xy, 50)
        @test count(m_empty) == 0
        @test isnan(compute_dimension(m_empty))

        m_full = trues(64, 64)
        @test compute_dimension(m_full) == 2.0
    end

    @testset "Parameter sweeps and bounds D ∈ [0, 2]" begin
        rs, dims_real = sweep_real_axis(; n=15, grid_size=129, max_iter=80, verbose=false)
        valid_real = filter(isfinite, dims_real)
        @test !isempty(valid_real)
        @test all(d -> 0.0 <= d <= 2.0, valid_real)

        thetas, dims_border = sweep_complex_border(; n=10, grid_size=129, max_iter=80, verbose=false)
        valid_border = filter(isfinite, dims_border)
        @test !isempty(valid_border)
        @test all(d -> 0.0 <= d <= 2.0, valid_border)

        ts, dims_arc = sweep_boundary_arc(; n=10, grid_size=129, max_iter=80, verbose=false)
        valid_arc = filter(isfinite, dims_arc)
        @test !isempty(valid_arc)
        @test all(d -> 0.0 <= d <= 2.0, valid_arc)
    end

    @testset "Convergence and plotting" begin
        out_dir = joinpath(@__DIR__, "..", "output")
        conv = check_convergence(Quaternion(0.0, 0.0, 0.0, 0.0), [65, 129, 257];
            max_iter=80, save_path=joinpath(out_dir, "test_convergence.png"), show_window=false)
        @test all(d -> isfinite(d) && 1.7 <= d <= 2.0, conv.dims)
        @test isfile(joinpath(out_dir, "test_convergence.png"))
        rm(joinpath(out_dir, "test_convergence.png"))
    end
end
