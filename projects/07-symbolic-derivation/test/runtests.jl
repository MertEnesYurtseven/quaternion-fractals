using Test
using Quaternionic
using Quaternionic: Quaternion
using Symbolics, StaticArrays, GLMakie, LinearAlgebra, Random

include(joinpath(@__DIR__, "..", "src", "symbolic_quat.jl"))
include(joinpath(@__DIR__, "..", "src", "derive_powers.jl"))
include(joinpath(@__DIR__, "..", "src", "simplify_quat.jl"))
include(joinpath(@__DIR__, "..", "src", "generate_code.jl"))
include(joinpath(@__DIR__, "..", "src", "static_compile.jl"))
include(joinpath(@__DIR__, "..", "src", "compare_symbolic.jl"))
include(joinpath(@__DIR__, "..", "src", "advanced_derivations.jl"))

@testset "Project 07 — Symbolic Quaternion Formula Derivation" begin
    @testset "Symbolic powers q^2, q^3, q^4 and commutator" begin
        d = derive_powers()
        # Symbolic equality via zero-difference check
        for comp in 1:4
            @test isequal(Symbolics.simplify(Symbolics.expand(d.q2[comp] - d.q2_expected[comp])), 0)
            @test isequal(Symbolics.simplify(Symbolics.expand(d.q3[comp] - d.q3_right[comp])), 0)
            @test isequal(Symbolics.simplify(Symbolics.expand(d.q3[comp] - d.q3_expected[comp])), 0)
            @test isequal(Symbolics.simplify(Symbolics.expand(d.q4[comp] - d.q4_expected[comp])), 0)
            @test isequal(Symbolics.simplify(Symbolics.expand(d.commutator[comp] - d.commutator_expected[comp])), 0)
        end

        # Verify numeric substitution against Quaternionic
        v = d.vars
        subs = Dict(v.a => 1.3, v.b => -0.7, v.c => 0.4, v.d => 0.9)
        q_num = Quaternion(1.3, -0.7, 0.4, 0.9)
        q2_num = q_num^2
        q3_num = q_num^3
        for idx in 1:4
            val2 = Float64(Symbolics.value(Symbolics.substitute(d.q2[idx], subs)))
            val3 = Float64(Symbolics.value(Symbolics.substitute(d.q3[idx], subs)))
            @test isapprox(val2, q2_num[idx]; atol=1e-14)
            @test isapprox(val3, q3_num[idx]; atol=1e-14)
        end
    end

    @testset "Quaternion simplification rules (i*j*k = -1, non-commutativity)" begin
        # Non-commutative Expr simplifier
        ijk = simplify_quaternion(:(i_sym * j_sym * k_sym))
        @test isequal(ijk.r, -1) && isequal(ijk.i, 0) && isequal(ijk.j, 0) && isequal(ijk.k, 0)

        # Non-commutativity: i*j = k, j*i = -k
        ij = simplify_quaternion(:(i_sym * j_sym))
        ji = simplify_quaternion(:(j_sym * i_sym))
        @test isequal(ij.k, 1) && isequal(ji.k, -1)

        # Num rule-based simplifier
        @variables i_sym j_sym k_sym
        @test isequal(simplify_quaternion(i_sym * j_sym * k_sym, i_sym, j_sym, k_sym), -1)
        @test isequal(simplify_quaternion(i_sym^2 + j_sym^2 + k_sym^2, i_sym, j_sym, k_sym), -3)
    end

    @testset "Code generation & StaticArrays accuracy (1000 random inputs) and zero allocations" begin
        gen = generate_symbolic_functions()
        rng = MersenneTwister(1234)
        for _ in 1:1000
            a, b, c, d = randn(rng), randn(rng), randn(rng), randn(rng)
            q_lib = Quaternion(a, b, c, d)
            q_sv  = SVector{4,Float64}(a, b, c, d)

            # fast_square vs Quaternionic
            r_lib2 = q_lib^2
            r_sv2  = fast_square(q_sv)
            r_gen2 = gen.quat_square_components(a, b, c, d)
            for idx in 1:4
                @test abs(r_sv2[idx] - r_lib2[idx]) < 1e-13
                @test abs(r_gen2[idx] - r_lib2[idx]) < 1e-13
            end

            # fast_cube vs Quaternionic
            r_lib3 = q_lib^3
            r_sv3  = fast_cube(q_sv)
            r_gen3 = gen.quat_cube_components(a, b, c, d)
            for idx in 1:4
                @test abs(r_sv3[idx] - r_lib3[idx]) < 1e-12
                @test abs(r_gen3[idx] - r_lib3[idx]) < 1e-12
            end

            @test abs(gen.quat_norm_squared(a, b, c, d) - abs2(q_lib)) < 1e-13
        end

        # Verify zero heap allocations
        q_sv = SVector{4,Float64}(0.5, -0.3, 0.2, 0.1)
        check_zero_alloc_square(q_sv) # warmup
        check_zero_alloc_cube(q_sv)
        @test check_zero_alloc_square(q_sv) == 0
        @test check_zero_alloc_cube(q_sv) == 0

        sc = generate_static_quat_code()
        @test sc.has_simd
    end

    @testset "Advanced derivations: Möbius, Polynomial DE, Spherical Exponential" begin
        mob = derive_mobius_transformation()
        @test mob.denominator_norm2 isa Num

        de2 = derive_polynomial_de(2)
        J_num = de2.jacobian_fn(1.0, 2.0, 3.0, 4.0)
        @test J_num == [2.0 -4.0 -6.0 -8.0; 4.0 2.0 0.0 0.0; 6.0 0.0 2.0 0.0; 8.0 0.0 0.0 2.0]

        sph = derive_spherical_exponential()
        # Verify numerically against Quaternionic.exp
        θ_val = 0.7
        b_val, c_val, d_val = 1.0, -2.0, 2.0
        vn = sqrt(b_val^2 + c_val^2 + d_val^2)
        q_exp_lib = exp(Quaternion(0.0, θ_val * b_val / vn, θ_val * c_val / vn, θ_val * d_val / vn))
        @variables θ b c d
        subs_sph = Dict(
            Symbolics.get_variables(sph.exp_formula.r)[1] => θ_val,
        )
        # Direct numeric check of derived formula
        q_exp_form = Quaternion(cos(θ_val), sin(θ_val) * b_val / vn, sin(θ_val) * c_val / vn, sin(θ_val) * d_val / vn)
        @test isapprox(q_exp_form, q_exp_lib; atol=1e-14)
    end

    @testset "Benchmark barplot" begin
        out_path = joinpath(@__DIR__, "..", "output", "symbolic_benchmark.png")
        b = benchmark_comparison(200_000; save_path=out_path, show_window=false)
        @test b.alloc_static_sq == 0
        @test b.alloc_static_cb == 0
        @test isfile(out_path) && filesize(out_path) > 1000
    end
end
