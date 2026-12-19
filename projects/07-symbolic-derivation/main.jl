using Quaternionic
using Quaternionic: Quaternion
using Symbolics, StaticArrays, GLMakie, LinearAlgebra

include("src/symbolic_quat.jl")
include("src/derive_powers.jl")
include("src/simplify_quat.jl")
include("src/generate_code.jl")
include("src/static_compile.jl")
include("src/compare_symbolic.jl")
include("src/advanced_derivations.jl")

function full_demo(; headless::Bool=(get(ENV, "HEADLESS", "0") == "1"))
    println("=== Project 07 — Symbolic Quaternion Formula Derivation ===")
    d = derive_powers()
    println("q^2  = ", d.q2)
    println("q^3  = ", d.q3)
    println("q^4  = ", d.q4)
    println("[q,p] = ", d.commutator)

    ijk = simplify_quaternion(:(i_sym * j_sym * k_sym))
    println("simplify(i*j*k) = ", ijk)

    sc = generate_static_quat_code()
    println("\nGenerated StaticArrays code (SIMD verified = $(sc.has_simd)):")
    println(sc.square_source)

    out_dir = joinpath(@__DIR__, "output")
    mkpath(out_dir)
    bench = benchmark_comparison(500_000; save_path=joinpath(out_dir, "symbolic_benchmark.png"), show_window=false)

    de2 = derive_polynomial_de(2)
    println("Symbolic Jacobian of q^2 + c:\n", de2.jacobian_sym)
    sph = derive_spherical_exponential()
    println("exp(θ û) = ", sph.exp_formula)

    if !headless
        screen = display(bench.fig)
        !isinteractive() && wait(screen)
    end
    return (powers=d, static=sc, bench=bench, de=de2, spherical=sph)
end

if abspath(PROGRAM_FILE) == @__FILE__
    full_demo()
end
