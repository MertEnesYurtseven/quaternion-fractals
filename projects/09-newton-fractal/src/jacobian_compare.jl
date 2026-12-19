using Quaternionic: Quaternion
using LinearAlgebra
using Random

"""
    compare_newton(q0::Quaternion, roots=ROOTS_Q3, max_iter::Int=100; n::Int=3, tol::Float64=1e-8)

Compare analytic vs. ForwardDiff Newton iterations starting from `q0`.
Returns `(root_analytic, iters_analytic, root_autodiff, iters_autodiff, jac_err)`.
"""
function compare_newton(
    q0::Quaternion,
    roots::Union{Nothing,AbstractVector{<:Quaternion}}=nothing,
    max_iter::Int=100;
    n::Int=3,
    tol::Float64=1e-8
)
    roots_use = roots === nothing ? roots_of_unity(n) : roots
    f = q -> f_poly_qn(q, n)
    Ja = analytic_jacobian_qn(q0, n)
    Jd = jacobian_forwarddiff(f, q0)
    jac_err = opnorm(Ja - Jd, Inf)

    ra, ia = newton_iterate(q0, max_iter, tol, roots_use; step_fn=q -> newton_step_analytic(q; n=n), f=f)
    rd, id = newton_iterate(q0, max_iter, tol, roots_use; step_fn=q -> newton_step_autodiff(q; f=f), f=f)
    return (
        root_analytic=ra,
        iters_analytic=ia,
        root_autodiff=rd,
        iters_autodiff=id,
        jac_err=jac_err,
        same_root=(ra == rd),
        iter_diff=abs(ia - id),
    )
end

"""
    benchmark_jacobians(; n_steps::Int=10_000, n::Int=3)

Benchmark `n_steps` Newton steps using the analytic Jacobian vs. ForwardDiff Jacobian.
"""
function benchmark_jacobians(; n_steps::Int=10_000, n::Int=3)
    rng = MersenneTwister(99)
    qs = [Quaternion(randn(rng), randn(rng), randn(rng), randn(rng)) for _ in 1:256]
    f = q -> f_poly_qn(q, n)

    # Warmup
    newton_step_analytic(qs[1]; n=n)
    newton_step_autodiff(qs[1]; f=f)

    t_analytic = @elapsed begin
        acc = 0.0
        for k in 1:n_steps
            r = newton_step_analytic(qs[(k & 255) + 1]; n=n)
            acc += real(r)
        end
        acc
    end

    t_autodiff = @elapsed begin
        acc = 0.0
        for k in 1:n_steps
            r = newton_step_autodiff(qs[(k & 255) + 1]; f=f)
            acc += real(r)
        end
        acc
    end

    @info "Project 09 Jacobian benchmark ($n_steps steps)" analytic_ms=round(t_analytic*1000;digits=2) autodiff_ms=round(t_autodiff*1000;digits=2) ratio=round(t_autodiff / max(t_analytic, 1e-9); digits=2)
    return (t_analytic=t_analytic, t_autodiff=t_autodiff, ratio=t_autodiff / max(t_analytic, 1e-9))
end
