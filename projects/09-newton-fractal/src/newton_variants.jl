using Quaternionic: Quaternion
using ForwardDiff
using StaticArrays
using LinearAlgebra
using GLMakie

"""
    newton_standard_trace(q0, f; max_iter=25, tol=1e-13) -> Tuple{Quaternion{Float64}, Vector{Float64}}

Standard Newton's method `q_{k+1} = q_k - J(q_k)^{-1} f(q_k)` returning `(q_final, residual_history)`.
"""
function newton_standard_trace(q0::Quaternion, f::Function; max_iter::Int=25, tol::Float64=1e-13)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    hist = Float64[abs(f(q))]
    for _ in 1:max_iter
        hist[end] < tol && break
        q = newton_step_autodiff(q; f=f)
        !isfinite(abs2(q)) && break
        push!(hist, abs(f(q)))
    end
    return q, hist
end

"""
    newton_damped_trace(q0, f; alpha=0.6, max_iter=40, tol=1e-13)

Damped Newton's method `q_{k+1} = q_k - α * J(q_k)^{-1} f(q_k)` with `α ∈ (0, 1]`.
"""
function newton_damped_trace(q0::Quaternion, f::Function; alpha::Float64=0.6, max_iter::Int=40, tol::Float64=1e-13)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    hist = Float64[abs(f(q))]
    for _ in 1:max_iter
        hist[end] < tol && break
        J = jacobian_forwarddiff(f, q)
        abs(det(J)) < 1e-12 && break
        delta = J \ q_to_sv(f(q))
        q = q - alpha * sv_to_q(delta)
        !isfinite(abs2(q)) && break
        push!(hist, abs(f(q)))
    end
    return q, hist
end

"""
    newton_broyden_trace(q0, f; max_iter=40, tol=1e-13)

Quasi-Newton Broyden's method: initializes `B_0 = J(q_0)` once via ForwardDiff, then
updates `B_k` with rank-1 secant updates without recomputing Jacobians.
"""
function newton_broyden_trace(q0::Quaternion, f::Function; max_iter::Int=40, tol::Float64=1e-13)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    fv = q_to_sv(f(q))
    B = Matrix{Float64}(jacobian_forwarddiff(f, q))
    hist = Float64[norm(fv)]
    for _ in 1:max_iter
        hist[end] < tol && break
        abs(det(B)) < 1e-12 && break
        s = -(B \ fv)
        q_next = q + sv_to_q(s)
        !isfinite(abs2(q_next)) && break
        fv_next = q_to_sv(f(q_next))
        y = fv_next - fv
        s2 = dot(s, s)
        if s2 > 1e-24
            B = B + ((y - B * s) * s') / s2
        end
        q = q_next
        fv = fv_next
        push!(hist, norm(fv))
    end
    return q, hist
end

"""
    halley_step_autodiff(q::Quaternion, f::Function) -> Quaternion{Float64}

4D quaternion Halley's method (cubic convergence) using nested ForwardDiff:
1. `s = J(q)^{-1} f(q)`
2. Compute directional derivative of the Jacobian along `s`: `H_s = (d/dt)|_{t=0} J(q + t*s)`
3. Solve `(J(q) - 0.5 * H_s) * Δ = f(q)` and update `q_{k+1} = q_k - Δ`.
"""
function halley_step_autodiff(q::Quaternion, f::Function)::Quaternion{Float64}
    q_sv = q_to_sv(q)
    f_vec(x) = begin
        r = f(Quaternion(x[1], x[2], x[3], x[4]))
        SVector(r[1], r[2], r[3], r[4])
    end
    J = ForwardDiff.jacobian(f_vec, q_sv)
    abs(det(J)) < 1e-12 && return Quaternion(NaN, NaN, NaN, NaN)
    fv = f_vec(q_sv)
    s = J \ fv

    # Directional derivative of J along s via nested ForwardDiff.derivative
    H_s = ForwardDiff.derivative(t -> ForwardDiff.jacobian(f_vec, q_sv + t * s), 0.0)
    M = J - 0.5 * H_s
    abs(det(M)) < 1e-12 && return q - sv_to_q(s)
    delta = M \ fv
    return q - sv_to_q(delta)
end

function newton_halley_trace(q0::Quaternion, f::Function; max_iter::Int=20, tol::Float64=1e-13)
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    hist = Float64[abs(f(q))]
    for _ in 1:max_iter
        hist[end] < tol && break
        q = halley_step_autodiff(q, f)
        !isfinite(abs2(q)) && break
        push!(hist, abs(f(q)))
    end
    return q, hist
end

"""
    compare_convergence_rates(q0::Quaternion; f=q->f_poly_qn(q, 3), max_iter=25, save_path=nothing, show_window=false)

Compare convergence rates `|f(q_n)|` vs. iteration `n` for Standard Newton, Damped Newton,
Broyden Quasi-Newton, and Halley's method (cubic convergence), and plot on a semi-log chart.
"""
function compare_convergence_rates(
    q0::Quaternion;
    f::Function=q -> f_poly_qn(q, 3),
    max_iter::Int=25,
    save_path::Union{Nothing,AbstractString}=nothing,
    show_window::Bool=false
)
    q_std, h_std = newton_standard_trace(q0, f; max_iter=max_iter)
    q_dmp, h_dmp = newton_damped_trace(q0, f; alpha=0.65, max_iter=max_iter)
    q_bro, h_bro = newton_broyden_trace(q0, f; max_iter=max_iter)
    q_hal, h_hal = newton_halley_trace(q0, f; max_iter=max_iter)

    fig = Figure(size=(860, 520))
    ax = Axis(
        fig[1, 1];
        title="Quaternion Root-Finding Convergence Comparison (q0 = $(round(q0[1];digits=2)) + $(round(q0[2];digits=2))i + $(round(q0[3];digits=2))j)",
        xlabel="Iteration n",
        ylabel="log10(|f(q_n)|)"
    )

    floor_log(v) = log10(max(v, 1e-16))
    lines!(ax, 0:(length(h_std)-1), floor_log.(h_std); linewidth=2.5, label="Standard Newton (quadratic)")
    lines!(ax, 0:(length(h_hal)-1), floor_log.(h_hal); linewidth=2.5, label="Halley's Method (cubic)")
    lines!(ax, 0:(length(h_bro)-1), floor_log.(h_bro); linewidth=2.0, linestyle=:dash, label="Broyden Quasi-Newton")
    lines!(ax, 0:(length(h_dmp)-1), floor_log.(h_dmp); linewidth=2.0, linestyle=:dot, label="Damped Newton (α=0.65)")
    axislegend(ax; position=:rt)

    if save_path !== nothing
        mkpath(dirname(save_path))
        save(save_path, fig)
    end
    if show_window
        display(fig)
    end

    return (
        fig=fig,
        standard=(q=q_std, hist=h_std),
        damped=(q=q_dmp, hist=h_dmp),
        broyden=(q=q_bro, hist=h_bro),
        halley=(q=q_hal, hist=h_hal),
    )
end
