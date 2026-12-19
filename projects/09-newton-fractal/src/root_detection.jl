using Quaternionic: Quaternion

"""
    roots_of_unity(n::Int) -> Vector{Quaternion{Float64}}

Return the `n` complex `n`-th roots of unity embedded in the `(real, i)` quaternion plane.
"""
function roots_of_unity(n::Int)::Vector{Quaternion{Float64}}
    return [Quaternion(cos(2π * k / n), sin(2π * k / n), 0.0, 0.0) for k in 0:(n - 1)]
end

const ROOTS_Q3 = roots_of_unity(3)
const ROOTS_Q4 = roots_of_unity(4)

"""
    converged_to_root(q::Quaternion, roots::AbstractVector{<:Quaternion}, tol::Float64=1e-5) -> Int

Return 1-based index of the root closest to `q` if within quaternion distance `tol`, else `0`.
"""
function converged_to_root(
    q::Quaternion,
    roots::AbstractVector{<:Quaternion},
    tol::Float64=1e-5
)::Int
    tol2 = tol * tol
    best_i = 0
    best_d2 = tol2
    @inbounds for i in eachindex(roots)
        d2 = abs2(q - roots[i])
        if d2 <= best_d2
            best_d2 = d2
            best_i = i
        end
    end
    return best_i
end

"""
    newton_iterate(q0::Quaternion, max_iter::Int=100, tol::Float64=1e-6, roots=ROOTS_Q3; step_fn=newton_step_analytic, f=q->f_poly_qn(q, 3), detect_cycles=true) -> Tuple{Int, Int}

Apply `step_fn` iteratively until `|f(q)| < tol` (or converged to a root) or `max_iter`
reached. Also detects periodic 2-/3-cycles. Returns `(root_index, iterations)`.
"""
function newton_iterate(
    q0::Quaternion,
    max_iter::Int=100,
    tol::Float64=1e-6,
    roots::AbstractVector{<:Quaternion}=ROOTS_Q3;
    step_fn::Function=newton_step_analytic,
    f::Function=q -> f_poly_qn(q, 3),
    detect_cycles::Bool=true
)::Tuple{Int,Int}
    q = Quaternion(Float64(q0[1]), Float64(q0[2]), Float64(q0[3]), Float64(q0[4]))
    prev1 = Quaternion(NaN, NaN, NaN, NaN)
    prev2 = Quaternion(NaN, NaN, NaN, NaN)

    for iter in 1:max_iter
        if abs(f(q)) < tol
            idx = converged_to_root(q, roots, max(tol * 100.0, 1e-3))
            return idx, iter - 1
        end
        q_next = step_fn(q)
        if !isfinite(abs2(q_next)) || abs2(q_next) > 1e12
            return 0, iter
        end
        if detect_cycles && iter > 3 && (abs(q_next - prev1) < 1e-10 || abs(q_next - prev2) < 1e-10)
            # Trapped in periodic cycle (not a root)
            if abs(f(q_next)) >= tol
                return 0, iter
            end
        end
        prev2 = prev1
        prev1 = q
        q = q_next
    end
    idx = abs(f(q)) < tol ? converged_to_root(q, roots, max(tol * 100.0, 1e-3)) : 0
    return idx, max_iter
end
