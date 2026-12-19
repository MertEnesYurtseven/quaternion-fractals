using Symbolics
using Symbolics: @rule

"""
    eval_noncomm_quat_expr(ex) -> SymQuat

Evaluate a Julia `Expr` (or symbol/number) representing a non-commutative quaternion
expression involving `i_sym`, `j_sym`, `k_sym` (or `i`, `j`, `k`) and arbitrary `Num`
or numeric coefficients, strictly preserving multiplication order!
"""
function eval_noncomm_quat_expr(ex)::SymQuat
    if ex isa SymQuat
        return ex
    elseif ex isa Number || ex isa Num
        return SymQuat(ex, 0, 0, 0)
    elseif ex isa Symbol
        if ex === :i_sym || ex === :i
            return I_QUAT
        elseif ex === :j_sym || ex === :j
            return J_QUAT
        elseif ex === :k_sym || ex === :k
            return K_QUAT
        else
            return SymQuat(Symbolics.variable(ex), 0, 0, 0)
        end
    elseif ex isa Expr && ex.head === :call
        op = ex.args[1]
        args = ex.args[2:end]
        if op === :+
            acc = SymQuat(0, 0, 0, 0)
            for a in args
                acc = acc + eval_noncomm_quat_expr(a)
            end
            return acc
        elseif op === :-
            if length(args) == 1
                return -eval_noncomm_quat_expr(args[1])
            else
                return eval_noncomm_quat_expr(args[1]) - eval_noncomm_quat_expr(args[2])
            end
        elseif op === :*
            acc = ONE_QUAT
            for a in args
                acc = acc * eval_noncomm_quat_expr(a)
            end
            return acc
        elseif op === :^
            base = eval_noncomm_quat_expr(args[1])
            expn = args[2]
            expn isa Integer || throw(ArgumentError("Quaternion exponent must be an integer, got $expn"))
            return base^expn
        end
    end
    throw(ArgumentError("Unsupported quaternion expression: $ex"))
end

"""
    simplify_quaternion(q::SymQuat) -> SymQuat
    simplify_quaternion(ex::Expr) -> SymQuat
    simplify_quaternion(expr::Num, i_sym::Num, j_sym::Num, k_sym::Num) -> Num

Simplify a quaternion expression using the fundamental Hamilton identities:
`i^2 = j^2 = k^2 = -1`, `i*j = k`, `j*k = i`, `k*i = j`, `j*i = -k`, `k*j = -i`, `i*k = -j`, `i*j*k = -1`.
- For `SymQuat` or non-commutative `Expr`: preserves exact non-commutative ordering and simplifies each `(1, i, j, k)` component.
- For scalar `Symbolics.Num`: applies `Symbolics.@rule` algebraic rewrites recursively until fixed point.
"""
function simplify_quaternion(q::SymQuat)::SymQuat
    return simplify_symquat(q)
end

function simplify_quaternion(ex::Expr)::SymQuat
    return simplify_symquat(eval_noncomm_quat_expr(ex))
end

function simplify_quaternion(expr::Num, i_sym::Num, j_sym::Num, k_sym::Num)::Num
    # Apply Hamilton reduction rules using Symbolics.substitute iteratively until fixed point
    e = Symbolics.expand(expr)
    # Build reduction rules for powers and basis products
    # Note: in commutative Num, i_sym*j_sym*k_sym simplifies directly to -1,
    # and higher powers reduce via i_sym^2 => -1, j_sym^2 => -1, k_sym^2 => -1
    subs_list = [
        i_sym * j_sym * k_sym => -1,
        i_sym^2 => -1,
        j_sym^2 => -1,
        k_sym^2 => -1,
        i_sym^3 => -i_sym,
        j_sym^3 => -j_sym,
        k_sym^3 => -k_sym,
        i_sym^4 => 1,
        j_sym^4 => 1,
        k_sym^4 => 1,
        i_sym * j_sym => k_sym,
        j_sym * k_sym => i_sym,
        k_sym * i_sym => j_sym,
    ]
    prev = nothing
    for _ in 1:8
        e_next = Symbolics.simplify(Symbolics.expand(Symbolics.substitute(e, Dict(subs_list))))
        if isequal(e_next, prev)
            break
        end
        prev = e
        e = e_next
    end
    return e
end

"""
    collect_quat_components(q::SymQuat) -> NamedTuple

Collect the simplified `(real, i, j, k)` symbolic coefficients of a quaternion.
"""
function collect_quat_components(q::SymQuat)
    qs = simplify_symquat(q)
    return (real=qs.r, i=qs.i, j=qs.j, k=qs.k)
end
