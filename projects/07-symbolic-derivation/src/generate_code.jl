using Symbolics

"""
    buildfunc(exprs, vars) -> Function

Compile a symbolic `Num` or vector of `Num` expressions into a callable Julia function
via `Symbolics.build_function(..., expression=Val(false))`.
"""
function buildfunc(expr::Num, vars::AbstractVector{Num})
    return Symbolics.build_function(expr, vars...; expression=Val(false))
end

function buildfunc(exprs::AbstractVector{Num}, vars::AbstractVector{Num})
    f_oop, _ = Symbolics.build_function(exprs, vars...; expression=Val(false))
    return f_oop
end

"""
    generate_symbolic_functions() -> NamedTuple

Derive `q^2`, `q^3`, and `|q|^2` symbolically and compile them with `Symbolics.build_function`
into fast scalar-argument functions:
- `quat_square_components(a, b, c, d) -> NTuple{4,Float64}`
- `quat_cube_components(a, b, c, d) -> NTuple{4,Float64}`
- `quat_norm_squared(a, b, c, d) -> Float64`
Also returns the generated Julia code expressions for inspection.
"""
function generate_symbolic_functions()
    d = derive_powers()
    vars = d.vars.q_vars

    sq_exprs = collect(d.q2)
    cb_exprs = collect(d.q3)
    n2_expr  = Symbolics.simplify(abs2(d.vars.q_sym))

    sq_code = Symbolics.build_function(sq_exprs, vars...; expression=Val(true))[1]
    cb_code = Symbolics.build_function(cb_exprs, vars...; expression=Val(true))[1]
    n2_code = Symbolics.build_function(n2_expr, vars...; expression=Val(true))

    sq_fn_raw = buildfunc(sq_exprs, vars)
    cb_fn_raw = buildfunc(cb_exprs, vars)
    n2_fn_raw = buildfunc(n2_expr, vars)

    quat_square_components(a, b, c, d) = Tuple(sq_fn_raw(a, b, c, d))
    quat_cube_components(a, b, c, d)   = Tuple(cb_fn_raw(a, b, c, d))
    quat_norm_squared(a, b, c, d)      = n2_fn_raw(a, b, c, d)

    return (
        quat_square_components=quat_square_components,
        quat_cube_components=quat_cube_components,
        quat_norm_squared=quat_norm_squared,
        sq_code=sq_code,
        cb_code=cb_code,
        n2_code=n2_code,
    )
end
