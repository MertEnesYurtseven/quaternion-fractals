using Quaternionic: Quaternion
using Symbolics
using StaticArrays
using LinearAlgebra

"""
    derive_mobius_transformation() -> NamedTuple

Symbolically derive the quaternion Möbius transformation `f(q) = (A*q + B) * (C*q + D)^{-1}`
and its fixed-point equation `q*C*q + q*D - A*q - B = 0` in component form.
"""
function derive_mobius_transformation()
    @variables qa qb qc qd
    @variables aa ab ac ad  ba bb bc bd  ca cb cc cd  da db dc dd
    q = SymQuat(qa, qb, qc, qd)
    A = SymQuat(aa, ab, ac, ad)
    B = SymQuat(ba, bb, bc, bd)
    C = SymQuat(ca, cb, cc, cd)
    D = SymQuat(da, db, dc, dd)

    num = A * q + B
    den = C * q + D
    den_norm2 = abs2(den)
    # f(q) = num * conj(den) / |den|^2
    num_times_conj_den = num * conj(den)
    # Fixed point condition: f(q) = q <=> A*q + B = q*(C*q + D) <=> q*C*q + q*D - A*q - B = 0
    fixed_point_residual = q * C * q + q * D - A * q - B

    return (
        numerator=num,
        denominator=den,
        denominator_norm2=den_norm2,
        transformed_numerator=num_times_conj_den,
        fixed_point_residual=fixed_point_residual,
    )
end

"""
    derive_polynomial_de(degree::Int=2) -> NamedTuple

Symbolically compute the 4×4 Jacobian `J = ∂(q^degree + c)/∂q` using `Symbolics.jacobian`,
derive the symbolic distance estimator formula `|q| * log|q| / ||J||_F`, and compile a
fast callable Jacobian function via `Symbolics.build_function`.
"""
function derive_polynomial_de(degree::Int=2)
    @variables a b c d ca cb cc cd
    q = SymQuat(a, b, c, d)
    cq = SymQuat(ca, cb, cc, cd)
    f_q = simplify_symquat(q^degree + cq)
    f_vec = collect(f_q)
    J = Symbolics.simplify.(Symbolics.jacobian(f_vec, [a, b, c, d]))

    # Compile Jacobian evaluator
    J_fn_raw, _ = Symbolics.build_function(J, a, b, c, d; expression=Val(false))
    r_sym = sqrt(f_q.r^2 + f_q.i^2 + f_q.j^2 + f_q.k^2)
    j_frob = sqrt(sum(x^2 for x in J))
    de_expr = 0.5 * r_sym * log(r_sym) / (j_frob / 2)

    return (
        degree=degree,
        f_q=f_q,
        jacobian_sym=J,
        jacobian_fn=J_fn_raw,
        de_expr=de_expr,
    )
end

"""
    derive_spherical_exponential() -> NamedTuple

Symbolically derive and verify the quaternion Euler / spherical exponential identity:
`exp(θ * û) = cos(θ) + sin(θ) * (b*i + c*j + d*k) / sqrt(b^2 + c^2 + d^2)`
where `û = (b*i + c*j + d*k) / sqrt(b^2 + c^2 + d^2)` satisfies `û^2 = -1`.
"""
function derive_spherical_exponential()
    @variables θ b c d
    vnorm = sqrt(b^2 + c^2 + d^2)
    u_hat = SymQuat(0, b / vnorm, c / vnorm, d / vnorm)

    # Verify symbolically that u_hat^2 == -1 (real part = -(b^2+c^2+d^2)/(b^2+c^2+d^2) = -1, imag = 0)
    u_hat_sq = simplify_symquat(u_hat * u_hat)

    # Since u_hat^2 = -1, Taylor series exp(θ u_hat) = Σ (θ^k / k!) u_hat^k
    # splits into even terms (cos θ) and odd terms (sin θ * u_hat)
    exp_sym = SymQuat(cos(θ), sin(θ) * b / vnorm, sin(θ) * c / vnorm, sin(θ) * d / vnorm)
    norm_sq_exp = Symbolics.simplify(Symbolics.expand(abs2(exp_sym)))

    return (
        u_hat=u_hat,
        u_hat_sq=u_hat_sq,
        exp_formula=exp_sym,
        norm_sq_exp=norm_sq_exp,
    )
end
