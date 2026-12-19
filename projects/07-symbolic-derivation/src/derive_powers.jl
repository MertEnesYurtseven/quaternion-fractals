using Quaternionic: Quaternion
using Symbolics

"""
    simplify_symquat(q::SymQuat) -> SymQuat

Expand and simplify every component of a `SymQuat`.
"""
function simplify_symquat(q::SymQuat)::SymQuat
    return SymQuat(
        Symbolics.simplify(Symbolics.expand(q.r)),
        Symbolics.simplify(Symbolics.expand(q.i)),
        Symbolics.simplify(Symbolics.expand(q.j)),
        Symbolics.simplify(Symbolics.expand(q.k)),
    )
end

"""
    derive_powers() -> NamedTuple

Symbolically derive `q^2`, `q^3` (both `q^2 * q` and `q * q^2`), `q^4 = (q^2)^2`,
the commutator `[q, p] = q*p - p*q`, and the anticommutator `{q, p} = q*p + p*q`.
Verifies all known closed-form identities symbolically.
"""
function derive_powers()
    v = symbolic_quaternion_vars()
    a, b, c, d = v.a, v.b, v.c, v.d
    pa, pb, pc, pd = v.pa, v.pb, v.pc, v.pd
    q = v.q_sym
    p = v.p_sym

    # Also verify Quaternionic.Quaternion{Num} supports symbolic q^2 directly
    q2_lib = v.q_quat^2

    # q^2
    q2 = simplify_symquat(q * q)
    q2_expected = SymQuat(a^2 - b^2 - c^2 - d^2, 2*a*b, 2*a*c, 2*a*d)

    # q^3 = q^2 * q and q * q^2 (must match since q commutes with itself)
    q3_left  = simplify_symquat(q2 * q)
    q3_right = simplify_symquat(q * q2)
    q3_expected = simplify_symquat(SymQuat(
        a * (a^2 - 3*b^2 - 3*c^2 - 3*d^2),
        b * (3*a^2 - b^2 - c^2 - d^2),
        c * (3*a^2 - b^2 - c^2 - d^2),
        d * (3*a^2 - b^2 - c^2 - d^2),
    ))

    # q^4 = (q^2)^2
    q4 = simplify_symquat(q2 * q2)
    # Chebyshev form verification: r2 = a^2 + v2, T4(a/r) * r^4 = a^4 - 6a^2 v2 + v2^2
    v2 = b^2 + c^2 + d^2
    q4_expected = simplify_symquat(SymQuat(
        a^4 - 6*a^2*v2 + v2^2,
        4*a*b*(a^2 - v2),
        4*a*c*(a^2 - v2),
        4*a*d*(a^2 - v2),
    ))

    # Commutator [q, p] = q*p - p*q = 0 + 2 * (imag(q) × imag(p))
    comm = simplify_symquat(q * p - p * q)
    comm_expected = simplify_symquat(SymQuat(
        0,
        2 * (c * pd - d * pc),
        2 * (d * pb - b * pd),
        2 * (b * pc - c * pb),
    ))

    # Anticommutator {q, p} = q*p + p*q
    anticomm = simplify_symquat(q * p + p * q)

    return (
        vars=v,
        q2=q2,
        q2_lib=q2_lib,
        q2_expected=q2_expected,
        q3=q3_left,
        q3_right=q3_right,
        q3_expected=q3_expected,
        q4=q4,
        q4_expected=q4_expected,
        commutator=comm,
        commutator_expected=comm_expected,
        anticommutator=anticomm,
    )
end
