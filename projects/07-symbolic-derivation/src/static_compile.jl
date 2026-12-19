using StaticArrays
using Symbolics
using InteractiveUtils

"""
    fast_square(q::SVector{4,Float64}) -> SVector{4,Float64}

Allocation-free, SIMD-friendly StaticArrays quaternion squaring derived from symbolic expansion.
"""
@inline @fastmath function fast_square(q::SVector{4,Float64})::SVector{4,Float64}
    @inbounds begin
        a = q[1]; b = q[2]; c = q[3]; d = q[4]
        two_a = 2.0 * a
        return SVector{4,Float64}(
            a * a - b * b - c * c - d * d,
            two_a * b,
            two_a * c,
            two_a * d,
        )
    end
end

"""
    fast_cube(q::SVector{4,Float64}) -> SVector{4,Float64}

Allocation-free, SIMD-friendly StaticArrays quaternion cubing derived from symbolic expansion:
`q^3 = a*(a^2 - 3*v2) + (3*a^2 - v2) * (b*i + c*j + d*k)` where `v2 = b^2 + c^2 + d^2`.
"""
@inline @fastmath function fast_cube(q::SVector{4,Float64})::SVector{4,Float64}
    @inbounds begin
        a = q[1]; b = q[2]; c = q[3]; d = q[4]
        a2 = a * a
        v2 = b * b + c * c + d * d
        imag_scale = 3.0 * a2 - v2
        return SVector{4,Float64}(
            a * (a2 - 3.0 * v2),
            b * imag_scale,
            c * imag_scale,
            d * imag_scale,
        )
    end
end

"""
    fast_mul(p::SVector{4,Float64}, q::SVector{4,Float64}) -> SVector{4,Float64}

Allocation-free StaticArrays Hamilton product.
"""
@inline @fastmath function fast_mul(p::SVector{4,Float64}, q::SVector{4,Float64})::SVector{4,Float64}
    @inbounds begin
        a1 = p[1]; b1 = p[2]; c1 = p[3]; d1 = p[4]
        a2 = q[1]; b2 = q[2]; c2 = q[3]; d2 = q[4]
        return SVector{4,Float64}(
            a1*a2 - b1*b2 - c1*c2 - d1*d2,
            a1*b2 + b1*a2 + c1*d2 - d1*c2,
            a1*c2 - b1*d2 + c1*a2 + d1*b2,
            a1*d2 + b1*c2 - c1*b2 + d1*a2,
        )
    end
end

"""
    generate_static_quat_code() -> NamedTuple

Generate StaticArrays Julia source code from the symbolically derived quaternion power
expressions, and inspect the native assembly of `fast_square` for SIMD vectorization.
"""
function generate_static_quat_code()
    d = derive_powers()
    q2 = d.q2
    q3 = d.q3

    sq_src = """
    @inline @fastmath function generated_fast_square(q::SVector{4,Float64})::SVector{4,Float64}
        @inbounds begin
            a, b, c, d = q[1], q[2], q[3], q[4]
            return SVector{4,Float64}(
                $(q2.r),
                $(q2.i),
                $(q2.j),
                $(q2.k),
            )
        end
    end
    """

    cb_src = """
    @inline @fastmath function generated_fast_cube(q::SVector{4,Float64})::SVector{4,Float64}
        @inbounds begin
            a, b, c, d = q[1], q[2], q[3], q[4]
            return SVector{4,Float64}(
                $(q3.r),
                $(q3.i),
                $(q3.j),
                $(q3.k),
            )
        end
    end
    """

    native_asm = sprint(io -> InteractiveUtils.code_native(io, fast_square, (SVector{4,Float64},); debuginfo=:none))
    has_simd = occursin(r"xmm|ymm|zmm|vmul|vadd|vsub|mulsd|addsd"i, native_asm)

    return (
        square_source=sq_src,
        cube_source=cb_src,
        native_asm=native_asm,
        has_simd=has_simd,
    )
end
