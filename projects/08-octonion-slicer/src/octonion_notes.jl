using Octonions

"""
    FANO_LINES

Oriented lines `(a, b, c)` of the Fano plane corresponding to `Octonions.jl`'s multiplication
convention where `e_a * e_b = +e_c` (cyclically) and `e_b * e_a = -e_c`.
"""
const FANO_LINES = (
    (1, 2, 3),
    (1, 4, 7),
    (1, 6, 5),
    (2, 4, 6),
    (2, 7, 5),
    (3, 5, 4),
    (3, 7, 6),
)

"""
    octonion_basis() -> Vector{OctonionF64}

Return the 8 basis units `[1, e1, e2, e3, e4, e5, e6, e7]` of the octonion algebra `𝕆`.
"""
function octonion_basis()::Vector{OctonionF64}
    return [Octonion(ntuple(j -> j == i ? 1.0 : 0.0, 8)...) for i in 1:8]
end

"""
    octonion_associator(x::Octonion, y::Octonion, z::Octonion) -> Octonion

Compute the associator `[x, y, z] = (x * y) * z - x * (y * z)`.
Vanishes identically for quaternions and for any two-element subalgebra of octonions
(Artin's theorem / alternativity), but is non-zero for general triples of octonions.
"""
@inline octonion_associator(x::Octonion, y::Octonion, z::Octonion) = (x * y) * z - x * (y * z)

"""
    octonion_commutator(x::Octonion, y::Octonion) -> Octonion

Compute `[x, y] = x * y - y * x`.
"""
@inline octonion_commutator(x::Octonion, y::Octonion) = x * y - y * x

"""
    octonion_components(o::Octonion) -> NTuple{8,Float64}

Extract all 8 real components `(s, v1, v2, v3, v4, v5, v6, v7)` of an `Octonion`.
"""
@inline octonion_components(o::Octonion) = (
    Float64(o.s), Float64(o.v1), Float64(o.v2), Float64(o.v3),
    Float64(o.v4), Float64(o.v5), Float64(o.v6), Float64(o.v7),
)
