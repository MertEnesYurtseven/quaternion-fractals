using Quaternionic: Quaternion
using Symbolics
using StaticArrays

"""
    SymQuat

Symbolic quaternion with 4 `Symbolics.Num` components `(r, i, j, k)` preserving exact
non-commutative Hamilton multiplication without term reordering.
"""
struct SymQuat
    r::Num
    i::Num
    j::Num
    k::Num
end

SymQuat(r, i, j, k) = SymQuat(Num(r), Num(i), Num(j), Num(k))
SymQuat(q::Quaternion) = SymQuat(Num(q[1]), Num(q[2]), Num(q[3]), Num(q[4]))

Base.getindex(q::SymQuat, idx::Int) = idx == 1 ? q.r : idx == 2 ? q.i : idx == 3 ? q.j : idx == 4 ? q.k : throw(BoundsError(q, idx))
Base.collect(q::SymQuat) = Num[q.r, q.i, q.j, q.k]
to_quaternion(q::SymQuat) = Quaternion(q.r, q.i, q.j, q.k)

const ONE_QUAT = SymQuat(1, 0, 0, 0)
const I_QUAT   = SymQuat(0, 1, 0, 0)
const J_QUAT   = SymQuat(0, 0, 1, 0)
const K_QUAT   = SymQuat(0, 0, 0, 1)

Base.:+(p::SymQuat, q::SymQuat) = SymQuat(p.r + q.r, p.i + q.i, p.j + q.j, p.k + q.k)
Base.:-(p::SymQuat, q::SymQuat) = SymQuat(p.r - q.r, p.i - q.i, p.j - q.j, p.k - q.k)
Base.:-(q::SymQuat) = SymQuat(-q.r, -q.i, -q.j, -q.k)
Base.:*(s::Union{Real,Num}, q::SymQuat) = SymQuat(s * q.r, s * q.i, s * q.j, s * q.k)
Base.:*(q::SymQuat, s::Union{Real,Num}) = s * q
Base.:/(q::SymQuat, s::Union{Real,Num}) = SymQuat(q.r / s, q.i / s, q.j / s, q.k / s)

function Base.:*(p::SymQuat, q::SymQuat)::SymQuat
    return SymQuat(
        p.r * q.r - p.i * q.i - p.j * q.j - p.k * q.k,
        p.r * q.i + p.i * q.r + p.j * q.k - p.k * q.j,
        p.r * q.j - p.i * q.k + p.j * q.r + p.k * q.i,
        p.r * q.k + p.i * q.j - p.j * q.i + p.k * q.r,
    )
end

Base.conj(q::SymQuat) = SymQuat(q.r, -q.i, -q.j, -q.k)
Base.abs2(q::SymQuat) = q.r^2 + q.i^2 + q.j^2 + q.k^2
Base.inv(q::SymQuat) = conj(q) / abs2(q)

function Base.:^(q::SymQuat, n::Integer)::SymQuat
    n == 0 && return ONE_QUAT
    n < 0 && return inv(q)^(-n)
    res = ONE_QUAT
    base = q
    k = n
    while k > 0
        if isodd(k)
            res = res * base
        end
        k >>= 1
        if k > 0
            base = base * base
        end
    end
    return res
end

function Base.show(io::IO, q::SymQuat)
    print(io, "(", q.r, ") + (", q.i, ")i + (", q.j, ")j + (", q.k, ")k")
end

"""
    symbolic_quaternion_vars() -> NamedTuple

Create standard symbolic quaternion variables `q = a + b*i + c*j + d*k` and
`p = pa + pb*i + pc*j + pd*k` as both `Quaternionic.Quaternion{Num}` and `SymQuat`.
"""
function symbolic_quaternion_vars()
    @variables a b c d pa pb pc pd
    q_quat = Quaternion(a, b, c, d)
    p_quat = Quaternion(pa, pb, pc, pd)
    q_sym = SymQuat(a, b, c, d)
    p_sym = SymQuat(pa, pb, pc, pd)
    return (
        a=a, b=b, c=c, d=d,
        pa=pa, pb=pb, pc=pc, pd=pd,
        q_vars=[a, b, c, d],
        p_vars=[pa, pb, pc, pd],
        q_quat=q_quat,
        p_quat=p_quat,
        q_sym=q_sym,
        p_sym=p_sym,
    )
end
