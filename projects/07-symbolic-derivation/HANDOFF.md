# Project 07 — Symbolic Quaternion Formula Derivation

## Goal
Use Symbolics.jl to derive quaternion algebraic identities (q², q³, q⁴,
commutators, anticommutators) symbolically, simplify using quaternion relations,
and compile the results to efficient StaticArrays-based numeric code.

## Packages used
`Quaternionic`, `Symbolics`, `StaticArrays`

## Implementation steps

### Phase 1 — Symbolic quaternion variables
- [ ] Create `src/symbolic_quat.jl`
- [ ] Define symbolic variables for quaternion components:
  ```julia
  using Symbolics
  @variables a b c d  # components: q = a + b*i + c*j + d*k
  ```
- [ ] Define a symbolic quaternion "struct" — either use `Num` arrays or define
  a symbolic representation:
  ```julia
  # Represent q as vector of 4 symbolic expressions
  q_sym = [a, b, c, d]  # corresponds to Quaternion(a,b,c,d)
  ```
- [ ] Note: `Quaternionic` integrates with Symbolics when you create
  `Quaternion(a,b,c,d)` where `a,b,c,d` are `Num` types. Verify this works:
  ```julia
  @variables a b c d
  q = Quaternion(a, b, c, d)
  sq = q^2  # should produce symbolic expressions for each component
  ```

### Phase 2 — Derive quaternion powers
- [ ] Create `src/derive_powers.jl`
- [ ] Compute `q²` symbolically:
  - Result should be `(a²-b²-c²-d²) + 2ab*i + 2ac*j + 2ad*k`
  - Verify against known formula
- [ ] Compute `q³ = q² * q` symbolically:
  - Expand and simplify
  - The real part: `a(a²-3b²-3c²-3d²)`
  - The i-part: `b(3a²-b²-c²-d²)`
  - The j-part: `c(3a²-b²-c²-d²)`
  - The k-part: `d(3a²-b²-c²-d²)`
  - (This is the trigonometric form: `q^n = r^n * (cos(nθ) + û sin(nθ))`)
- [ ] Compute `q⁴ = (q²)²` symbolically:
  - Pattern emerges: `q^n = r^n * (T_n(a/r) + û * U_{n-1}(a/r))`
  - Where T_n and U_{n-1} are Chebyshev polynomials
- [ ] Compute commutator `[q, p] = q*p - p*q` symbolically:
  - Define `@variables pa pb pc pd` for `p = pa + pb*i + pc*j + pd*k`
  - Compute `q*p - p*q` → the real part is zero, the imaginary part is
    `2 * |imag(q) × imag(p)|` (pure 3D vector cross product)
  - Verify: `[q, p] = 2 * (q_vec × p_vec)` where q_vec = (b,c,d)

### Phase 3 — Symbolic simplification with quaternion rules
- [ ] Create `src/simplify_quat.jl`
- [ ] Define quaternion multiplication rules for Symbolics:
  - `i² = j² = k² = -1`
  - `ij = k`, `jk = i`, `ki = j`
  - `ji = -k`, `kj = -i`, `ik = -j`
- [ ] Implement these as `Symbolics.@rule` or as substitution rules:
  ```julia
  rule_i2 = @rule i^2 => -1
  rule_ij = @rule i*j => k
  # ...
  ```
- [ ] Apply rules recursively to simplify complex quaternion expressions
- [ ] Function `simplify_quaternion(expr::Num) -> Num`
  - Apply all quaternion identities
  - Use `Symbolics.simplify_fractions` and `expand_derivatives`
  - Collect real, i, j, k coefficients

### Phase 4 — Code generation
- [ ] Create `src/generate_code.jl`
- [ ] Function `buildfunc(expr::Num) -> Function`
  - Use `Symbolics.build_function(expr, [a,b,c,d])`
  - This generates Julia code that evaluates the expression efficiently
  - Example:
    ```julia
    expr = (a + b*i_sym + c*j_sym + d*k_sym)^2
    f = build_function(expr, [a,b,c,d])
    # f now takes (a,b,c,d) and returns the squared quaternion components
    ```
- [ ] Generate specialized functions:
  - `quat_square_components(a,b,c,d)` — returns tuple (real, i, j, k)
  - `quat_cube_components(a,b,c,d)` — returns tuple
  - `quat_norm_squared(a,b,c,d)` — returns `a²+b²+c²+d²`

### Phase 5 — Compile to StaticArrays
- [ ] Create `src/static_compile.jl`
- [ ] Function `generate_static_quat_code()`
  - Take the generated expressions and wrap them in a StaticArrays-compatible
    function:
    ```julia
    function fast_square(q::SVector{4,Float64})::SVector{4,Float64}
        a, b, c, d = q[1], q[2], q[3], q[4]
        return SVector{4,Float64}(
            a*a - b*b - c*c - d*d,   # real
            2.0*a*b,                   # i
            2.0*a*c,                   # j
            2.0*a*d                    # k
        )
    end
    ```
  - This should be `@inbounds` and `@fastmath` compatible
  - Verify the generated code compiles to efficient SIMD instructions by
    checking `@code_native fast_square(rand(SVector{4,Float64}))`

### Phase 6 — Benchmark and compare
- [ ] Create `src/compare_symbolic.jl`
- [ ] Benchmark 3 approaches:
  1. `Quaternionic.Quaternion` arithmetic (the library)
  2. Symbolic-generated code via `build_function`
  3. Hand-optimized StaticArrays code
- [ ] Function `benchmark_comparison(n_iter = 1_000_000)`:
  - Time `q^2` for all three approaches
  - Time `q^3` for all three approaches
  - Report allocations (StaticArrays versions should allocate zero heap)
  - Plot results with `GLMakie.barplot`

### Phase 7 — Derive advanced formulas
- [ ] Create `src/advanced_derivations.jl`
- [ ] Derive the Möbius transformation in quaternion form:
  `f(q) = (a*q + b) * (c*q + d)^{-1}`
  Symbolically expand numerator and denominator, find conditions for fixed points.
- [ ] Derive the distance estimator formula for general polynomial `f(q)`:
  - Compute `J = ∂f/∂q` symbolically
  - Derive `|q_n| * log|q_n| / |J_n|`
  - Generate optimized code for a specific `f`
- [ ] Derive quaternion spherical coordinates:
  `q = r * exp(θ*û)` where `û` is a pure unit quaternion
  - Symbolically expand `exp(θ * (b*i + c*j + d*k))`
  - Verify it equals `cos(θ) + sin(θ) * (b*i + c*j + d*k) / √(b²+c²+d²)`

### Phase 8 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, Symbolics, StaticArrays
  include("src/symbolic_quat.jl")
  include("src/derive_powers.jl")
  include("src/simplify_quat.jl")
  include("src/generate_code.jl")
  include("src/static_compile.jl")
  include("src/compare_symbolic.jl")
  include("src/advanced_derivations.jl")

  # Demonstrate full pipeline
  full_demo()
  ```

## Expected output
A REPL session showing symbolic derivation steps (pretty-printed quaternion
expressions), followed by generated Julia source code, followed by benchmark
results showing that the StaticArrays version is allocation-free and competitive
with the library code. A bar chart comparing allocation counts and runtimes.

## Edge cases
- Symbolic expressions can grow combinatorially for high powers. Use
  `Symbolics.simplify` aggressively.
- `build_function` may generate expressions with unnecessary parentheses —
  the compiler cleans them up, but the generated code may look messy.
- Symbolic `i`, `j`, `k` conflict with Julia's `im` and with loop variables.
  Use explicit names like `i_sym`, `j_sym`, `k_sym`.
- The symbolic quaternion multiplication must handle the non-commutative
  algebra — make sure `Symbolics` doesn't reorder terms.

## Testing
- [ ] Verify `q²` symbolic formula by substituting numeric values and comparing
  against `Quaternionic.Quaternion` arithmetic
- [ ] Verify `q³` matches both `q²*q` and `q*q²` (should be equal)
- [ ] Check that `simplify_quaternion` reduces `i*j*k` to `-1`
- [ ] Check that the generated `fast_square` produces identical results to
  `Quaternionic.Quaternion^2` for 1000 random inputs (within 1e-15)
- [ ] Verify zero allocations for `fast_square` and `fast_cube`:
  `@allocated fast_square(q) == 0`
