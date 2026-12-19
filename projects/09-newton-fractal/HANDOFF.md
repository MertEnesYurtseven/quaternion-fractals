# Project 09 — Quaternion Newton Fractal with Autodiff

## Goal
Solve `f(q) = q³ - 1 = 0` (or `q⁴ - 1 = 0`, or `exp(q) - 1 = 0`) using
Newton's method in quaternion space. Use ForwardDiff for the Jacobian at each
step. Color by which root is found. Visualize the 4D basin structure as 3D
slices.

## Packages used
`Quaternionic`, `ForwardDiff`, `GLMakie`

## Implementation steps

### Phase 1 — Newton's method in quaternion space
- [ ] Create `src/newton_step.jl`
- [ ] Newton iteration: `q_{n+1} = q_n - J^{-1} * f(q_n)`
  - `J` is the 4×4 Jacobian matrix of `f` at `q_n`
  - `f(q_n)` is treated as a 4-vector (the 4 components of the quaternion)
  - `J^{-1} * f` means solving the 4×4 linear system
- [ ] For `f(q) = q³ - 1`:
  - Know the analytic Jacobian: `D[h] = q²*h + q*h*q + h*q²` (verify by
    expanding `(q+h)³ - q³` and keeping linear terms in `h`)
  - Hand-code this for baseline and verification

### Phase 2 — ForwardDiff-powered Newton
- [ ] Create `src/forwarddiff_newton.jl`
- [ ] Define the quaternion-valued function to find roots of:
  ```julia
  function f(q::Quaternion{T}) where T
      return q^3 - one(q)   # q³ - 1
  end
  ```
- [ ] Function `newton_step_autodiff(q::Quaternion{Float64}) -> Quaternion{Float64}`
  1. Compute `y = f(q)` — the residual
  2. Compute `J = ForwardDiff.jacobian(f_vec, q_components)` where `f_vec(q_comp)`
     unpacks quaternion components into a 4-vector
  3. Solve `J * Δ = -y_vec` for `Δ` (4-component solution vector)
  4. Return `q - Quaternion(Δ...)`
- [ ] The tricky part: `ForwardDiff.jacobian` expects a function from
  `Vector{Float64}` to `Vector{Float64}`. Write a wrapper:
  ```julia
  function f_vec(x::Vector{T})::Vector{T} where T
      q = Quaternion(x[1], x[2], x[3], x[4])
      r = f(q)
      return [real(r), imag_part(r)[1], imag_part(r)[2], imag_part(r)[3]]
  end
  ```

### Phase 3 — Root convergence detection
- [ ] Create `src/root_detection.jl`
- [ ] Define target roots (e.g., for `q³ - 1 = 0`):
  ```julia
  roots = [
      Quaternion(1, 0, 0, 0),
      Quaternion(-0.5, sqrt(3)/2, 0, 0),
      Quaternion(-0.5, -sqrt(3)/2, 0, 0)
  ]
  ```
  For `q⁴ - 1 = 0`:
  ```julia
  roots = [
      Quaternion(1, 0, 0, 0),
      Quaternion(-1, 0, 0, 0),
      Quaternion(0, 1, 0, 0),
      Quaternion(0, -1, 0, 0)
  ]
  ```
- [ ] Function `converged_to_root(q, roots, tol) -> Int`
  - Returns root index 1..N, or 0 if not converged
- [ ] Function `newton_iterate(q0, max_iter, tol, roots) -> Int`
  - Apply Newton steps until `|f(q)| < tol` or `max_iter` reached
  - Output which root (if any)

### Phase 4 — Comparison: analytic vs autodiff Jacobian
- [ ] Create `src/jacobian_compare.jl`
- [ ] Function `compare_newton(q0, roots, max_iter) -> (Int, Int, Int)`
  - Run Newton with analytic Jacobian, count iterations and result
  - Run Newton with ForwardDiff Jacobian, count iterations and result
  - Compare: do they converge to the same root? (Should: yes)
  - Compare: same number of iterations? (Should: yes, ±1 due to FP)
- [ ] Report any discrepancies — these reveal errors in the analytic Jacobian
- [ ] Function `benchmark_jacobians()`
  - Time 10,000 Newton steps with each method
  - ForwardDiff will be slower (dual-number overhead per step) but
    requires zero manual derivation

### Phase 5 — 3D slice visualization
- [ ] Create `src/newton_3d_slice.jl`
- [ ] Function `newton_field_3d(xrange, yrange, zrange, grid_size, plane_fixed, max_iter) -> Array{Int,3}`
  - 3D grid of starting quaternion points
  - Vary 3 components, fix the 4th
  - Each voxel = which root Newton converges to (or 0 for boundary)
  - This is a 3D extension of Project 06 but with Newton's method
- [ ] Function `plot_newton_3d(field::Array{Int,3})`
  - Use `GLMakie.volume()` for semi-transparent 3D rendering
  - Color each basin differently
  - Add camera rotation with mouse
- [ ] Function `plot_newton_isosurface(field, threshold=1)`
  - Extract the boundary surface (voxels adjacent to different basins)
  - Render as `GLMakie.mesh()` or `GLMakie.isosurface()`
  - This reveals the 3D fractal boundary surface directly

### Phase 6 — Newton method variants
- [ ] Create `src/newton_variants.jl`
- [ ] Implement and compare:
  1. **Standard Newton**: `q - J⁻¹f(q)`
  2. **Damped Newton**: `q - α*J⁻¹f(q)` with `α ∈ (0,1]` — may avoid overshoot
  3. **Quasi-Newton (Broyden)**: approximate `J⁻¹` without recomputing each step
  4. **Halley's method**: `q - (I - J⁻¹f"*J⁻¹f/2)⁻¹ * J⁻¹f` — cubic convergence
- [ ] For Halley's method, need the second derivative (Hessian) — ForwardDiff
  can compute this via nested differentiation:
  ```julia
  ForwardDiff.jacobian(q -> ForwardDiff.jacobian(f_vec, q_to_vec(q)), q0)
  ```
- [ ] Function `compare_convergence_rates(q0, roots, max_iter)`
  - Plot `|f(q_n)|` vs iteration `n` for each method
  - Newton: quadratic (straight line on log-log)
  - Halley: cubic (steeper line on log-log)
  - Show basin size differences — higher-order methods have larger basins

### Phase 7 — Rational function Newton (extra)
- [ ] Create `src/rational_newton.jl`
- [ ] Generalize to solve `p(q) / p'(q) = 0` for quaternion polynomials
  - ForwardDiff handles rational functions automatically
- [ ] Try `f(q) = q⁴ + q³ + q² + q + 1` (roots of unity minus one, skipping q=1)
  - The roots are `e^{2πik/5} = cos(2πk/5) + i*sin(2πk/5)` for k=1..4
  - These are complex — do quaternion starting points converge? Yes,
    quaternions contain the complex plane as a subalgebra.
  - What happens for starting points with nonzero j,k components?

### Phase 8 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, ForwardDiff, GLMakie
  include("src/newton_step.jl")
  include("src/forwarddiff_newton.jl")
  include("src/root_detection.jl")
  include("src/jacobian_compare.jl")
  include("src/newton_3d_slice.jl")
  include("src/newton_variants.jl")
  include("src/rational_newton.jl")

  # 2D slice of Newton basin
  field_2d = newton_field_2d(...)
  plot_basins(field_2d)   # from Project 06

  # 3D volume
  field_3d = newton_field_3d(...)
  plot_newton_isosurface(field_3d)

  # Convergence comparison
  compare_convergence_rates(some_starting_point)
  ```

## Expected output
A 2D heatmap of Newton basins for `q³ - 1` (like Project 06 but via Newton's
method — more intricate boundaries). A 3D volume rendering where you can
rotate and see the basin boundaries as fractal surfaces. Plots showing
convergence rates for different Newton variants.

## Edge cases
- Jacobian singular → Newton step undefined. Handle with fallback (e.g.,
  slightly perturb `q` and retry).
- Periodic cycles: Newton can get trapped in cycles where `q_{n+2} = q_n`
  but neither point is a root. Known for `z³ - 2z + 2` (complex case).
  Detect cycles by tracking recent iterates.
- Starting point at a root → `f(q) = 0`, `J` may be singular? Check.
  For `f(q) = q³ - 1`, `J` at a root is nonzero (roots are simple zeros).
- ForwardDiff may struggle with very large iteration counts due to dual
  number precision — restrict to reasonable max_iter (~100-200).

## Testing
- [ ] Known convergence: starting at `q=1.1`, Newton converges to root `q=1`
  in ~5 iterations (quadratic convergence)
- [ ] Analytic vs ForwardDiff Jacobian should match to 1e-12 for random `q`
- [ ] Test `q⁴ - 1 = 0`: should have 4 basins with 90° rotational symmetry
- [ ] For the `qⁿ - 1` family, the basin boundaries should exhibit n-fold
  rotational symmetry around the real axis
