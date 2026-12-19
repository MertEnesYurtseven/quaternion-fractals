# Project 05 — Lyapunov Map of Quaternion Julia Sets

## Goal
Color the parameter plane (or starting-point plane) by Lyapunov exponent
instead of escape time. Positive Lyapunov = chaos (warm colors), negative =
stability (cool colors), zero = edge of chaos / fractal boundary (bright).

## Packages used
`Quaternionic`, `ChaosTools`, `GLMakie`

## Implementation steps

### Phase 1 — Quaternion orbit as a dynamical system
- [ ] Create `src/quaternion_ds.jl`
- [ ] Wrap the quaternion Julia map `f(q) = q² + c` as a discrete dynamical
  system compatible with ChaosTools:
  ```julia
  function julia_rule(q, p, n)
      # p = parameter tuple containing c
      c = p[1]
      return q^2 + c
  end
  ```
- [ ] Alternatively, use `ChaosTools.DiscreteDynamicalSystem`:
  ```julia
  ds = DiscreteDynamicalSystem(julia_rule, q0, (c,))
  ```
- [ ] Test that iterating `ds` for 100 steps matches manual iteration

### Phase 2 — Lyapunov exponent computation
- [ ] Create `src/lyapunov_field.jl`
- [ ] Function `lyapunov_at(c::Quaternion, q0::Quaternion, n_iter, n_transient) -> Float64`
  - Use `ChaosTools.lyapunov(ds, n_iter)` or manual computation
  - The Lyapunov exponent is: `λ = lim_{n→∞} (1/n) * Σ log|f'(q_k)|`
  - For quaternions, `|f'(q)|` is the spectral norm of the 4×4 Jacobian of `f(q) = q² + c`
  - The Jacobian of `q²` is the linear map `h → q*h + h*q`
  - Estimate `|J|` by applying J to a random unit quaternion and measuring the
    resulting magnitude
  - Discard first `n_transient` iterations (transient behavior) then average
    over `n_iter` iterations
- [ ] Alternative: use `ChaosTools.lyapunovs()` for the full spectrum

### Phase 3 — Quaternion Jacobian norm
- [ ] Create `src/jacobian_norm.jl`
- [ ] Function `jacobian_norm(q::Quaternion) -> Float64`
  - The Jacobian of `f(q) = q²` at point `q` is `D[h] = q*h + h*q`
  - Write this as a 4×4 matrix in the basis `{1, i, j, k}`:
    For `q = a + bi + cj + dk`, the matrix is:
    ```
    [ 2a  -2b  -2c  -2d ]
    [ 2b   2a   0    0  ]
    [ 2c   0    2a   0  ]
    [ 2d   0    0    2a ]
    ```
  - Compute the spectral norm (largest singular value) of this matrix.
    For a 4×4 matrix, this can be done with a few step of power iteration
    rather than a full SVD — faster for millions of pixels.
  - Or: the singular values are `{2|a|, 2|a|, 2|a|, 2√(a²+b²+c²+d²)}` —
    derive this analytically for `q²` specifically! The largest is
    `2 * max(abs(a), sqrt(a²+b²+c²+d²))`.
  - Confirm this analytically (hint: the quaternion multiplication matrix
    has a block structure where the `{i,j,k}` sub-block is `2a*I`).

### Phase 4 — Lyapunov field grid
- [ ] Create `src/lyapunov_grid.jl`
- [ ] Function `lyapunov_field(c_range_x, c_range_y, q0, n_iter, n_transient, grid_size) -> Matrix{Float64}`
  - Sweep `c` over a 2D grid in the complex plane (i-component only, or use
    a 2D quaternion slice)
  - For each `c`, compute `lyapunov_at(c, q0, n_iter, n_transient)`
  - Store result in a matrix
- [ ] Optimization: use `Threads.@threads` over rows since each parameter is
  independent
- [ ] Alternatively: sweep the starting point `q0` grid with a fixed `c` —
  this gives you a "Lyapunov fractal" of the Julia set itself, highlighting
  the chaotic boundary in a new way.

### Phase 5 — Visualization
- [ ] Create `src/lyapunov_plot.jl`
- [ ] Function `plot_lyapunov_map(lambda_matrix, c_range)`
  - Use `GLMakie.heatmap(lambda_matrix)`
  - Color mapping:
    - `λ < -threshold` → blue (stable, attracted to a cycle)
    - `-threshold < λ < threshold` → white/yellow (edge of chaos — fractal!)
    - `λ > threshold` → red (chaotic, orbits diverge or wander)
  - Use a diverging colormap (e.g., `:coolwarm`, `:bwr`, or custom)
  - Add colorbar with label "Lyapunov exponent λ"
- [ ] Function `plot_escape_time_comparison(c_range)`
  - Render both Lyapunov and escape-time views side by side
  - Highlight similarities and differences — the Lyapunov map often reveals
    structure that escape-time coloring obscures (e.g., parabolic points,
    Arnold tongues)

### Phase 6 — Lyapunov spectrum (full)
- [ ] Function `lyapunov_spectrum_at(c, q0, n_iter, n_transient) -> SVector{4,Float64}`
  - Compute all 4 Lyapunov exponents using `ChaosTools.lyapunovs()`
  - The sum of all exponents is the rate of volume contraction/expansion:
    for `f(q) = q² + c`, this is always `Σλ_i = log|det(J)| = log(16|q|³)`
  - For Hamiltonian volume-preserving flows Σλ_i = 0, but for discrete maps
    like this one, volumes typically contract (dissipative system)
- [ ] Plot each exponent as a separate channel or use the Kolmogorov-Sinai
  entropy `h_KS = Σ max(0, λ_i)` as a scalar coloring

### Phase 7 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, ChaosTools, GLMakie
  include("src/quaternion_ds.jl")
  include("src/jacobian_norm.jl")
  include("src/lyapunov_field.jl")
  include("src/lyapunov_grid.jl")
  include("src/lyapunov_plot.jl")

  # Lyapunov map over c-parameter plane
  c_range = range(-2, 0.6, length=512)
  lm = lyapunov_field(c_range, c_range, Quaternion(0,0,0,0), 2000, 500, 512)
  plot_lyapunov_map(lm, c_range)
  ```

## Expected output
A heatmap where the Mandelbrot set's interior appears blue (negative Lyapunov,
stable) and the exterior transitions through white (zero, boundary) to red
(positive, chaotic escape). The fractal boundary is highlighted in bright
white/yellow — a "skeleton" of the set.

## Edge cases
- Lyapunov exponent can be slightly negative for points that eventually escape
  but spend many iterations near the set → this is the "slow escape" regime
- NaN from log of negative or zero Jacobian norm → clip or use abs
- Transient length too short → Lyapunov estimate biased by initial behavior
- For `c` deep in the interior, n_iter must be large enough to capture the
  asymptotic rate — a 2-cycle at c=-1 gives λ = log|f'(q*)| where q* is the
  fixed point

## Testing
- [ ] Known value: for `c=0`, the Julia set is the unit circle. Fixed point at 0
  with derivative 0 → Lyapunov exponent = -∞ (superstable). All orbits inside
  converge to 0 with λ → -∞. Handle this edge case.
- [ ] Known value: for `c=-2`, the Julia set is the segment [-2,2]. The map on
  the real line is `x → x²-2`. Lyapunov exponent can be computed via the
  invariant measure and should match.
- [ ] Consistency check: pixels with λ ≈ 0 should visually correspond to the
  Julia set boundary in the escape-time rendering.
