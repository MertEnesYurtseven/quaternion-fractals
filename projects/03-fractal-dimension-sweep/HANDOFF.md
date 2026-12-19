# Project 03 — Fractal Dimension vs. Parameter

## Goal
Sweep the Julia-set parameter `c` along a 1D path and compute the box-counting
dimension of the resulting Julia set at each point. Plot dimension vs. parameter
to rediscover the relationship between fractal complexity and parameter value.

## Packages used
`Quaternionic`, `FractalDimensions`, `GLMakie`

## Implementation steps

### Phase 1 — Quaternion Julia set binary mask
- [ ] Create `src/binary_julia.jl`
- [ ] Function `binary_mask(c::Quaternion, grid_size, xrange, yrange, plane, max_iter) -> Matrix{Bool}`
  - Uses escape-time from Project 01
  - Returns `true` for points that never escape (inside the set) and `false` for escaped
  - Start with a fine grid (e.g., 512×512) for accurate dimension measurement
  - Use `:xy` plane (fix i, j, k components of the starting point to match `c`'s
    imaginary parts for a "classic" Julia set; or fix them to 0 for a canonical slice)

### Phase 2 — Box-counting dimension computation
- [ ] Create `src/dimension_wrapper.jl`
- [ ] Function `compute_dimension(mask::Matrix{Bool}) -> Float64`
  - Wrap `FractalDimensions.boxcounting_dimension(mask)`
  - The package expects data in a format it can work with — check
    `FractalDimensions` docs for the exact API (it may want `AbstractArray`,
    point cloud, or binary matrix)
  - If the API needs a point cloud, convert: extract coordinates of all
    `true` pixels from the mask
  - Return the estimated dimension

### Phase 3 — Parameter sweep
- [ ] Create `src/sweep.jl`
- [ ] Function `sweep_dimension(param_range::AbstractVector, grid_size, max_iter) -> (Vector{Float64}, Vector{Float64})`
  - `param_range` is a vector of `c` values to test
  - For each `c`:
    1. Generate binary mask with `binary_mask(c, ...)`
    2. Compute dimension with `compute_dimension(mask)`
    3. Store result
  - Print progress with `@info` on each step
  - This is CPU-intensive — use `Threads.@threads` for parallelization over
    parameter values

### Phase 4 — Parameter paths
- [ ] Implement 3 sweep paths as separate functions:
  - `sweep_real_axis()` — `c` varies only in the real component, from -2.0 to 0.5
  - `sweep_complex_border()` — `c` traces a circle around the Mandelbrot boundary,
    e.g., `c(θ) = -0.75 + 0.1*exp(iθ)` (quaternion version using just i-component)
  - `sweep_boundary_arc()` — trace the exact boundary of the Mandelbrot main
    cardioid: `c(t) = 0.5*exp(it) - 0.25*exp(2it)`, for t ∈ [0, 2π]
- [ ] The last two paths cross the Mandelbrot set boundary repeatedly,
  producing dramatic dimension peaks

### Phase 5 — Visualization
- [ ] Create `src/plot_dimension.jl`
- [ ] Function `plot_dimension_sweep(params, dimensions)`
  - Line plot with `GLMakie.lines(params, dimensions)`
  - X-axis: parameter value (real part of `c`, or angle θ)
  - Y-axis: box-counting dimension
  - Add horizontal line at dimension = 2.0 (topological dimension of the plane)
  - Color-code: points inside Mandelbrot set (D ≈ 2) in one color, outside in another
- [ ] Create `plot_3d_landscape(masks, params, dims)` — a "landscape" where each
  row is a 1D slice of the 2D mask, stacked by parameter, giving a height field
  where you see how the Julia set grows, fragments, and vanishes

### Phase 6 — Multi-resolution convergence
- [ ] Create `src/convergence.jl`
- [ ] Function `check_convergence(c, grid_sizes)` — compute dimension at
  multiple grid resolutions (64, 128, 256, 512, 1024)
- [ ] Plot dimension vs. 1/grid_size → should converge to a stable value
- [ ] Warn user if the dimension estimate hasn't converged at their chosen resolution

### Phase 7 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, FractalDimensions, GLMakie
  include("src/binary_julia.jl")
  include("src/dimension_wrapper.jl")
  include("src/sweep.jl")
  include("src/plot_dimension.jl")
  include("src/convergence.jl")

  # Quick sweep along real axis
  c_values = [Quaternion(r, 0.0, 0.0, 0.0) for r in range(-2, 0.5, length=50)]
  dims = sweep_dimension(c_values, 256, 100)
  plot_dimension_sweep([real(c) for c in c_values], dims)
  ```

## Expected output
A plot showing fractal dimension (y-axis) vs. c (x-axis). The dimension is
near 2.0 (filled) when c is inside the Mandelbrot set, drops to ~1.0 at the
boundary, and approaches 0 (dust) for c far outside. The boundary arc sweep
produces a series of sharp peaks.

## Edge cases
- Grid size too small → dimension estimates are noisy. Use convergence check.
- `c` deep inside the set → all pixels survive max_iter → mask is all true →
  box-counting on a full rectangle is exactly 2.0 (trivial case)
- `c` very far out → no pixels survive → dimension of empty set. Return NaN
  or 0 and skip in plot.
- 512×512 × 100 parameter values × 100 iterations = ~2.6 billion point
  evaluations. Use multithreading. Expect minutes, not seconds.

## Testing
- [ ] Unit test: known Julia set for `c=0` is a circle — binary mask should be
  roughly circular, with dimension ≈ 2.0 (filled 2D object, not fractal)
- [ ] Unit test: `c=-2` Julia set is the segment [-2,2] — the 2D slice is a thin
  line with dimension ≈ 1.0
- [ ] Verify that dimension(D) ∈ [0, 2] for all computed values
- [ ] Check for NaN/Inf in dimension results and filter them out
