# Project 06 — Basin of Attraction Atlas

## Goal
For the quaternion cubic map `q → q³ - 1`, color the quaternion plane by which
of the three cube roots of unity an initial condition converges to. The
boundaries form a quaternion Newton-Julia fractal.

## Packages used
`Quaternionic`, `ChaosTools`, `DynamicalSystems`, `GLMakie`

## Implementation steps

### Phase 1 — Roots and convergence detection
- [ ] Create `src/roots.jl`
- [ ] Define the three attractors (cube roots of unity):
  ```julia
  r1 = Quaternion(1, 0, 0, 0)
  r2 = Quaternion(-0.5, sqrt(3)/2, 0, 0)
  r3 = Quaternion(-0.5, -sqrt(3)/2, 0, 0)
  ```
  (Note: these are complex roots, but they live in the quaternion subspace)
- [ ] Function `which_root(q::Quaternion, tol=1e-4) -> Int`
  - Returns 1, 2, 3 for the root that `q` is closest to
  - Returns 0 if not within tolerance of any root
  - Use quaternion distance: `abs(q - root)`

### Phase 2 — Basin iteration
- [ ] Create `src/basin_iteration.jl`
- [ ] Function `iterate_to_basin(q0::Quaternion, max_iter, tol) -> Int`
  - Iterate `q = q³ - 1` (the cubic map) up to `max_iter` times
  - After each iteration, check `which_root(q, tol)`
  - If within tolerance of a root, return that root's index (1-3)
  - If max_iter reached, return 0 (no convergence — this is the Julia set boundary)
- [ ] Note: `q³` for quaternions is `(q²)*q` or `q*(q²)`. Both give the same
  result since `q` commutes with itself — but for octonions it would matter!

### Phase 3 — Basin grid
- [ ] Create `src/basin_grid.jl`
- [ ] Function `basin_field(xrange, yrange, grid_size, plane, max_iter, tol) -> Matrix{Int}`
  - Generate a grid of starting quaternion points (like Project 01 slice)
  - For each point, call `iterate_to_basin`
  - Return an integer matrix where values are 0 (boundary), 1, 2, 3 (basins)
  - Use `@threads` for parallel grid computation

### Phase 4 — Newton fractal variant
- [ ] Create `src/newton_basin.jl`
- [ ] Function `newton_iterate_to_basin(q0::Quaternion, max_iter, tol) -> Int`
  - Instead of the cubic map, use Newton's method:
    `q_{n+1} = q_n - J^{-1} * (q_n³ - 1)`
    where `J` is the 4×4 Jacobian
  - For `f(q) = q³ - 1`, the quaternion Jacobian is `D[h] = q²*h + q*h*q + h*q²`
    (check this analytically!)
  - Implement the Newton step using quaternion algebra without explicitly
    building the 4×4 matrix
  - Newton basins have MUCH more intricate fractal boundaries than direct
    iteration basins

### Phase 5 — Basin statistics
- [ ] Create `src/basin_stats.jl`
- [ ] Function `basin_statistics(bf::Matrix{Int}) -> Dict{Int, Float64}`
  - Compute the fraction of pixels in each basin
  - Compute the "basin entropy": `S = -Σ p_i * log(p_i)`
  - Compute the "basin stability": probability that a random small perturbation
    stays in the same basin (sample near boundary pixels, add ε noise, re-iterate)
- [ ] Function `uncertainty_dimension(bf, grid_resolutions) -> Float64`
  - Estimate the measure-theoretic uncertainty dimension of the basin boundaries
  - This is a fractal dimension measure specific to basin boundaries

### Phase 6 — Visualization
- [ ] Create `src/basin_plot.jl`
- [ ] Function `plot_basins(bf::Matrix{Int})`
  - Use `GLMakie.heatmap(bf)` with discrete colormap:
    - 0 → black (boundary / non-converging)
    - 1 → red (root r1)
    - 2 → green (root r2)
    - 3 → blue (root r3)
  - Each basin is a solid color; the black fractal boundaries between them
    form the basin atlas
- [ ] Function `plot_basin_pie(bf)` — pie chart of basin fractions
- [ ] Function `plot_basin_entropy_vs_param()`
  - Add a perturbation parameter ε to the cubic map: `q → q³ - (1-ε)`
  - Sweep ε and plot basin entropy vs. ε
  - As ε increases, basins become more fragmented → entropy increases

### Phase 7 — Quaternion rotation basins (extra)
- [ ] Create `src/rotation_basins.jl`
- [ ] Use `Quaternionic`'s rotation features: interpret `q` as a rotation
  operator on 3D vectors
- [ ] Define attractors as specific rotation states
- [ ] Iterate a rotation-based recurrence and see what rotation basins look like
  in quaternion space

### Phase 8 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, ChaosTools, DynamicalSystems, GLMakie
  include("src/roots.jl")
  include("src/basin_iteration.jl")
  include("src/basin_grid.jl")
  include("src/newton_basin.jl")
  include("src/basin_stats.jl")
  include("src/basin_plot.jl")

  # Cubic map basins over quaternion slice
  bf = basin_field(-2, 2, -2, 2, 512, :xy, 100, 1e-4)
  plot_basins(bf)

  # Compare with Newton basins
  nf = newton_basin_field(-2, 2, -2, 2, 512, :xy, 100, 1e-4)
  plot_basins(nf)
  ```

## Expected output
A colorful image where the 2D space is partitioned into red, green, and blue
regions (the three basins of attraction), separated by intricate black fractal
curve boundaries. The Newton version shows dramatically more complex Wada
boundaries (points where all three basins meet).

## Edge cases
- "Wada property": at many boundary points, all three basins meet. The
  Newton fractal famously has this property — any ε-neighborhood of a boundary
  point contains points from all three basins.
- Points exactly on the boundary may take forever to converge. The `max_iter`
  cutoff defines the resolution of the boundary.
- Quaternion-specific: since q³-1 has complex attractors, do quaternion
  starting points with nonzero j,k components converge? They should — the
  complex roots are also quaternion roots, and the map contracts toward the
  complex plane.

## Testing
- [ ] Symmetry check: the basins should have 3-fold rotational symmetry (rotate
  by 120° in the complex plane and the basins permute)
- [ ] Known point: starting at `q=0` should NOT converge to any root (0 → -1 →
  -1-1=-2 → -8-1=-9 → ... diverges)
- [ ] Known point: starting at `q=1.5` should converge to root r1=1
- [ ] Fractal dimension of the basin boundary should be > 1 (confirm it's
  actually fractal, not a smooth curve)
