# Project 02 — Mandelbulb Distance Estimator

## Goal
Ray-march a 3D quaternion Mandelbulb using ForwardDiff for automatic
derivative computation. Compare ForwardDiff against a hand-coded derivative.

## Packages used
`Quaternionic`, `ForwardDiff`, `GLMakie`

## Implementation steps

### Phase 1 — Distance estimator theory
- [ ] Read and internalize: the distance estimator for `z → z² + c` is:
  ```
  d = |z_n| * log|z_n| / |z'_n|
  ```
  where `z_n` is the n-th iterate and `z'_n` is the derivative of the iterate
  with respect to the starting point.
- [ ] For quaternions, `z'_n` is a 4×4 Jacobian. ForwardDiff computes this
  automatically by propagating dual numbers through the iteration.

### Phase 2 — Hand-coded derivative (baseline)
- [ ] Create `src/de_hand.jl`
- [ ] Function `distance_hand(q0::Quaternion, c::Quaternion, max_iter, bailout) -> Float64`
  - Iterate `q = q^2 + c` (track `q`)
  - Also iterate `dq = 2 * q * dq` (track derivative, initialized to identity)
  - The quaternion derivative chain rule: `d(q²)/dq = 2q` applied via
    quaternion multiplication (not component-wise!)
  - Return `abs(q) * log(abs(q)) / abs(dq)` when escaped
- [ ] Be careful: quaternion multiplication is non-commutative. The correct
  chain rule for `f(q) = q²` is `Df[q](h) = q*h + h*q`. So the Jacobian
  applied to an initial direction `h` is `q*h + h*q`.

### Phase 3 — ForwardDiff version
- [ ] Create `src/de_autodiff.jl`
- [ ] Function `distance_autodiff(q0::Quaternion, c::Quaternion, max_iter, bailout) -> Float64`
  - Wrap the iteration in a function `f(q) = iterate!(q, c, max_iter)`
  - Use `ForwardDiff.jacobian(f, q0)` to get the 4×4 Jacobian
  - Extract derivative norm from the Jacobian
  - Return `|q| * log|q| / |J|`
- [ ] Note: ForwardDiff configures dual numbers via `ForwardDiff.partials`.
  The function signature must be generic over `Real`.
- [ ] Make sure `iterate!` is written generically enough to accept
  `ForwardDiff.Dual` types — this means using `Quaternion` with parametric
  element type.

### Phase 4 — Ray marching
- [ ] Create `src/ray_march.jl`
- [ ] Function `ray_march(origin, direction, c::Quaternion, max_steps, max_iter) -> Float64`
  - Step along the ray: `pos = origin + t * direction`
  - At each step, compute `d = distance(pos)` using either hand or autodiff
  - If `d < 1e-4`, hit the surface — return `t`
  - If `t > max_distance`, miss — return `Inf`
  - Otherwise, `t += d` (the distance estimator tells us how far we can safely step)
  - Clamp step size to a minimum to avoid infinite loops near the boundary

### Phase 5 — 3D rendering
- [ ] Create `src/render_3d.jl`
- [ ] Render a 2D grid of rays (camera setup):
  - Camera at `(0, 0, -5)`, looking at origin, up vector `(0, 1, 0)`
  - For each pixel, cast a ray and march
- [ ] Functions:
  - `render_depth(direction_grid) -> Matrix{Float64}` — grayscale depth map
  - `render_shaded(direction_grid, hit_positions) -> Matrix{RGB}` — Lambertian +
    ambient occlusion (sample a few extra rays near the hit point)
- [ ] Display with `GLMakie.image()` or `GLMakie.heatmap()`

### Phase 6 — Comparison mode
- [ ] Create `src/compare.jl`
- [ ] Render same view with both hand-coded DE and ForwardDiff DE
- [ ] Show side-by-side in a `GLMakie.Figure` with two `Axis`
- [ ] Print timing comparison: `@time` both methods
- [ ] Optional: difference image showing pixel-wise discrepancy

### Phase 7 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, ForwardDiff, GLMakie
  include("src/de_hand.jl")
  include("src/de_autodiff.jl")
  include("src/ray_march.jl")
  include("src/render_3d.jl")
  include("src/compare.jl")
  ```

## Expected output
Side-by-side renders of a 3D quaternion Mandelbulb. The ForwardDiff version
should produce nearly identical geometry to the hand-coded version (within
floating-point tolerance), but take slightly longer due to dual-number overhead.

## Edge cases
- Rays that hit exactly at a voxel boundary — handle with sub-pixel jittering
- `c` values inside the Mandelbrot set produce no surface — set a max
  ray distance and render black
- Quaternion non-commutativity in the derivative: `dq = q*dq + dq*q`, not `2*q*dq`
- Dual number overflow for very long orbits — increase `bailout` or cap iterations

## Testing
- [ ] With `c=0`, DE should produce a sphere (the Mandelbrot-set central bulb
  is a sphere in quaternion space) — verify radius ≈ 2 and shape is spherical
- [ ] Pixel-wise difference between hand and autodiff DEs should be < 1e-6 for
  moderate iteration counts
- [ ] Render at 200×200 first, check for NaN/Inf before going to higher res
