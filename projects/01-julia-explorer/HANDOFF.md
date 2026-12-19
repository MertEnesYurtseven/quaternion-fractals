# Project 01 — Quaternion Julia Set Explorer

## Goal
An interactive 2D slice viewer for 4D quaternion Julia sets with real-time
parameter control via GLMakie sliders.

## Packages used
`Quaternionic`, `StaticArrays`, `GLMakie`

## Implementation steps

### Phase 1 — Core escape-time algorithm
- [ ] Create `src/escape_time.jl`
- [ ] Define function `julia_iteration(q::Quaternion, c::Quaternion, max_iter::Int) -> Int`
  - Iterate `q = q^2 + c`
  - Bail out when `abs2(q) > 4.0` (standard escape radius)
  - Return iteration count (or -1 if max_iter reached without escape)
- [ ] Use `StaticArrays.SVector{4,Float64}` internally if needed for speed
- [ ] Test with known values: `q=Quaternion(0,0,0,0), c=Quaternion(-0.8,0.156,0,0)` should produce a connected Julia set

### Phase 2 — Slice grid generation
- [ ] Create `src/slice_grid.jl`
- [ ] Function `generate_slice(plane::Symbol, c::Quaternion, width, height, xrange, yrange, max_iter) -> Matrix{Int}`
  - `plane` ∈ `{:xy, :xz, :xw, :yz, :yw, :zw}` selects which 2 quaternion components vary
  - The other 2 components are fixed at 0
  - Loop over pixel grid, compute escape iterations for each
  - Use `@simd` or `@inbounds` for performance on CPU version

### Phase 3 — Interactive GLMakie GUI
- [ ] Create `src/gui.jl`
- [ ] Function `explore(c0::Quaternion)` that opens a window with:
  - A `heatmap` or `image` of the Julia slice
  - 4 `Slider` controls for the real, i, j, k components of `c`
  - A `Toggle` or `Dropdown` to switch between slice planes
  - Connect slider `on_change` callbacks to recompute and redraw the heatmap
- [ ] Use `@lift` macro or `on(slider.value)` observer pattern from Makie
- [ ] Apply a colormap — start with `:inferno` or a custom escape-time palette

### Phase 4 — Polish
- [ ] Add a text overlay showing current `c` value
- [ ] Add keyboard shortcuts: arrows to nudge `c`, space to reset
- [ ] Add mouse-based zoom/pan on the heatmap (Makie's built-in `Axis` interaction)
- [ ] Save rendered images with `save("output/julia_$(timestamp).png", fig)`

### Phase 5 — Entry point
- [ ] Create `main.jl` in project root:
  ```julia
  using Quaternionic, GLMakie, StaticArrays
  include("src/escape_time.jl")
  include("src/slice_grid.jl")
  include("src/gui.jl")
  explore(Quaternion(-0.8, 0.156, 0.0, 0.0))
  ```

## Expected output
A window showing a colorful Julia set slice. Dragging sliders morphs the fractal
in real time. Switching slice planes reveals different cross-sections of the
4D object.

## Edge cases
- Handle `max_iter` values that leave most pixels unescaped (all black)
- Handle `c` values far from origin (all pixels escape at iter 1)
- Ensure slider range covers -2 to 2 for each component (covers the interesting region)
- Window resize should trigger re-render at new resolution

## Testing
- [ ] Known point test: with `c=0`, the Julia set is a filled circle of radius 2
- [ ] Convergence test: `c=-2` produces the real-line segment [-2,2] — quaternion slice should show a disc
- [ ] Timing benchmark: 512×512 grid should compute in < 500ms on CPU
