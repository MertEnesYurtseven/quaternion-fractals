# Project 10 — Chaos Explorer Dashboard

## Goal
A unified, multi-panel GLMakie dashboard integrating all previous projects.
Drag a single parameter `c` and watch the Julia set, Lyapunov map, dimension
readout, and bifurcation diagram update simultaneously. This is the capstone.

## Packages used
`Quaternionic`, `DynamicalSystems`, `ChaosTools`, `FractalDimensions`, `GLMakie`
(+ optionally `CUDA`, `KernelAbstractions` from Project 04)

## Implementation steps

### Phase 1 — Dashboard layout
- [ ] Create `src/dashboard_layout.jl`
- [ ] Design a `GLMakie.Figure` with a 2×2 grid:
  ```
  ┌──────────────┬──────────────┐
  │  Julia Set    │  Lyapunov    │
  │  (2D slice)   │  Map         │
  ├──────────────┼──────────────┤
  │  Dimension    │  Bifurcation │
  │  Readout      │  Diagram     │
  └──────────────┴──────────────┘
  ```
- [ ] Bottom bar: parameter controls
  - 4 sliders for the components of `c` (real, i, j, k)
  - 1 slider for max_iter
  - Dropdown for slice plane (which 2 components to vary)
  - "Capture" button to save current state

### Phase 2 — Panel 1: Julia Set (from Project 01)
- [ ] Create `src/panel_julia.jl`
- [ ] Function `build_julia_panel(fig, position, c_observable)`
  - `c_observable` is an `Observable{Quaternion}` linked to the main slider
  - On update: recompute Julia set for current `c`
  - Display as `GLMakie.heatmap` with escape-time coloring
  - Use `on(c_observable)` to trigger recomputation
- [ ] Performance: pre-allocate the output matrix, reuse it
- [ ] Option: if GPU backend available (Project 04), use it. Provide a toggle
  `use_gpu::Bool` in the UI.
- [ ] Add a crosshair cursor that displays the current pixel's quaternion value

### Phase 3 — Panel 2: Lyapunov Map (from Project 05)
- [ ] Create `src/panel_lyapunov.jl`
- [ ] Function `build_lyapunov_panel(fig, position, c_observable)`
  - Compute Lyapunov exponent for each pixel in the *parameter* plane
    (sweep c parameters, not starting points)
  - Or: compute Lyapunov exponent for the *starting-point* plane with current `c`
  - Choose one and document the choice — parameter plane is more standard
  - Coloring: diverging colormap (blue-stable, white-edge, red-chaotic)
- [ ] Add a horizontal line at λ = 0 (the edge of chaos)
- [ ] Synchronize with Panel 1: when user clicks a pixel in the Julia set,
  compute and display the Lyapunov exponent for that specific orbit

### Phase 4 — Panel 3: Dimension Readout (from Project 03)
- [ ] Create `src/panel_dimension.jl`
- [ ] Function `build_dimension_panel(fig, position, c_observable, grid_observable)`
- [ ] Two display modes:
  1. **Live readout**: Show the box-counting dimension of the current Julia set
     as a large text number + gauge-style visual
  2. **Historical sweep**: A scrolling line plot of dimension vs. c-value
     over time (as user drags the slider, each computed dimension is plotted)
- [ ] Include:
  - Current dimension value (large text)
  - Uncertainty estimate (based on grid resolution)
  - Mini plot of dimensions from the last N parameter values (scrolling history)
  - Theoretical bounds: dim ∈ [0, 2] displayed as shaded region
- [ ] Add a "compute at higher resolution" button that refines the current
  dimension estimate using a finer grid (progress bar during computation)

### Phase 5 — Panel 4: Bifurcation Diagram (from DynamicalSystems)
- [ ] Create `src/panel_bifurcation.jl`
- [ ] Function `build_bifurcation_panel(fig, position, c_range_observable, plane)`
- [ ] A bifurcation diagram of the quaternion logistic map or
  the escape-time behavior as a function of `c`:
  - Sweep `c` along a 1D path (e.g., real axis from -2 to 0.5)
  - For each `c`, iterate `q → q² + c` for 2000 steps
  - Plot the last 200 iterates for each `c` (after transients)
  - This visualizes period-doubling, windows of stability, and chaos
- [ ] Also plot the **quaternion orbit diagram**:
  - For a single `c`, iterate and plot each component of `q_n` as a time series
  - Colored lines for real, i, j, k components
- [ ] Add a vertical cursor that moves with the current `c` value from the
  main slider — user sees exactly where they are in the bifurcation diagram

### Phase 6 — Cross-panel interactions
- [ ] Create `src/dashboard_interactions.jl`
- [ ] Implement linked interactions:
  1. **Click on Julia Set** → set the corresponding quaternion `q` as a
     marker, show its orbit in the bifurcation panel as a time series
  2. **Click on Lyapunov Map** → set `c` to that value, all panels update
  3. **Hover over Julia Set** → tooltip shows escape iteration count and
     whether the point is inside/outside the set
  4. **Drag a rectangle on Julia Set** → zoom in, equivalent to changing
     the `xrange`/`yrange` of the grid. Dimension readout updates for the
     zoomed region.
  5. **Double-click anywhere** → reset zoom and parameter to default

### Phase 7 — State management
- [ ] Create `src/dashboard_state.jl`
- [ ] Define a mutable struct `DashboardState`:
  ```julia
  Base.@kwdef mutable struct DashboardState
      c::Quaternion{Float64} = Quaternion(-0.8, 0.156, 0.0, 0.0)
      grid_size::Int = 256
      max_iter::Int = 100
      slice_plane::Symbol = :xy
      xlim::Tuple{Float64,Float64} = (-2.0, 2.0)
      ylim::Tuple{Float64,Float64} = (-2.0, 2.0)
      use_gpu::Bool = false
      capture_dir::String = "output/"
      history_length::Int = 100
  end
  ```
- [ ] All panels read from and write to this shared state via `Observable`s
- [ ] Implement "save state" and "load state" — serialize `DashboardState`
  to/from TOML or JSON using Julia's built-in serialization
- [ ] Implement "export image" — save current figure to PNG at 4K resolution

### Phase 8 — Performance pipeline
- [ ] Create `src/compute_pipeline.jl`
- [ ] Function `async_recompute!(state, panels)`
  - Use `Threads.@spawn` or `@async` for each panel's computation
  - Show a spinner/progress indicator during computation
  - Use `Observable` notification to update panels only when their
    computation completes
- [ ] Priority system:
  - Priority 1 (highest): Julia Set panel (fast, visual feedback)
  - Priority 2: Lyapunov map (slower, updates after Julia set)
  - Priority 3: Dimension readout (slowest, can lag behind)
  - Priority 4: Bifurcation diagram (only updates if c changes substantially)
- [ ] Cancel in-flight computations when user moves slider rapidly
  (don't let backlog build up)

### Phase 9 — Polish and profiling
- [ ] Create `src/dashboard_profile.jl`
- [ ] Profile each panel's update time at different grid sizes
- [ ] Use `@profview` (from ProfileView if available) or `@time` to identify
  bottlenecks
- [ ] Optimize hot paths:
  - Escape-time: fast bailout, `@inbounds`, `@fastmath`
  - Lyapunov: reduce transient iterations, cache Jacobian
  - Dimension: lower grid resolution for live updates, high-res on button press
- [ ] Memory optimization: reuse arrays across recomputations, pre-allocate
  maximum needed buffers

### Phase 10 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, DynamicalSystems, ChaosTools, FractalDimensions, GLMakie
  # Optionally: using CUDA, KernelAbstractions

  include("src/dashboard_state.jl")
  include("src/panel_julia.jl")
  include("src/panel_lyapunov.jl")
  include("src/panel_dimension.jl")
  include("src/panel_bifurcation.jl")
  include("src/dashboard_layout.jl")
  include("src/dashboard_interactions.jl")
  include("src/compute_pipeline.jl")

  state = DashboardState()
  fig = build_dashboard(state)
  display(fig)
  ```

## Expected output
A single GLMakie window with 4 interconnected panels. Dragging the `c` slider
morphs the Julia set in real time, the Lyapunov map highlights the chaotic
regions, the dimension readout shows the fractal's complexity as a number,
and the bifurcation diagram shows where the current `c` sits in the broader
parameter landscape. All panels speak to each other.

## Edge cases
- Very high grid size → UI becomes unresponsive. Implement throttling:
  don't recompute more than N times per second.
- GPU not available → automatically fall back to CPU in all panels
- Memory pressure: 4 panels × 512² × 8 bytes = ~8 MB per panel, manageable.
  At 4K: 4 × 3840×2160 × 8 bytes = ~265 MB. Still OK but monitor.
- In-flight computation cancellation: use `Channel` or a `Bool` flag that
  computations check periodically.
- Window resize: Makie handles this automatically but custom layouts may
  need `campixel!` or layout adjustments.

## Testing
- [ ] All panels render without errors with default state
- [ ] Dragging slider updates all panels (check visually and programmatically)
- [ ] Click interactions fire correct callbacks (use `@info` logging to verify)
- [ ] GPU toggle switches between CPU and GPU paths without error
- [ ] Save/Load round-trip: serialize state, restart, load, verify match
- [ ] Export image produces valid PNG at the expected resolution
- [ ] Memory usage is stable over 100 slider drags (no leak)
