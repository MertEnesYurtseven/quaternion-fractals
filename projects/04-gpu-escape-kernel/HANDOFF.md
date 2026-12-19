# Project 04 — GPU Escape-Time Fractal Kernel

## Goal
Port the quaternion Julia set renderer from Project 01 to GPU using
KernelAbstractions + CUDA backend. Render at 4K resolution in real time and
benchmark against CPU.

## Packages used
`Quaternionic`, `CUDA`, `KernelAbstractions`, `GLMakie`

## Implementation steps

### Phase 1 — Understand KernelAbstractions
- [ ] Read `KernelAbstractions` docs to understand:
  - `@kernel` macro — defines a GPU kernel
  - `@index(Global)` — linear index across the full launch grid
  - `@Const(variable)` — marks read-only data for the kernel
  - `backend` — `CUDA.CUDABackend()` for NVIDIA, `CPU()` for fallback
  - `kernel(grid_size; ndrange=...)` — launch syntax
- [ ] The kernel operates on flat 1D arrays. Each GPU thread handles one pixel
  of the final image.

### Phase 2 — Quaternion struct on GPU
- [ ] Create `src/gpu_types.jl`
- [ ] Define a GPU-friendly quaternion representation:
  ```julia
  struct GPUQuaternion{T<:Real}
      a::T
      b::T
      c::T
      d::T
  end
  ```
  (Or use a `StaticArrays.MVector{4,T}` — check if `Quaternionic.Quaternion`
  is GPU-compatible directly. If not, this fallback struct is needed.)
- [ ] Define `gpu_mul(q1, q2)` and `gpu_add(q1, q2)` and `gpu_abs2(q)` as
  inline functions — these must be pure element-wise operations since
  KernelAbstractions kernels cannot call external libraries.
- [ ] Define `gpu_qzero()`, `gpu_qone()` constructors

### Phase 3 — The GPU kernel
- [ ] Create `src/escape_kernel.jl`
- [ ] Write the kernel:
  ```julia
  @kernel function escape_time!(out, @Const(c_re), @Const(c_i),
                                  @Const(c_j), @Const(c_k),
                                  @Const(x_min), @Const(y_min),
                                  @Const(dx), @Const(dy),
                                  @Const(width), @Const(max_iter))
      idx = @index(Global)
      # Convert linear index to 2D pixel coordinates
      col = (idx - 1) % width + 1
      row = (idx - 1) ÷ width + 1
      # Compute quaternion from pixel position (slice plane: xy, others fixed)
      ...
      # Iterate q = q^2 + c
      ...
      # Store iteration count or -1
      out[idx] = ...
  end
  ```
- [ ] Key constraint: no dynamic dispatch inside the kernel. Everything must be
  statically typed. No `Quaternion()` constructor — use the raw struct initializer.
- [ ] The `@Const` macro prevents the kernel from accidentally modifying read-only
  input data.

### Phase 4 — Host-side launcher
- [ ] Create `src/gpu_runner.jl`
- [ ] Function `render_gpu(c::Quaternion, width, height, max_iter, backend) -> Matrix{Int}`
  1. Allocate output array on device: `CUDA.zeros(Int, width * height)`
  2. Compute bounds (xrange = [-2, 2], yrange = [-2, 2] or centered on c)
  3. Launch kernel with `escape_time!(backend)(out, ..., ndrange=(width*height,))`
  4. Wait for kernel: `KernelAbstractions.synchronize(backend)`
  5. Copy result back to host: `Array(out)`
  6. Reshape to `(height, width)` matrix
- [ ] Also implement `render_cpu(c, width, height, max_iter)` using straightforward
  nested loops for benchmarking comparison.

### Phase 5 — Benchmarking
- [ ] Create `src/benchmark.jl`
- [ ] Function `benchmark(c, resolutions)` that runs GPU and CPU versions at
  multiple resolutions and reports timing with `@time` or `BenchmarkTools.@btime`
  if the optional `BenchmarkTools` package is included.
- [ ] Generate a speedup plot: `GLMakie.lines(resolutions, cpu_time ./ gpu_time)`
- [ ] Typical expectations:
  - 512×512: 5-20x speedup
  - 2048×2048: 30-100x speedup (GPU is saturated, CPU pays quadratic cost)
  - Resolution where GPU kernel launch overhead dominates → find the crossover

### Phase 6 — Real-time display
- [ ] Create `src/gpu_gui.jl`
- [ ] Function `explore_gpu(c0)` — same UI as Project 01 but GPU-backed:
  - Render on GPU
  - Copy to host only for display (minimize host-device transfers)
  - Use `GLMakie.image!` with `Observable` to update without recreating the figure
  - Goal: 30+ FPS at HD resolution when changing `c` via slider
- [ ] Optional optimization: keep the output buffer on GPU and pass a
  `CUDA.Texture` directly to GLMakie if the backend supports it

### Phase 7 — Backend comparison
- [ ] Create `src/backend_compare.jl`
- [ ] Function `compare_backends(c, width, height, max_iter)`
  - Run with `CUDA.CUDABackend()` and `CPU()`
  - Verify outputs are identical (pixel-wise `all(result_gpu .== result_cpu)`)
  - Print timing for each
- [ ] This validates that the KernelAbstractions abstraction works correctly
  across backends.

### Phase 8 — Entry point
- [ ] Create `main.jl`:
  ```julia
  using Quaternionic, CUDA, KernelAbstractions, GLMakie
  include("src/gpu_types.jl")
  include("src/escape_kernel.jl")
  include("src/gpu_runner.jl")
  include("src/benchmark.jl")
  include("src/gpu_gui.jl")
  include("src/backend_compare.jl")

  # Quick benchmark then launch GUI
  c = Quaternion(-0.8, 0.156, 0.0, 0.0)
  compare_backends(c, 1024, 1024, 100)
  explore_gpu(c)
  ```

## Expected output
A GLMakie window with a 4K Julia set that updates at 60 FPS as you drag the
`c` parameter sliders. A benchmark report showing GPU speedup factors at
various resolutions.

## Edge cases
- No NVIDIA GPU → KernelAbstractions should fall back to CPU automatically
- CUDA out of memory at very high resolutions → automatically downsample or
  tile the computation
- Kernel timeouts: Windows/Linux has a 2-second TDR limit for single kernel
  launches → for very high max_iter, split work into multiple kernel launches
- Quaternion arithmetic on GPU: cannot use `Quaternionic.Quaternion` methods
  inside the kernel (they're not GPU-callable). All arithmetic must be
  re-implemented inline.
- Ensure all GPU arrays are properly freed to avoid memory leaks on repeated renders

## Testing
- [ ] Pixel-perfect match between CPU and GPU output for a 64×64 test image
- [ ] No CUDA errors after 100 consecutive renders (stress test)
- [ ] Memory usage remains stable during continuous rendering (no leak)
- [ ] Kernel launches correctly with ndrange > GPU thread count (CUDA grids are 2D)
