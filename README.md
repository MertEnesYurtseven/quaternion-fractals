# Quaternion & Octonion Fractals in Julia (GPU-Accelerated)

A 10-project suite exploring 4D quaternion and 8D octonion fractals, automatic differentiation, symbolic algebra, dynamical systems, and CUDA GPU acceleration in Julia.

---

## Global Run Conventions

Run all commands from the repository root (`/home/mert/Desktop/quaternion-fractals`):

### 1. GUI vs. Headless Mode
- **Interactive GUI mode** (opens GLMakie window and stays open until closed):
  ```bash
  julia --threads=auto --project=. projects/<project>/main.jl
  ```
- **Headless / batch render mode** (saves PNG/TOML outputs to `projects/<project>/output/` and exits without blocking):
  ```bash
  HEADLESS=1 julia --threads=auto --project=. projects/<project>/main.jl
  ```
  > Note: GLMakie uses OpenGL for offscreen PNG export as well, so on a purely headless server without an X display, wrap with `xvfb-run -a HEADLESS=1 julia ...`. On a desktop session with `DISPLAY` set, `HEADLESS=1` works directly without opening an interactive window.

### 2. Specifying GPU vs. CPU
- **GPU (default when CUDA is functional)**:
  ```bash
  USE_GPU=1 julia --threads=auto --project=. projects/<project>/main.jl
  ```
- **Force CPU only** (disables CUDA kernels and uses multithreaded CPU / `KernelAbstractions.CPU()`):
  ```bash
  USE_GPU=0 julia --threads=auto --project=. projects/<project>/main.jl
  ```
- **Hard-disable CUDA at driver level** (even hides the GPU from `CUDA.functional()`, useful for fallback testing):
  ```bash
  CUDA_VISIBLE_DEVICES="" julia --threads=auto --project=. projects/<project>/main.jl
  ```
- **Programmatic API**: Most grid/field/explorer functions accept `use_gpu::Bool=CUDA.functional()` (or `backend=CUDA.CUDABackend()` vs. `KernelAbstractions.CPU()` in Project 04 and Project 08). Project 10 also has an interactive **Use GPU** toggle in the bottom control bar.

### 3. Running Unit Tests
```bash
julia --threads=auto --project=. projects/<project>/test/runtests.jl
```

---

## Project Reference (Commands, Math & Julia Architecture)

### Project 01 — Quaternion Julia Set Explorer (`projects/01-julia-explorer`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/01-julia-explorer/main.jl`
- **GUI (CPU):** `USE_GPU=0 julia --threads=auto --project=. projects/01-julia-explorer/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/01-julia-explorer/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/01-julia-explorer/test/runtests.jl`
- **Math:** Iterates the 4D quaternion quadratic map $q_{n+1} = q_n^2 + c$ in $\mathbb{H}$ with escape criterion $|q_n|^2 > 4$. Slices the 4D filled Julia set along any of the 6 coordinate planes (`:xy, :xz, :xw, :yz, :yw, :zw`), fixing the other two components at $0$. For $c = 0$, the filled Julia set is the unit 4-ball $|q| \le 1$; for $c = -2$, it collapses to the real interval $[-2, 2]$.
- **Julia:** Disambiguates `Quaternionic.Quaternion` from `Makie.Quaternion`. Uses unrolled component arithmetic (`escape_time.jl`), a `KernelAbstractions` + `CUDA` slice kernel (`slice_grid.jl`) with `Threads.@threads` CPU fallback, and reactive `GLMakie` `Observable`/`lift` pipelines with 4 sliders, slice-plane `Menu`, keyboard shortcuts (arrows nudge $c$, Space resets, `S` saves PNG), and zoom-synced `Axis` limits.

---

### Project 02 — Mandelbulb Distance Estimator (`projects/02-mandelbulb-de`)
- **GUI (GPU + CPU comparison):** `julia --threads=auto --project=. projects/02-mandelbulb-de/main.jl`
- **Headless:** `HEADLESS=1 julia --threads=auto --project=. projects/02-mandelbulb-de/main.jl`
- **CPU-only:** `CUDA_VISIBLE_DEVICES="" HEADLESS=1 julia --threads=auto --project=. projects/02-mandelbulb-de/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/02-mandelbulb-de/test/runtests.jl`
- **Math:** Ray-marches a 3D slice of the 4D quaternion Julia/Mandelbulb set using the Hubbard–Douady distance estimator $d(q_0) = \tfrac{1}{2}|q_n|\ln|q_n| / \|J_n\|_2$. Because quaternion multiplication is non-commutative, the Fréchet derivative of $f(q) = q^2$ is $Df_q(h) = qh + hq$ (not $2qh$), propagated across all 4 basis directions $\{1,i,j,k\}$ to form the exact $4\times 4$ Jacobian $J_n$ and its spectral norm $\|J_n\|_2$. Surfaces are shaded via finite-difference normals, Blinn–Phong lighting, and 5-step ambient occlusion.
- **Julia:** Compares hand-coded Jacobian propagation (`de_hand.jl`) against `ForwardDiff.jacobian` over generic `Quaternion{Dual}` iterates (`de_autodiff.jl`) to machine precision (`~8.9e-16` max depth difference). Includes a CUDA `KernelAbstractions` ray-marching kernel with power-iteration spectral norm (`ray_march.jl`) alongside multithreaded CPU rendering (`render_3d.jl`).

---

### Project 03 — Fractal Dimension vs. Parameter (`projects/03-fractal-dimension-sweep`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/03-fractal-dimension-sweep/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/03-fractal-dimension-sweep/main.jl`
- **Headless (CPU):** `USE_GPU=0 HEADLESS=1 julia --threads=auto --project=. projects/03-fractal-dimension-sweep/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/03-fractal-dimension-sweep/test/runtests.jl`
- **Math:** Sweeps $c$ along three 1D paths—the real axis $c \in [-2, 0.5]$, a complex loop $c(\theta) = -0.75 + 0.1e^{i\theta}$, and the exact Mandelbrot main cardioid boundary $c(t) = \tfrac{1}{2}e^{it} - \tfrac{1}{4}e^{2it}$—computing the box-counting (capacity, $q=0$) dimension $D_0 \in [0, 2]$ of each 2D Julia slice and checking multi-resolution convergence as $1/\text{grid\_size} \to 0$.
- **Julia:** Generates binary escape masks on GPU (`binary_julia.jl`), converts them to `StateSpaceSet` for `FractalDimensions.generalized_dim(..., q=0)` alongside a fast dyadic box counter (`dimension_wrapper.jl`), parallelizes parameter sweeps with `Threads.@threads` (`sweep.jl`), and renders 2D dimension curves, convergence plots, and a 3D `Axis3` surface landscape (`plot_dimension.jl`, `convergence.jl`).

---

### Project 04 — GPU Escape-Time Fractal Kernel (`projects/04-gpu-escape-kernel`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/04-gpu-escape-kernel/main.jl`
- **GUI (CPU):** `USE_GPU=0 julia --threads=auto --project=. projects/04-gpu-escape-kernel/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/04-gpu-escape-kernel/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/04-gpu-escape-kernel/test/runtests.jl`
- **Math:** Same 4D quaternion Julia escape-time dynamics $q_{n+1} = q_n^2 + c$, scaling pixel grids up to 4K UHD ($3840\times 2160 = 8.29\text{M}$ orbits) and verifying exact floating-point parity between CPU and GPU execution.
- **Julia:** Defines an `isbits` `GPUQuaternion{T}` struct (`gpu_types.jl`) with pure inline Hamilton arithmetic and zero dynamic dispatch inside `@kernel function escape_time!` (`escape_kernel.jl`). Supports backend-agnostic `CUDA.CUDABackend()` and `KernelAbstractions.CPU()` execution, automatic row tiling for large resolutions, explicit `CUDA.unsafe_free!` memory management, reusable `GPURenderContext` buffers for real-time GLMakie rendering (`gpu_gui.jl`), and resolution speedup benchmarking (`benchmark.jl`, `backend_compare.jl`).

---

### Project 05 — Lyapunov Map of Quaternion Julia Sets (`projects/05-lyapunov-map`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/05-lyapunov-map/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/05-lyapunov-map/main.jl`
- **Headless (CPU):** `USE_GPU=0 HEADLESS=1 julia --threads=auto --project=. projects/05-lyapunov-map/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/05-lyapunov-map/test/runtests.jl`
- **Math:** Computes the maximal Lyapunov exponent $\lambda = \lim_{N\to\infty} \frac{1}{N}\sum_{k=1}^N \ln\|J(q_k) v_k\|$ and full 4-exponent spectrum $\{\lambda_1, \dots, \lambda_4\}$ plus Pesin's Kolmogorov–Sinai entropy $h_{\text{KS}} = \sum \max(0, \lambda_i)$. Analytically proves that the $4\times 4$ Jacobian of $q^2$ has exact singular values $\{2|q|, 2|q|, 2|a|, 2|a|\}$ (spectral norm $2|q|$, $|\det J| = 16 a^2 |q|^2$). Recovers $\lambda = -\infty$ at superstable $c=0$ and $\lambda = \ln 2 \approx 0.6931$ at chaotic $c=-2$.
- **Julia:** Wraps the map as a `DeterministicIteratedMap` + `TangentDynamicalSystem` with `ChaosTools.lyapunov` and `lyapunovspectrum` (`quaternion_ds.jl`, `lyapunov_field.jl`), runs a CUDA `KernelAbstractions` tangent-vector propagation kernel for 512×512 parameter-plane and Julia-plane grids (`lyapunov_grid.jl`), and plots diverging `:coolwarm` heatmaps beside escape-time maps (`lyapunov_plot.jl`).

---

### Project 06 — Basin of Attraction Atlas (`projects/06-basin-atlas`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/06-basin-atlas/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/06-basin-atlas/main.jl`
- **Headless (CPU):** `USE_GPU=0 HEADLESS=1 julia --threads=auto --project=. projects/06-basin-atlas/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/06-basin-atlas/test/runtests.jl`
- **Math:** Maps basins of attraction for the three cube roots of unity solving $q^3 - (1-\varepsilon) = 0$. Exploits the algebraic fact that $f(q) = q^3 - (1-\varepsilon) \in \text{span}\{1,q\}$ commutes with $q$, reducing the full $4\times 4$ quaternion Newton solve $q^2 h + qhq + hq^2 = f(q)$ to the matrix-free quaternion update $q_{n+1} = \frac{2}{3}q_n + \frac{1-\varepsilon}{3}q_n^{-2}$ (plus a relaxed $\omega$-damped solver for smoother comparison). Computes global and spatial basin entropy $S_b$, local basin stability, boundary fractal dimension ($D \approx 1.48 > 1$, Wada boundaries), and 3D rotation-operator basins ($q v \bar{q}$).
- **Julia:** Implements GPU-accelerated `KernelAbstractions` basin kernels (`basin_grid.jl`), root detection and matrix-free Newton algebra (`roots.jl`, `basin_iteration.jl`, `newton_basin.jl`), basin statistics (`basin_stats.jl`), quaternion 3D rotation basins (`rotation_basins.jl`), and discrete heatmaps, pie charts, and entropy-vs-$\varepsilon$ sweeps (`basin_plot.jl`).

---

### Project 07 — Symbolic Quaternion Formula Derivation (`projects/07-symbolic-derivation`)
- **GUI (CPU):** `julia --threads=auto --project=. projects/07-symbolic-derivation/main.jl`
- **Headless (CPU):** `HEADLESS=1 julia --threads=auto --project=. projects/07-symbolic-derivation/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/07-symbolic-derivation/test/runtests.jl`
- *(Pure symbolic algebra & CPU SIMD codegen — `USE_GPU` is not applicable.)*
- **Math:** Symbolically derives $q^2$, $q^3$ (confirming $q^2 q = q q^2$), $q^4$ (Chebyshev polynomial form), commutator $[q,p] = 2(\text{Im}(q)\times \text{Im}(p))$, anticommutator $\{q,p\}$, Hamilton reduction rules ($i^2=j^2=k^2=ijk=-1$, non-commutative $ij=-ji=k$), quaternion Möbius transformations $(Aq+B)(Cq+D)^{-1}$, symbolic polynomial distance-estimator Jacobians, and the quaternion exponential $\exp(\theta\hat{u}) = \cos\theta + \hat{u}\sin\theta$.
- **Julia:** Uses a non-commutative `SymQuat` wrapper over `Symbolics.Num` plus `Quaternionic.Quaternion{Num}` (`symbolic_quat.jl`, `derive_powers.jl`, `simplify_quat.jl`), compiles expressions via `Symbolics.build_function` (`generate_code.jl`), generates `@inline @fastmath` `SVector{4,Float64}` kernels verified for 0-byte heap allocations and SIMD assembly via `InteractiveUtils.code_native` (`static_compile.jl`), and benchmarks all three approaches with a `GLMakie.barplot` (`compare_symbolic.jl`).

---

### Project 08 — 4D/8D Octonion Fractal Slicer (`projects/08-octonion-slicer`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/08-octonion-slicer/main.jl`
- **GUI (CPU):** `USE_GPU=0 julia --threads=auto --project=. projects/08-octonion-slicer/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/08-octonion-slicer/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/08-octonion-slicer/test/runtests.jl`
- **Math:** Extends Julia iteration to the 8D non-associative, alternative normed division algebra of octonions $\mathbb{O}$ across all $\binom{8}{2} = 28$ 2D coordinate planes. Demonstrates Artin's theorem (single-element powers $o^p$ and flexible products $(oc)o = o(co)$ are unambiguous), Moufang orthogonality of the associator $[x,c,d]$ to $c$ and $d$, and genuine non-associative escape divergence between $((o^2)c)d + k$ and $(o^2)(cd) + k$ when a 4th independent octonion $k$ breaks $G_2$ norm symmetry.
- **Julia:** Implements an `isbits` `GPUOctonion{T}` struct with the exact 64-multiplication Cayley–Dickson table matching `Octonions.jl` bit-for-bit (`gpu_octonion.jl`), a `KernelAbstractions` CUDA/CPU slicer kernel (`gpu_octonion_runner.jl`, `slicer.jl`), an automated parameter finder maximizing non-associativity differences (`nonassociative_demo.jl`), and an interactive GLMakie 8D explorer with plane dropdowns, 6 fixed-dimension sliders, power slider, and "Random Explore" button (`octonion_gui.jl`).

---

### Project 09 — Quaternion Newton Fractal with Autodiff (`projects/09-newton-fractal`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/09-newton-fractal/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/09-newton-fractal/main.jl`
- **Headless (CPU):** `USE_GPU=0 HEADLESS=1 julia --threads=auto --project=. projects/09-newton-fractal/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/09-newton-fractal/test/runtests.jl`
- **Math:** Solves quaternion nonlinear systems $q^n - 1 = 0$ ($n=3,4,\dots$), the 5th cyclotomic polynomial $q^4+q^3+q^2+q+1=0$, rational ratios $(q^3-1)/(3q^2)$, and transcendental $\exp(q)-1=0$. Compares analytic Fréchet Jacobians $D_q[h] = \sum_{m=0}^{n-1} q^m h q^{n-1-m}$ against automatic differentiation, extends basins to 3D slices of $\mathbb{H}$, and compares linear (Damped), superlinear (Broyden), quadratic (Standard Newton), and cubic (Halley's method via second directional derivative) convergence rates.
- **Julia:** Uses `ForwardDiff.jacobian` on `SVector{4}` and nested `ForwardDiff.derivative` for Halley's method (`forwarddiff_newton.jl`, `newton_variants.jl`), cycle-detecting root iteration (`root_detection.jl`), CUDA `KernelAbstractions` 2D & 3D basin kernels (`newton_3d_slice.jl`), and `GLMakie.volume!` / `contour!` 3D boundary isosurface rendering.

---

### Project 10 — Chaos Explorer Dashboard (`projects/10-chaos-dashboard`)
- **GUI (GPU):** `julia --threads=auto --project=. projects/10-chaos-dashboard/main.jl`
- **GUI (CPU):** `USE_GPU=0 julia --threads=auto --project=. projects/10-chaos-dashboard/main.jl`
- **Headless (GPU):** `HEADLESS=1 julia --threads=auto --project=. projects/10-chaos-dashboard/main.jl`
- **Headless (CPU):** `USE_GPU=0 HEADLESS=1 julia --threads=auto --project=. projects/10-chaos-dashboard/main.jl`
- **Tests:** `julia --threads=auto --project=. projects/10-chaos-dashboard/test/runtests.jl`
- **Math:** Unifies four coupled views of $q_{n+1} = q_n^2 + c$: (1) 2D quaternion Julia slice, (2) parameter-plane Lyapunov exponent map + clicked-orbit $\lambda(q_0)$, (3) live box-counting fractal dimension $D \in [0, 2]$ with regression uncertainty and high-res refinement, and (4) real-axis period-doubling bifurcation cascade with live $\operatorname{Re}(c)$ cursor and 4-component $(1,i,j,k)$ orbit time series.
- **Julia:** Coordinates all panels through `DashboardState` (TOML save/load via stdlib `TOML`) and `DashboardObservables` (`dashboard_state.jl`), a priority-ordered, throttled, atomic-token-cancellable recompute pipeline (`compute_pipeline.jl`), CUDA kernels with live CPU/GPU toggle (`panel_julia.jl`, `panel_lyapunov.jl`), linked click/hover/zoom/double-click reset callbacks (`dashboard_interactions.jl`), 4K PNG export (`dashboard_layout.jl`), and per-panel latency profiling (`dashboard_profile.jl`).
