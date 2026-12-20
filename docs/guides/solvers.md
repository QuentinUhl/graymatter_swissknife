# Fast Solvers & Performance

Starting in **v2.0.0**, `graymatter_swissknife` ships exact, accelerated forward and Jacobian solvers (**`NEXI fast`** and **`SMEX fast`**) together with a cubic-Hermite Rician lookup table, an optimized multi-dimensional grid search, and chunked parallel NLS. All accelerations evaluate the **exact same biophysical equations** as `v1.4.3` (no surrogate approximations are introduced).

Install optional `numba` JIT acceleration for maximum speed:

```console
pip install "graymatter_swissknife[fast]"
```

When `numba` is not installed, every solver automatically falls back to a mathematically identical vectorized pure-NumPy backend.

---

## `NEXI fast` (`nexi_fast.py`)

In narrow-pulse `NEXI` and `NEXI-Dot`, the powder-averaged Kärger signal integrates the orientation kernel $M(\varepsilon)$ over $\varepsilon = \cos\theta \in [0, 1]$:

$$
\bar{S}(b, t_d) = \int_0^1 M(\varepsilon;\, b, t_d, t_{\text{ex}}, D_i, D_e, f)\,\mathrm{d}\varepsilon.
$$

In [nexi_fast.py](https://github.com/QuentinUhl/graymatter_swissknife/blob/main/src/graymatter_swissknife/models/NEXI/functions/nexi_fast.py):

1. **32-point Gauss–Legendre quadrature**: replaces adaptive Python `scipy.integrate.quad_vec` over $[0, 1]$, matching `quad_vec(epsabs=1e-14)` to **`< 1e-15`** (signal) and **`< 1e-14`** (analytical Jacobian) up to $b = 25\,\text{ms}/\mu\text{m}^2$ and $t_{\text{ex}} \in [0.3, 500]\,\text{ms}$.
2. **Joint signal & Jacobian evaluation**: computes the scalar MSE and its analytical gradient in a single pass (`get_mse_and_jacobian` with `jac=True` in `L-BFGS-B`).
3. **Parallel batched dictionary evaluation**: accelerates `Nexi`, `NexiRiceMean`, `NexiDot`, and `NexiDotRiceMean` by **~50–60× in pure NumPy** and **~140–370× with `numba`** (and **> 1,000×** for grid-search dictionary construction).

---

## `SMEX fast` (`smex_fast.py`)

In `SMEX` (wide-pulse `NEXI`), the finite-pulse Kärger ODE over gradient pulse 1 ($[0, \delta]$), mixing interval ($[\delta, \Delta]$), and pulse 2 ($[\Delta, \Delta + \delta]$) is:

$$
\frac{\mathrm{d}\mathbf{S}}{\mathrm{d}t} = \left(\mathbf{R} - q(t)^2 \mathbf{D}(\varepsilon)\right)\mathbf{S}(t), \qquad \mathbf{S}(0) = \begin{pmatrix} f \\ 1 - f \end{pmatrix},
$$

where $\varepsilon = \cos\theta \in [0, 1]$ is integrated via Gauss–Legendre quadrature over the sphere.

In [smex_fast.py](https://github.com/QuentinUhl/graymatter_swissknife/blob/main/src/graymatter_swissknife/models/NEXI/functions/smex_fast.py) (used by default in `Smex`, `SmexRiceMean`, `Sandix`, and `SandixRiceMean`):

1. **Detailed-balance symmetrization**: transforms $\mathbf{R}$ into a symmetric matrix via $\Pi = \operatorname{diag}(\sqrt{f}, \sqrt{1-f})$, making the Pulse-2 propagator the exact transpose of the Pulse-1 propagator ($\mathbf{U}_{\text{pulse2}} = \mathbf{U}_{\text{pulse1}}^{\top}$).
2. **4th-order Commutator-Free Magnus (`CF4:2`)**: integrates Pulse 1 directly using closed-form $2\times 2$ symmetric matrix exponentials with adaptive step count (forward error $< 10^{-7}$ across the entire parameter domain, and $< 10^{-13}$ agreement with `NEXI` in the narrow-pulse limit $\delta \to 0$).
3. **Exact analytical Fréchet Jacobian**: replaces the truncated 6-term BCH/Lie expansion of `scipy_smex_legacy.py` (which diverged at large $b D_i$), giving machine-consistent gradients for `L-BFGS-B`, `TRF`, and `LM`.
4. **Batched grid-search evaluation**: optional `numba` JIT gives **~150–270× speedup** over legacy `SMEX`; the pure-NumPy fallback is **~30–50× faster** and numerically identical.

### Preserving Legacy `v1.4.3` Implementations (`models/legacy/`)

All frozen pre-v2.0.0 (`v1.4.3`) SciPy reference solvers (`scipy_nexi_legacy`, `scipy_nexi_dot_legacy`, `scipy_smex_legacy`, `scipy_sphere_legacy`, `rice_mean_legacy`, `scipy_sandi_legacy`, `scipy_sandix_legacy`) are centralized in `graymatter_swissknife.models.legacy` and continuously verified against the `v2.x` solvers in `tests/graymatter_swissknife/models/test_v2_vs_legacy.py` (checking both machine-level equivalence and bug/Jacobian/speed improvements).

To reproduce pre-v2.0.0 `SMEX` runs explicitly:

```python
from graymatter_swissknife import estimate_model
from graymatter_swissknife.models.NEXI import Smex, SmexLegacy

# Via the high-level pipeline:
estimate_model("SmexLegacy", ...)

# Or directly via the model class:
model = Smex(backend="legacy")  # identical to SmexLegacy()
```

---

## Murday–Cotts Sphere (`SANDI` / `SANDIX`), Rician LUT & Parallel NLS

- **Fused Numba/NumPy Murday–Cotts sphere kernel** (`scipy_sphere.py`): precomputes the 63 spherical Bessel roots and weights once at import and evaluates signal and analytical radius derivative in a single pass using 3 exponentials instead of 8 (~10× faster sphere evaluation, **~2.5–2.7× faster** end-to-end NLS for `SandiRiceMean` and `SandixRiceMean`, exact to `< 1e-14`).
- **Shared cubic-Hermite Rician LUT** (`rice_mean.py`): evaluates both $\mathrm{rice\_mean}(\nu, \sigma)$ and its derivative $\partial\mathrm{rice\_mean}/\partial\nu$ without calling `scipy.special.hyp1f1` at runtime (max relative error `< 2e-12` everywhere on $[0, \infty)$), accelerating Rician grid lookup by **~350×** and speeding up `*RiceMean` NLS iterations.
- **Optimized multi-dimensional grid search** (`gridsearch.py`): samples strictly positive scale parameters (`t_ex`, `rs`) in log-space (`geomspace`), pre-filters unphysical $D_i < D_e$ grid points before dictionary evaluation, uses balanced per-model resolutions, and matches noiseless/Rician dictionaries via fused parallel Numba kernels.
- **Chunked parallel NLS** (`nls.py`): dispatches contiguous voxel chunks across workers instead of one IPC task per voxel, with optional deterministic per-voxel seeding (`seed=...`) invariant to `n_cores`.

!!! highlight "Runs on a personal PC (no HPC required!)"
    Measured with `graymatter_swissknife[fast]` on real 2.0 mm isotropic human multi-shell dMRI datasets (Connectom 2.0 15 shells & 3T Prisma 16 shells, Rician-corrected `*RiceMean`, `L-BFGS-B`, 24-core personal desktop; multiply by ~2–3× on an 8-core laptop):

    | Model | Cortex (~60–73k voxels) | Whole brain (~150–170k voxels) |
    | :--- | :---: | :---: |
    | **`NexiRiceMean`** | **~35 s – 1 min** | **~1.5 – 2 min** |
    | **`SandiRiceMean`** | **~1 – 1.5 min** | **~3 – 3.5 min** |
    | **`SmexRiceMean`** | **~1.5 – 2.5 min** | **~3.5 – 5.5 min** |
    | **`SandixRiceMean`** | **~3 – 6 min** *(~3 – 5 min with `nls_optimizer="trf"`)* | **~7 – 14 min** *(~7 – 11 min with `"trf"`)* |
