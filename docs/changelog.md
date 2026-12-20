# Changelog & Migration Guide

## v2.0.1

- **Accelerated `SANDI` & `SANDIX` (fused Murday–Cotts sphere kernel)**:
    - Precomputed spherical Bessel roots/weights and added fused Numba/NumPy kernels in `scipy_sphere.py` (exact to `< 1e-14`, ~10× faster sphere signal + derivative evaluation).
    - Eliminated duplicate `erf`/`exp` evaluations in `scipy_sandi.py`, removed intermediate array copies in `scipy_sandix.py`, and added a 1D contiguous fast-path in `smex_fast.py` — speeding up `SandiRiceMean` by **~2.3–2.7×** and `SandixRiceMean` by **~1.6–2.4×** (up to **2.4×** with `nls_optimizer="trf"`).
- **Centralized `models/legacy/` subpackage & equivalence test suite**:
    - Preserved all frozen `v1.4.3` SciPy reference implementations (`NEXI`, `NEXI-Dot`, `SMEX`, `sphere`, `rice_mean`, `SANDI`, `SANDIX`) under `graymatter_swissknife.models.legacy` (with backward-compatible re-export in `NEXI/functions/scipy_smex_legacy.py`).
    - Added `tests/graymatter_swissknife/models/test_v2_vs_legacy.py` verifying mathematical equivalence and numerical/bug-fix superiority of every `v2.x` solver against `v1.4.3`.
- **Documentation & README**:
    - Embedded the updated gray matter models overview diagram (`gm_models.png`) in `README.md` with PyPI-safe raw GitHub URLs and added real-world personal-PC runtime benchmarks (showing no HPC is required for single-subject fits).

## v2.0.0

### Highlights

- **Fast exact `NEXI`, `NEXI-Dot`, `SANDI`, `SANDIX` & Rician grid search**:
    - Replaced adaptive Python `quad_vec` with 32-point Gauss–Legendre quadrature (`nexi_fast.py`), matching `quad_vec(epsabs=1e-14)` to **`< 1e-15`** (signal) and **`< 1e-14`** (Jacobian) up to $b = 25\,\text{ms}/\mu\text{m}^2$.
    - **~50–60× faster** in pure NumPy and **~140–370× faster** with optional `numba` (~15 ms vs ~20 s for the 11,520-point grid search dictionary).
    - Added exact batched dictionary evaluation (`get_signal_batch`) and single-pass `L-BFGS-B` (`jac=True`) across `Nexi`, `Smex`, `Sandi`, `Sandix`, and their `*RiceMean` variants.
    - Accelerated Rician evaluation (`rice_mean`, `rice_mean_and_jacobian`, and `gridsearch.py`) via a shared exact cubic-Hermite lookup table (max relative error `< 2e-12` vs `hyp1f1`, **~350×** faster Rician grid lookup) and fixed 2D-protocol Jacobian broadcasting.
    - Optimized multi-dimensional grid search (log-spaced `t_ex`/`rs`, $D_i \ge D_e$ pre-filtering, balanced grid resolutions, fused Numba noiseless argmin) and chunked `nls_parallel` worker dispatch to eliminate per-voxel IPC overhead.
- **Robust `b`-value handling & deterministic seeding**:
    - Automatic unit conversion (`s/mm²` $\to$ `ms/µm²` with warning when $\max(b) > 100$) applied *before* shell grouping in both `powder_average` and `normalize_sigma`.
    - Added standalone opt-in `clean_bvalues` helper (and `gmsk clean-bvals` CLI) to snap jittered scanner `.bval` files into clean nominal shells *before* fitting, keeping `powder_average` and `normalize_sigma` strictly exact (no silent merging).
    - Added optional `seed` argument across grid search, chunked NLS, and all estimation pipelines for bit-for-bit reproducibility invariant to `n_cores`.
- **Multi-$\delta$ protocol support**:
    - `small_delta` now accepts either a scalar `float` or a path to a `.sdelta` per-volume text file (automatically powder-averaged into `powderaverage.sdelta`).
- **Fast exact `SMEX` solver (now default)**:
    - Detailed-balance Pulse-1 symmetrization + 4th-order Commutator-Free Magnus (`CF4:2`) integration + exact analytical Fréchet Jacobian in `smex_fast.py`.
    - ~30–50× faster in pure NumPy and ~150–270× faster with optional `numba` (`pip install "graymatter_swissknife[fast]"`).
    - Automatically accelerates and fixes Jacobian accuracy for `Smex`, `SmexRiceMean`, `Sandix`, and `SandixRiceMean`.
- **Legacy `SMEX` preserved**:
    - Original pre-v2.0.0 SciPy implementation moved to `scipy_smex_legacy.py` and exposed as `SmexLegacy`, `SmexRiceMeanLegacy`, and `Smex(backend="legacy")`.
- **Optional NLS optimizers**:
    - Added `nls_optimizer` argument (`'l-bfgs-b'` default, `'trf'`, `'lm'`) across `estimate_model`, `estimate_model_noiseless`, and `estimate_model_preinitialized`.
    - Border-touch restarts now keep the lowest-MSE solution.
- **Removal of `GEM`**:
    - `Gem` and `GemRiceMean` have been removed because the previous exchanging-sphere approximation is inaccurate outside narrow regimes. Requesting `find_model("Gem")` raises an informative `ValueError`.
- **Packaging, CLI, CI & Code Quality**:
    - Requires Python `>= 3.11`; lightweight core dependencies (`numpy`, `scipy`, `nibabel`, `tqdm`, `joblib`) with optional extras `[fast]` (`numba`), `[ml]` (`xgboost`, `scikit-learn`, `matplotlib`), `[all]`, `[dev]`, and `[docs]`.
    - Added console entry points (`gmsk`, `gmsk-estimate`, `gmsk-estimate-noiseless`, `gmsk-powder-average`), `python -m graymatter_swissknife`, and PEP 561 `py.typed` marker.
    - Added `pre-commit` (`v6.0.0`), `ruff` (`v0.17.8`), `mypy` (`v2.5.0`), MkDocs Material documentation, and GitHub Actions CI/Docs/Publish workflows.

### Important Bug Fixes in v2.0.0

- **`SandixRiceMean.constr_on_diffusivities`**: fixed copy-pasted indices `(0, 1)` $\to$ `(1, 2)` so $D_i \ge D_e$ is enforced instead of swapping $t_{\text{ex}}$ and $D_i$.
- **`recompute_estimated_signal`**: fixed `AcquisitionParameters` attribute access, noiseless execution (no `normalized_sigma.nii.gz` required), mask indexing, and `XGBoost` + `compute_error=True` on Rician models.
- **`estimate_model_preinitialized`**: fixed `parameter_names.lower()` crash on `list`, handling of `sigma` in full/partial preinitialization, and mask consistency.
- **`scipy_sphere` & `scipy_cylinder`**: replaced `np.max(ndim1, ndim2)` with `max(...)` so array-valued `small_delta` works without `AxisError`.
- **`scipy_sandi`**: fixed 2D protocol Jacobian transpose (`np.stack(..., axis=-1)`).
- **`scipy_nexi_dot`**: fixed `IndexError` in `nexi_dot_jacobian` at `tex == 0`.
- **Immutability of `classic_limits`**: every model copies `param_lim` on instantiation so `adjust_parameter_limits` / `fixed_parameters` never mutate class defaults.
- **CLI & security**: added missing `model_name` positional argument and proper boolean parsing to CLI entry points; replaced `eval()` in `find_model` with an explicit `_MODEL_REGISTRY` dictionary.

### Migrating from v1.4.3 to v2.0.0

1. **Standard `NEXI`, `SMEX`, `SANDI`, `SANDIX` calls**: no API changes required — existing `estimate_model(...)` calls continue to work with `L-BFGS-B` as default, while `SMEX` and `SANDIX` become dramatically faster and numerically cleaner.
2. **Exact reproduction of pre-v2.0.0 `SMEX` runs**:
    - Use `model_name="SmexLegacy"` in v2.0.0, **or**
    - Pin the exact published snapshot via git tag **`v1.4.3`**:
      ```bash
      pip install "git+https://github.com/QuentinUhl/graymatter_swissknife.git@v1.4.3"
      ```
3. **If you used `GEM`**: checkout tag `v1.4.3` for historical comparisons, or use `Smex` / `Sandix` in `v2.0.0`.
