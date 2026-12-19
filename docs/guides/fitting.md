# Fitting & Optimizers

## Noise Modeling: Rician vs. Noiseless

- **`estimate_model(...)`** (**Recommended**): appends Rician mean correction (`<Model>RiceMean`) using `lowb_noisemap_path`. At high $b$-values where signal approaches the noise floor, uncorrected fits systematically overestimate $f$ and bias $t_{\text{ex}}$ and $D_e$.
- **`estimate_model_noiseless(...)`**: fits the noiseless forward model directly. Useful for synthetic phantoms or when no noise map is available.

## Choosing an NLS Optimizer (`nls_optimizer`)

Starting in **v2.0.0**, `estimate_model`, `estimate_model_noiseless`, and `estimate_model_preinitialized` accept `nls_optimizer`:

| Option | Algorithm | Characteristics |
| :--- | :--- | :--- |
| `'l-bfgs-b'` *(default)* | `scipy.optimize.minimize(method='L-BFGS-B')` on scalar MSE + analytical gradient | Exact backwards compatibility with `v1.4.3`; fast quasi-Newton updates. |
| `'trf'` | `scipy.optimize.least_squares(method='trf')` on residual vector + analytical Jacobian | Exploits Gauss–Newton Hessian curvature $J^\top J$ with native box constraints; typically fewer iterations and better conditioning on flat $t_{\text{ex}}$ valleys. |
| `'lm'` | `scipy.optimize.least_squares(method='lm')` via smooth `sin` box reparameterization | Classic Levenberg–Marquardt damping projected strictly inside parameter bounds. |

```python
from graymatter_swissknife import estimate_model

estimate_model(
    "Smex",
    dwi_path,
    bvals_path,
    delta_path,
    small_delta=10.0,
    lowb_noisemap_path=noisemap_path,
    out_path="out_smex_trf",
    mask_path=mask_path,
    nls_optimizer="trf",
)
```

!!! tip "Lowest-MSE Border Restarts"
    Whenever a voxel touches a parameter bound and multiple restarts are enabled (`max_nls_verif > 1`), the solver now tracks the objective value across restarts and always retains the **lowest-MSE** solution.

## Fixing Parameters & Adjusting Bounds

Both `fixed_parameters` and `adjust_parameter_limits` take a tuple matching the model's parameter order (with `None` for unchanged parameters). You may pass either `n_params` entries or `n_params - 1` entries (omitting `sigma` for Rician models).

```python
# Fix Di = 2.0 µm²/ms and restrict t_ex to [5, 100] ms in SMEX ([t_ex, Di, De, f])
estimate_model(
    "Smex",
    dwi_path,
    bvals_path,
    delta_path,
    small_delta=10.0,
    lowb_noisemap_path=noisemap_path,
    out_path="out_smex_constrained",
    mask_path=mask_path,
    fixed_parameters=(None, 2.0, None, None),
    adjust_parameter_limits=([5.0, 100.0], None, None, None),
)
```

Modifying bounds for a single run never mutates the model class defaults (`classic_limits`).

## Pre-Initialized NLS (`estimate_model_preinitialized`)

When you already have initial parameter maps (e.g. from a faster model or previous run) and want to skip the grid search:

```python
from graymatter_swissknife.estimate_model_preinitialized import estimate_model_preinitialized

estimate_model_preinitialized(
    "Smex",
    dwi_path,
    bvals_path,
    delta_path,
    small_delta=10.0,
    lowb_noisemap_path=noisemap_path,
    out_path="out_smex_preinit",
    preinit_params={
        "t_ex": "nexi_out/nexi_rice_mean_t_ex.nii.gz",
        "Di": "nexi_out/nexi_rice_mean_di.nii.gz",
        "De": "nexi_out/nexi_rice_mean_de.nii.gz",
        "f": "nexi_out/nexi_rice_mean_f.nii.gz",
    },
    mask_path=mask_path,
    nls_optimizer="trf",
)
```

Keys in `preinit_params` are case-insensitive; `sigma` is automatically loaded from `lowb_noisemap_path`.

## Fast Cohort Fitting with XGBoost

For large cohorts sharing the **exact same acquisition protocol** $(b, \Delta, \delta)$, you can train an XGBoost regressor once and apply it across subjects:

```python
estimate_model(
    "Smex",
    dwi_path,
    bvals_path,
    delta_path,
    small_delta=10.0,
    lowb_noisemap_path=noisemap_path,
    out_path="out_smex_xgb",
    mask_path=mask_path,
    optimization_method="XGBoost",
    xgboost_model_path="models/cohort_smex.json",
    retrain_xgboost=False,
    force_cpu=False,
)
```

!!! warning "NLS vs. XGBoost Accuracy"
    NLS remains the gold standard for unbiased parameter estimation. XGBoost produces smoother maps in minutes on large cohorts, but its accuracy depends on matching the training noise distribution and acquisition protocol closely.
