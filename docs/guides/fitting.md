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

!!! tip "Lowest-MSE Border Restarts & Reproducible Seeds"
    Whenever a voxel touches a parameter bound and multiple restarts are enabled (`max_nls_verif > 1`), the solver tracks the objective value across restarts and always retains the **lowest-MSE** solution. Pass `seed=42` (or `--seed 42` on the CLI) for bit-for-bit reproducible grid-search jitter and NLS restarts invariant to `n_cores`.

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

For large cohorts sharing the **exact same acquisition protocol** $(b, \Delta, \delta)$, install the optional ML extra (`pip install "graymatter_swissknife[ml]"`) and train an XGBoost regressor once to apply across subjects:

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

## Recomputing Predicted Signal and Signal MSE

By default (`compute_error=True`), `estimate_model` and `estimate_model_noiseless` automatically evaluate the fitted forward model on every masked voxel and save:

- **`<model>_estimated_signal.nii.gz`**: 4D predicted powder-averaged signal $\hat{S}_j$ across all $(b, \Delta)$ shells.
- **`<model>_mse.nii.gz`**: 3D voxelwise Mean Squared Error against the measured powder-averaged signal:

$$
\text{MSE} = \frac{1}{N_{\text{acq}}} \sum_{j=1}^{N_{\text{acq}}} \left(\bar{S}_{\text{meas}, j} - \hat{S}_j\right)^2.
$$

Set `compute_error=False` if you wish to skip this step during fitting.

### Recomputing Error Standalone from Existing Parameter Maps

If you already have fitted parameter NIfTI maps in `out_path` (e.g. from a previous run with `compute_error=False` or from `estimate_model_preinitialized`), you can recompute the predicted signal and MSE directly with `recompute_estimated_signal`:

```python
import nibabel as nib
import numpy as np
from graymatter_swissknife.models.find_model import find_model
from graymatter_swissknife.models.parameters.acq_parameters import AcquisitionParameters
from graymatter_swissknife.nls.recompute_estimated_signal import recompute_estimated_signal

out_path = "derivatives/smex_out"
model = find_model("SmexRiceMean")  # or "Smex" for noiseless fits

# Load cached acquisition protocol and mask from out_path
pa_npz = np.load(f"{out_path}/powderaverage_signal.npz")
acq_param = AcquisitionParameters(pa_npz["b"], pa_npz["delta"], small_delta=10.0)
mask = pa_npz["mask"].astype(bool)

# Stack fitted NIfTI parameter maps into shape (N_masked, n_params)
param_names = model.param_names[:-1] if model.has_noise_correction else model.param_names
cols = [
    nib.load(f"{out_path}/{model.name.lower()}_{p.lower()}.nii.gz").get_fdata()[mask]
    for p in param_names
]
if model.has_noise_correction:
    cols.append(pa_npz["sigma"])
estimations = np.column_stack(cols)

recompute_estimated_signal(
    estimations=estimations,
    microstruct_model=model,
    acq_param=acq_param,
    powder_average_path=f"{out_path}/powderaverage_dwi.nii.gz",
    updated_mask_path=f"{out_path}/updated_mask.nii.gz",
    out_path=out_path,
    n_cores=-1,
)
```

!!! note "Overwriting Existing Error Maps"
    If `<model>_estimated_signal.nii.gz` or `<model>_mse.nii.gz` already exists in `out_path`, `recompute_estimated_signal` will not overwrite it. Delete those two files first if you want to recompute them after updating parameter maps.
