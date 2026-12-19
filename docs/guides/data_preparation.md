# Data Preparation & Outputs

## Input Requirements

`graymatter_swissknife` expects **preprocessed PGSE diffusion MRI data** acquired at multiple $b$-values and multiple diffusion times $\Delta$.

### Recommended Preprocessing Pipeline

1. **MP-PCA denoising** ([Veraart et al., 2016](https://doi.org/10.1016/j.neuroimage.2016.08.016)) — e.g. `dwidenoise` from MRtrix3.
2. **Gibbs ringing removal** ([Kellner et al., 2016](https://doi.org/10.1002/mrm.26054)) — e.g. `mrdegibbs` / `unring`.
3. **Susceptibility distortion correction** — e.g. FSL `topup`.
4. **Eddy-current & motion correction** — e.g. FSL `eddy`.

### Required Files

| Argument | Format | Units / Notes |
| :--- | :--- | :--- |
| `dwi_path` | 4D NIfTI (`.nii.gz`) | Preprocessed DWI volumes `(X, Y, Z, N_vol)` |
| `bvals_path` | 1D text file | $b$-values in **$\text{ms}/\mu\text{m}^2$** (if $> 500$, automatically divided by $1000$ with a warning) |
| `delta_path` | 1D text file | Diffusion time $\Delta$ per volume in **ms**; every unique $\Delta$ must include at least one $b=0$ volume |
| `small_delta` | `float` or `None` | Gradient pulse width $\delta$ in **ms** (required for `Smex`, `Sandi`, `Sandix`; optional for `Nexi`) |
| `lowb_noisemap_path` | 3D NIfTI (`.nii.gz`) | Noise standard deviation $\sigma$ estimated via MP-PCA on low-$b$ shells ($b < 2\,\text{ms}/\mu\text{m}^2$); normalized internally by mean $S(b=0)$ |
| `mask_path` | 3D NIfTI (`.nii.gz`, optional) | Recommended gray matter ROI mask (voxels $> 0$ are processed) |

!!! warning "Low-$b$ Noise Map for Rician Correction"
    Always compute `lowb_noisemap_path` on the **low-$b$ subset** ($b < 2\,\text{ms}/\mu\text{m}^2$) where the signal is well above the noise floor. Including very high $b$-values in MP-PCA underestimates $\sigma$ due to Rician bias, which degrades Rician mean correction.

## Powder Averaging Only

If you want to inspect the powder-averaged shells and normalized noise map before fitting:

```python
from graymatter_swissknife.compute_powder_average import compute_powder_average

compute_powder_average(
    dwi_path="sub-01_dwi.nii.gz",
    bvals_path="sub-01_dwi.bval",
    delta_path="sub-01_dwi.delta",
    lowb_noisemap_path="sub-01_lowb_sigma.nii.gz",
    out_path="derivatives/pa_out",
    mask_path="sub-01_gm_mask.nii.gz",
)
```

## Output Files

Running `estimate_model` (or `estimate_model_noiseless`) writes the following files to `out_path`:

### Preprocessing / Intermediate Files
- `powderaverage_dwi.nii.gz`: 4D normalized powder-averaged signal (excluding $b = 0$, clipped to $[0, 1]$, `NaN` outside mask).
- `powderaverage.bval`, `powderaverage.delta`: unique non-zero $(b, \Delta)$ shell list corresponding to the 4th dimension of `powderaverage_dwi.nii.gz`.
- `updated_mask.nii.gz`: intersection of `mask_path` and finite powder-average voxels.
- `normalized_sigma.nii.gz`: $\sigma / S_0$ noise map (Rician pipelines only).
- `powderaverage_signal.npz`: cached flattened arrays for fast re-runs.

### Parameter & Goodness-of-Fit Maps
For a model with internal name `<model>` (e.g. `smex_rice_mean`, `nexi_rice_mean`, `smex`, `sandix_rice_mean`):

- `<model>_<param>.nii.gz`: 3D estimated parameter map for each parameter (`t_ex`, `di`, `de`, `f`, `rs`, `fs`, `f_dot`).
- `<model>_estimated_signal.nii.gz`: 4D predicted powder-averaged signal recomputed from the fitted parameters (when `compute_error=True`, default).
- `<model>_mse.nii.gz`: 3D voxelwise Mean Squared Error between `powderaverage_dwi.nii.gz` and `<model>_estimated_signal.nii.gz` (when `compute_error=True`).
- `<model>_<param>_initialization.nii.gz`: initial grid-search parameter maps (when `save_nls_initialization=True`).

!!! note "Caching Behavior"
    If `powderaverage_dwi.nii.gz` or `normalized_sigma.nii.gz` already exists in `out_path`, `graymatter_swissknife` reuses it automatically. Delete existing files or use a fresh `out_path` when changing inputs or masks.
