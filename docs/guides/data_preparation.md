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
| `bvals_path` | 1D text file | $b$-values in **$\text{ms}/\mu\text{m}^2$** (if $> 100$, automatically divided by $1000$ with a warning). Volumes with $b \le$ `b0_threshold` (`0.01`) are treated as $b=0$ (with a warning if any $b > 0$ is included), and jittered shells within `b_tol` (`0.05`) are grouped automatically with a warning (set `b_tol=0.0` for exact equality). |
| `delta_path` | 1D text file | Diffusion time $\Delta$ per volume in **ms**; every unique $\Delta$ must include at least one $b=0$ volume |
| `small_delta` | `float`, `str` (`.sdelta` path), or `None` | Gradient pulse width $\delta$ in **ms** — pass either a single `float` or a 1D text file with one $\delta$ per volume for multi-$\delta$ protocols (required for `Smex`, `Sandi`, `Sandix`; optional for `Nexi`) |
| `lowb_noisemap_path` | 3D NIfTI (`.nii.gz`) | Noise standard deviation $\sigma$ estimated via MP-PCA on low-$b$ shells ($b < 2\,\text{ms}/\mu\text{m}^2$); normalized internally by mean $S(b=0)$ |
| `mask_path` | 3D NIfTI (`.nii.gz`, optional) | Recommended gray matter ROI mask (voxels $> 0$ are processed) |

!!! warning "Be Careful with `b0_threshold` and `b_tol`"
    By default, volumes with $b \le 0.01\,\text{ms}/\mu\text{m}^2$ (`10 s/mm²`) are treated as $b = 0$ reference images (`b0_threshold=0.01`) to accommodate scanner imaging/crusher cross-terms (e.g. nominal $b = 5\text{–}10\,\text{s/mm}^2$), and distinct non-zero shells within `b_tol=0.05` $\text{ms}/\mu\text{m}^2$ are grouped together.
    **Whenever any $b > 0$ volume is absorbed into $b = 0$ or distinct $b$-values are merged into a shell, a warning is emitted listing the exact affected values.**
    If your protocol includes genuine ultra-low-$b$ shells (e.g. IVIM / CSF-sensitive acquisitions) or closely spaced shells, explicitly set `b0_threshold=0.0` and/or `b_tol=0.0` so that $S_0$ normalization is never biased.

!!! warning "Low-$b$ Noise Map for Rician Correction"
    Always compute `lowb_noisemap_path` on the **low-$b$ subset** ($b < 2\,\text{ms}/\mu\text{m}^2$) where the signal is well above the noise floor. Including very high $b$-values in MP-PCA underestimates $\sigma$ due to Rician bias, which degrades Rician mean correction.

!!! note "Magnitude vs. Real-Valued DWI (Avoid Double Correction)"
    - For standard **magnitude DWI**, do **not** apply a Rician debiasing step prior to `estimate_model` — Rician bias is modeled directly in the `*RiceMean` forward models.
    - For **real-valued / phase-corrected DWI** (zero-mean Gaussian noise) or already debiased data, use `estimate_model_noiseless` instead.
    - See [Rician Noise-Floor Correction](../models.md#rician-noise-floor-correction) for details on the powder-averaging order of operations and validity in anisotropic voxels.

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

## Associated Public Datasets

If you are looking for real multi-shell, multi-diffusion-time human dMRI data to test or benchmark `graymatter_swissknife`, the following **pre-fit** datasets were collected and analyzed with this toolbox:

- **[OpenNeuro `ds008771`](https://openneuro.org/datasets/ds008771)** — Connectome 2.0 human gray matter NEXI dataset ([Uhl et al., *Imaging Neuroscience*, 2026](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.1380/138917/Reduced-NEXI-protocol-for-the-quantification-of)).
- **[Zenodo `22286444`](https://zenodo.org/records/22286444)** — Clinical 3T human NEXI and myelin water fraction (MWF) dataset ([Uhl et al., *Imaging Neuroscience*, 2025](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.32/130941/Human-gray-matter-microstructure-mapped-using)).
