# Gray Matter Microstructure models estimator for diffusion MRI

[![PyPI - Version](https://img.shields.io/pypi/v/graymatter_swissknife.svg)](https://pypi.org/project/graymatter_swissknife)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/graymatter_swissknife)](https://pypi.org/project/graymatter_swissknife)
[![License](https://img.shields.io/github/license/QuentinUhl/graymatter_swissknife)](https://github.com/QuentinUhl/graymatter_swissknife/blob/main/LICENSE)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/graymatter_swissknife.svg)](https://pypi.org/project/graymatter_swissknife)
[![CI](https://github.com/QuentinUhl/graymatter_swissknife/actions/workflows/ci.yml/badge.svg)](https://github.com/QuentinUhl/graymatter_swissknife/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-MkDocs%20Material-4b5e8a.svg)](https://quentinuhl.github.io/graymatter_swissknife/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

-----

<div align="center">
<img src="https://raw.githubusercontent.com/QuentinUhl/graymatter_swissknife/main/images/gm_swissknife_square_low_res.png" alt="GM SK logo" width="300" role="img">
</div>


**Table of Contents**

- [Installation](#installation)
- [Usage](#usage)
- [Prerequisites](#prerequisites)
- [Citation](#citation)
- [License](#license)


## Installation

Requires **Python ≥ 3.11**.

```console
pip install graymatter_swissknife
```

For maximum speed on `NEXI`, `SMEX`, and `SANDIX` (optional Numba JIT acceleration, ~140–370× faster per call and ~1000× faster grid search), or to include optional XGBoost ML fitting (`[ml]` / `[all]`):

```console
pip install "graymatter_swissknife[fast]"   # recommended (Numba JIT)
pip install "graymatter_swissknife[all]"    # Numba JIT + XGBoost ML extras
```

> [!IMPORTANT]
> 🔥 **What's new in v2.x: Fast exact solvers across all models (`SMEX fast`, `NEXI fast`, `SANDI`/`SANDIX`), `TRF`/`LM` optimizers & `GEM` removal**
>
> - **`SMEX fast` (most notable update, default for `Smex`, `SmexRiceMean`, `Sandix`, `SandixRiceMean`)**: fixes the pre-v2.0.0 Jacobian & convergence issues at high $b D_i$ by replacing RK45 + truncated 6-term BCH with detailed-balance Pulse-1 symmetrization, 4th-order Commutator-Free Magnus (`CF4:2`, error `< 1e-7`), and an **exact analytical Fréchet Jacobian** (**~30–50× faster in NumPy**, **~150–270× faster with optional `numba`**). Legacy `SMEX` remains available via `model_name='SmexLegacy'` (`Smex(backend="legacy")`) and git tag **`v1.4.3`**.
> - **Accelerated solvers & grid search across every model**: `NEXI fast` exact 32-point Gauss–Legendre kernels (**~140–370× faster** for `Nexi` and `NexiDot`), batched dictionary evaluation and single-pass `jac=True` for `Sandi` and `Sandix`, shared cubic-Hermite Rician lookup (**~350× faster**), log-spaced $t_{\text{ex}}$/$r_s$ grids with $D_i \ge D_e$ pre-filtering, and chunked parallel NLS.
> - **New workflow & NLS options**: `nls_optimizer` (`'l-bfgs-b'` default, `'trf'`, `'lm'`), multi-$\delta$ (`.sdelta`) protocols, reproducible `seed`, standalone `clean_bvalues` / `gmsk clean-bvals`, and `gmsk` CLI commands.
> - **Removal of `GEM`**: `Gem` and `GemRiceMean` have been removed in v2.0.0 (see the note below).

## Usage

<div align="center">
<img src="https://raw.githubusercontent.com/QuentinUhl/graymatter_swissknife/main/docs/assets/gm_models.png" alt="Overview of Gray Matter microstructure models implemented in graymatter_swissknife" width="680">
</div>

### Estimate Gray Matter microstructure model parameters

To estimate any gray matter model parameters with Nonlinear Least Squares using the graymatter_swissknife package, you can use the estimate_model function. This function takes several parameters that you need to provide in order to perform the estimation accurately.

```
from graymatter_swissknife import estimate_model
estimate_model(model_name, dwi_path, bvals_path, delta_path, small_delta, lowb_noisemap_path, out_path)
```

`model_name`: Choose your gray matter model between `'Nexi'` (or `'Nexi_Narrow_Pulses_Approximation'`), `'Smex'` (or `'Nexi_Wide_Pulses'`), `'SmexLegacy'` (original pre-v2.0.0 SMEX implementation), `'Sandi'`, and `'Sandix'`. (`'NexiDot'` is also available.)

`dwi_path`: The path to the diffusion-weighted image (DWI) data in NIfTI format. This data contains the preprocessed diffusion-weighted volumes acquired from your imaging study.

`bvals_path`: The path to the file containing the b-value of each volume in the DWI data, in ms/µm². B-values specify the strength and timing of diffusion sensitization gradients for each volume in the DWI data.

`delta_path`: The path to the file containing the Δ of each volume in the DWI data, in ms. Δ is the time at the beginning of the second gradient pulse in the PGSE sequence.

`small_delta` (float or str): The gradient pulse duration δ in ms. Pass either a single `float` (constant δ across all volumes) or a path to a `.sdelta` text file with one δ value per volume (multi-δ protocols). Optional for narrow-pulse `Nexi`.

`lowb_noisemap_path`: The path to the noisemap calculated using only the small b-values (b < 2 ms/µm²) and Marchenko-Pastur principal component analysis (MP-PCA) denoising. This noisemap is used to calculate the signal-to-noise ratio (SNR) of the data. To get your estimates without noise correction, e.g. if you don't have any noisemap, use the function `estimate_model_noiseless` instead (Not recommended).

`out_path`: The folder where the estimated parameters will be saved as output.

**Additional options:**

`mask_path` (**Recommended**): The mask path, if the analysis concerns a specific portion of the DWI images. The mask can be in 3 dimensions, or must be able to be squeezed in only 3 dimensions.

`fixed_parameters` (Optional): Allows to fix some parameters of the model if not set to None. Tuple of fixed parameters for the model. The tuple must have the same length as the number of parameters of the model (with or without noise correction). Example of use: Fix $D_i$ to 2.0µm²/ms and $D_e$ to 1.0µm²/ms in the NEXI model by specifying fixed_parameters=(None, 2.0 , 1.0, None). For $NEXI$ and $SMEX$, the parameter order is always [tₑₓ, $D_i$, $D_e$, $f$].

`adjust_parameter_limits` (Optional): Allows to redefine some parameter limits of the model if not set to None. Tuple of adjusted parameter limits for the model. The tuple must have the same length as the number of parameters of the model (with or without noise correction). This will have no effect on the fixed parameters (if set in fixed_parameters). Example of use: Adjust $D_i$ limits to (1.5, 2.5) µm²/ms and $D_e$ to (0.5, 1.5) µm²/ms in the NEXI model by specifying `adjust_parameter_limits=(None, (1.5, 2.5), (0.5, 1.5), None)`. For $NEXI$ and $SMEX$, the parameter order is always [tₑₓ, $D_i$, $D_e$, $f$].

`nls_optimizer` (Optional): Optimization algorithm used for Non-Linear Least Squares (`'l-bfgs-b'` by default, or `'trf'` for Trust-Region Reflective and `'lm'` for projected Levenberg–Marquardt).

`compute_error` (Optional): If `True` (default), recomputes the predicted powder-averaged signal (`<model>_estimated_signal.nii.gz`) and voxelwise signal MSE (`<model>_mse.nii.gz`); see [Recomputing Signal Error](https://quentinuhl.github.io/graymatter_swissknife/guides/fitting/#recomputing-predicted-signal-and-signal-mse) for standalone usage.

`seed` (Optional): Integer random seed for bit-for-bit reproducible grid-search jitter and NLS border restarts (invariant to `n_cores`).

`n_cores`: Number of cores to use for the parallelization. If -1, all available cores are used. The default is -1.

`debug`: Debug mode. The default is False.

**Command-line interface:** After installation, you can also run commands directly from the shell via `gmsk estimate ...`, `gmsk estimate-noiseless ...`, `gmsk powder-average ...`, or `gmsk clean-bvals ...` (or `gmsk-estimate`, `gmsk-estimate-noiseless`, `gmsk-powder-average`).

> [!TIP]
> 🔥 **Runs on a personal PC (no HPC required!)**
>
> With the v2.0+ accelerated Numba solvers (`pip install "graymatter_swissknife[fast]"`), full single-subject fits run in **under a minute to a few minutes on a standard personal desktop or laptop**: no cluster or GPU needed (an HPC is only helpful for large multi-subject cohorts).
>
> Typical **fit times (grid search + NLS + error recomputation)** measured on real human multi-shell dMRI data (2.0 mm isotropic, Rician-corrected `*RiceMean`, 24-core personal PC; ~2–3× longer on an 8-core laptop):
>
> | Model | Cortex (~60–73k voxels) | Whole brain (~150–170k voxels) |
> | :--- | :---: | :---: |
> | **`NexiRiceMean`** | **~35 s – 1 min** | **~1.5 – 2 min** |
> | **`SandiRiceMean`** | **~1 – 1.5 min** | **~3 – 3.5 min** |
> | **`SmexRiceMean`** | **~1.5 – 2.5 min** | **~3.5 – 5.5 min** |
> | **`SandixRiceMean`** | **~3 – 6 min** *(~3 – 5 min with `nls_optimizer='trf'`)* | **~7 – 14 min** *(~7 – 11 min with `'trf'`)* |
>
> **NLS** is the recommended method for unbiased parameter estimation. **XGBoost** remains available (`pip install "graymatter_swissknife[ml]"`) for rapid cohort-level inference across many subjects sharing the exact same protocol.


---

<div align="center">
<img src="https://raw.githubusercontent.com/dmlc/dmlc.github.io/master/img/logo-m/xgboost.png" alt="XGBoost logo" width="220">
</div>

### Fast XGBoost Estimation (Artificial Intelligence)

The Non-Linear Least Squares method is preferred for the most accurate, unbiased estimates. For very large cohorts sharing the exact same scan protocol, we also provide an optional XGBoost estimator (`pip install "graymatter_swissknife[ml]"`) trained on the forward model over the chosen parameter bounds and then applied across the entire cohort in minutes. To achieve this, use the following arguments:

`optimization_method`: To use XGBoost, set this setting to `'xgboost'`. The default is `'nls'`.

`xgboost_model_path`: If the model is not yet trained, this setting indicates where the model and its weights will be saved. It must end with a `'.json'` extension. If the model is already trained, then this setting must indicate where it is saved. The default is None. If `optimization_method` is set to `'xgboost'`, this setting will be required.

`retrain_xgboost` (Optional): Boolean to indicate if you wish to overwrite the model already trained and saved at the address indicated in xgboost_model_path. The default and recommended setting is False. The safest way is to delete the saved file yourself.

`force_cpu` (Optional): Boolean option to be used only if your training has failed for lack of space on your GPU.

### Note on the removal of `GEM` (v2.0.0)

> [!WARNING]
> **Why was `GEM` removed?**
>
> The `GEM` implementation previously included in `v1.4.3` combined a finite-radius Gaussian-phase sphere approximation with a Kärger exchange model. Further physical validation showed that this exchanging-sphere approximation breaks down systematically whenever the intracellular diffusive timescale $R^2 / (15 D)$ is comparable to $t_{\text{ex}}$ or at moderate-to-high $q R$, leading to inaccurate forward signals and biased parameter estimates.
>
> Rather than keeping a physically flawed model in the toolbox, `GEM` has been removed as of `v2.0.0` (the historical implementation remains accessible at git tag `v1.4.3` for strict reproducibility). A physically exact formulation for exchanging spherical compartments may be released in a separate, dedicated repository in the future.

## Prerequisites

### Data Acquisition

For accurate parameter estimation using the graymatter_swissknife package, acquire PGSE EPI (Pulsed Gradient Spin Echo Echo-Planar Imaging) diffusion MRI data with diverse combinations of b values and diffusion times. Ensure reasonable signal-to-noise ratio (SNR) in the data for accurate parameter estimation.

### Preprocessing

Before proceeding, make sure to preprocess your data with the following steps:
- Marchenko-Pastur principal component analysis (MP-PCA) denoising ([Veraart et al., 2016](https://doi.org/10.1016/j.neuroimage.2016.08.016)). Recommended algorithm : [dwidenoise from mrtrix](https://mrtrix.readthedocs.io/en/dev/reference/commands/dwidenoise.html)
- Gibbs ringing correction ([Kellner et al., 2016](https://doi.org/10.1002/mrm.26054)). Recommended algorithm : [FSL implementation](https://bitbucket.org/reisert/unring/src/master/)
- Distortion correction using FSL topup ([Andersson et al., 2003](https://doi.org/10.1002/mrm.10335), [Andersson et al., 2016](https://doi.org/10.1016/j.neuroimage.2015.10.019)). Recommended algorithm : [FSL topup](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/topup)
- Eddy current and motion correction ([Andersson and Sotiropoulos, 2016](https://doi.org/10.1016/j.neuroimage.2015.12.037)). Recommended algorithm : [FSL eddy](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/eddy)

Additionally, you need to compute another noisemap using only the small b-values (b < 2 ms/µm²) and MP-PCA. This noisemap will be used to calculate the signal-to-noise ratio (SNR) of the data.

Furthermore, you can provide a mask of grey matter tissue if available. This mask can be used to restrict the processing to specific regions of interest. If a mask is not provided, the algorithms will be applied to the entire image, voxel by voxel, as long as there are no NaN values present.

To compute a grey matter mask, one common approach involves using a T1 image, [FastSurfer](https://deep-mi.org/research/fastsurfer/), and performing registration to the diffusion (b = 0 ms/µm²) space. However, you can choose any other method to compute a grey matter mask.

---

<div align="center">
<a href="https://wp.unil.ch/mic-map/">
<img src="https://raw.githubusercontent.com/QuentinUhl/graymatter_swissknife/main/docs/assets/micmap_logo.png" alt="Microstructure Mapping Lab (CHUV / UNIL)" width="260">
</a>
</div>

## Citation

If you use this package in your research, please consider citing the following papers:

### Development of this package
Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda and Ileana Jelescu, [Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.32/130941/Human-gray-matter-microstructure-mapped-using), Imaging Neuroscience, 2025

Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic and Ileana Jelescu, [Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.1380/138917/Reduced-NEXI-protocol-for-the-quantification-of), Imaging Neuroscience, 2026

### Associated Public Datasets (pre-fit dMRI)
- **Connectome 2.0 NEXI dataset**: [OpenNeuro `ds008771`](https://openneuro.org/datasets/ds008771)
- **Clinical 3T NEXI & MWF dataset**: [Zenodo `22286444`](https://zenodo.org/records/22286444)

### Generalized Exchange Model ($GEM$) / Development of this package
Quentin Uhl, Tommaso Pavan, Inès de Riedmatten, Jasmine Nguyen-Duc, and Ileana Jelescu, [GEM: a unifying model for Gray Matter microstructure](https://www.ismrm.org/24m/), Proc. Intl. Soc. Mag. Reson. Med. 2024.
Presented at the Annual Meeting of the ISMRM, Singapore, Singapore, p. 7970.

## Other original gray matter model papers

### Neurite Exchange Imaging ($NEXI$, or $NEXI_{Narrow Pulse Approximation}$)
Ileana O. Jelescu, Alexandre de Skowronski, Françoise Geffroy, Marco Palombo, Dmitry S. Novikov, [Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange](https://www.sciencedirect.com/science/article/pii/S1053811922003986), NeuroImage, 2022.

Quentin Uhl, Tommaso Pavan, Malwina Molendowska, Derek K. Jones, Marco Palombo, Ileana Jelescu, [Quantifying human gray matter microstructure using Neurite Exchange Imaging (NEXI) and 300 mT/m gradients](https://direct.mit.edu/imag/article/doi/10.1162/imag_a_00104/119673/Quantifying-human-gray-matter-microstructure-using), Imaging Neuroscience, 2024

### Standard Model with Exchange ($SMEX$, or $NEXI_{Wide Pulses}$)
Jonas L. Olesen, Leif Østergaard, Noam Shemesh, Sune N. Jespersen, [Diffusion time dependence, power-law scaling, and exchange in gray matter](https://doi.org/10.1016/j.neuroimage.2022.118976), NeuroImage, 2022.

###  Soma And Neurite Density Imaging ($SANDI$)
Marco Palombo, Andrada Ianus, Michele Guerreri, Daniel Nunes, Daniel C. Alexander, Noam Shemesh, Hui Zhang, [SANDI: A compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI](https://doi.org/10.1016/j.neuroimage.2020.116835), NeuroImage, 2020.

###  Soma And Neurite Density Imaging with eXchange ($SANDIX$)
Jonas L. Olesen, Leif Østergaard, Noam Shemesh, Sune N. Jespersen, [Diffusion time dependence, power-law scaling, and exchange in gray matter](https://doi.org/10.1016/j.neuroimage.2022.118976), NeuroImage, 2022.

## Development & Documentation

Full documentation (models, units, optimizers, API reference, and migration guide) is published at **[quentinuhl.github.io/graymatter_swissknife](https://quentinuhl.github.io/graymatter_swissknife/)**.

Install development and documentation tooling (`pre-commit`, `ruff`, `mypy`, `pytest`, `mkdocs-material`) and activate git hooks:

```console
uv sync --all-extras
uv run pre-commit install
uv run pre-commit run --all-files
```

Preview the documentation locally:

```console
uv run mkdocs serve
```

## License

`graymatter_swissknife` is distributed under the terms of the [Apache License 2.0](https://spdx.org/licenses/Apache-2.0.html).
