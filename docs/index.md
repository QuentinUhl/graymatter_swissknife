# Gray Matter Swiss Knife

<div class="hero-logos">
  <img src="assets/logo.png" alt="Gray Matter Swiss Knife logo" class="gmsk-logo">
  <a href="https://wp.unil.ch/mic-map/" target="_blank" rel="noopener">
    <img src="assets/micmap_logo.png" alt="Microstructure Mapping Lab logo" class="lab-logo">
  </a>
</div>

**Gray Matter Swiss Knife** (`graymatter_swissknife`) is a Python toolbox developed at the [Microstructure Mapping Lab](https://wp.unil.ch/mic-map/) (CHUV / UNIL) for estimating gray matter microstructure models from multi-diffusion-time, multi-shell diffusion MRI (PGSE) data.

It provides end-to-end powder averaging, Rician noise-floor correction, grid-search initialization, Non-Linear Least Squares (`L-BFGS-B`, `TRF`, projected `LM`), and optional XGBoost acceleration for:

- **NEXI** (Neurite Exchange Imaging — narrow-pulse approximation)
- **SMEX** (Standard Model with Exchange — finite gradient pulses)
- **SANDI** (Soma And Neurite Density Imaging)
- **SANDIX** (Soma And Neurite Density Imaging with eXchange)

<figure class="model-figure">
  <img src="assets/gm_models.png" alt="Overview of Gray Matter microstructure models implemented in graymatter_swissknife">
  <figcaption>Compartmental overview of the gray matter microstructure models available in <code>graymatter_swissknife</code>.</figcaption>
</figure>

!!! info "What's new in v2.0.0"
    - **`SMEX fast` (most notable update — default for `Smex`, `SmexRiceMean`, `Sandix`, `SandixRiceMean`)**: resolves pre-v2.0.0 Jacobian and convergence issues at high $b D_i$ via detailed-balance symmetrization, 4th-order Commutator-Free Magnus (`CF4:2`), and an exact analytical Fréchet Jacobian (**~30–50× faster in NumPy**, **~150–270× faster with `numba`**). The original SciPy solver remains available as `SmexLegacy` (`Smex(backend="legacy")`) and at git tag **`v1.4.3`**.
    - **Exact accelerations across every model**: `NEXI fast` 32-point Gauss–Legendre kernels (**~140–370× faster** for `Nexi` and `NexiDot`), batched dictionary evaluation and single-pass `jac=True` for `Sandi` and `Sandix`, shared cubic-Hermite Rician lookup (**~350× faster**), log-spaced $t_{\text{ex}}$/$r_s$ grids with $D_i \ge D_e$ pre-filtering, and chunked parallel NLS — see [Fast Solvers & Performance](guides/solvers.md).
    - **New fitting & workflow features**: optional `nls_optimizer` (`"l-bfgs-b"` default, `"trf"`, `"lm"`), multi-$\delta$ (`.sdelta`) protocol support, reproducible `seed`, standalone `clean_bvalues` / `gmsk clean-bvals` helper, and `gmsk` CLI entry points.
    - **Removal of `GEM`**: see [Models — Removal of GEM](models.md#removal-of-gem-in-v200) and [Changelog & Migration](changelog.md).

## Installation

Requires **Python ≥ 3.11**.

=== "Recommended (with Numba JIT)"

    ```bash
    pip install "graymatter_swissknife[fast]"
    ```

    Installs `numba` for maximum throughput across `NEXI`, `SMEX`, `NEXI-Dot`, `SANDI`, `SANDIX`, and Rician grid search — fitting a full 2 mm human cortex takes **~35 s to 6 min on a personal PC** (no HPC required). Add `[all]` instead of `[fast]` if you also use optional XGBoost fitting.

=== "Standard (pure NumPy / SciPy)"

    ```bash
    pip install graymatter_swissknife
    ```

    Lightweight install (`numpy`, `scipy`, `nibabel`, `tqdm`, `joblib`) running the mathematically identical vectorized pure-NumPy solvers (~30–60× faster than `v1.4.3`).

=== "Development (with uv)"

    ```bash
    git clone https://github.com/QuentinUhl/graymatter_swissknife.git
    cd graymatter_swissknife
    uv sync --all-extras
    uv run pre-commit install
    ```

## Quickstart

=== "Python"

    ```python
    from graymatter_swissknife import estimate_model

    estimate_model(
        model_name="Smex",
        dwi_path="sub-01_dwi.nii.gz",
        bvals_path="sub-01_dwi.bval",       # in ms/µm²
        delta_path="sub-01_dwi.delta",      # Δ in ms
        small_delta=10.0,                   # δ in ms (None for NEXI narrow-pulse)
        lowb_noisemap_path="sub-01_lowb_sigma.nii.gz",
        out_path="derivatives/smex_out",
        mask_path="sub-01_gm_mask.nii.gz",
        nls_optimizer="trf",                # 'l-bfgs-b' (default), 'trf', or 'lm'
        compute_error=True,
        n_cores=-1,
    )
    ```

=== "CLI"

    ```bash
    gmsk estimate \
        Smex \
        sub-01_dwi.nii.gz \
        sub-01_dwi.bval \
        sub-01_dwi.delta \
        sub-01_lowb_sigma.nii.gz \
        derivatives/smex_out \
        --small_delta 10.0 \
        --mask_path sub-01_gm_mask.nii.gz \
        --nls_optimizer trf
    ```

## Citations

If you use `graymatter_swissknife` in your research, please cite:

- **Package & Clinical NEXI**: Quentin Uhl, Tommaso Pavan, Thorsten Feiweier, Gian Franco Piredda, and Ileana O. Jelescu, *Human gray matter microstructure mapped using neurite exchange imaging (NEXI) on a clinical scanner*, Imaging Neuroscience, 2025. [doi:10.1162/IMAG.a.32](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.32/130941/Human-gray-matter-microstructure-mapped-using)
- **Reduced NEXI Protocol (Connectome 2.0)**: Quentin Uhl, Tommaso Pavan, Julianna Gerold, Kwok-Shing Chan, Yohan Jun, Shohei Fujita, Aneri Bhatt, Yixin Ma, Qiaochu Wang, Hong-Hsi Lee, Susie Y. Huang, Berkin Bilgic, and Ileana O. Jelescu, *Reduced NEXI protocol for the quantification of human gray matter microstructure on the Connectome 2.0 scanner*, Imaging Neuroscience, 2026. [doi:10.1162/IMAG.a.1380](https://direct.mit.edu/imag/article/doi/10.1162/IMAG.a.1380/138917/Reduced-NEXI-protocol-for-the-quantification-of)
- **NEXI on Connectom (300 mT/m)**: Quentin Uhl, Tommaso Pavan, Malwina Molendowska, Derek K. Jones, Marco Palombo, and Ileana O. Jelescu, *Quantifying human gray matter microstructure using Neurite Exchange Imaging (NEXI) and 300 mT/m gradients*, Imaging Neuroscience, 2024. [doi:10.1162/imag_a_00104](https://direct.mit.edu/imag/article/doi/10.1162/imag_a_00104/119673/Quantifying-human-gray-matter-microstructure-using)
- **Original model papers**:
    - **NEXI**: Jelescu et al., *NeuroImage*, 2022. [doi:10.1016/j.neuroimage.2022.119125](https://www.sciencedirect.com/science/article/pii/S1053811922003986)
    - **SMEX / SANDIX**: Olesen et al., *NeuroImage*, 2022. [doi:10.1016/j.neuroimage.2022.118976](https://doi.org/10.1016/j.neuroimage.2022.118976)
    - **SANDI**: Palombo et al., *NeuroImage*, 2020. [doi:10.1016/j.neuroimage.2020.116835](https://doi.org/10.1016/j.neuroimage.2020.116835)

## Associated Datasets

The following publicly available human multi-shell, multi-diffusion-time dMRI datasets were acquired in our studies and analyzed with `graymatter_swissknife`. They provide **pre-fit** dMRI data (rather than pre-computed model fits) and can be used as benchmark datasets to test or reproduce the fitting pipeline:

- **Connectome 2.0 NEXI dataset** (*Uhl et al., Imaging Neuroscience 2026*): [OpenNeuro `ds008771`](https://openneuro.org/datasets/ds008771) — ultra-high-gradient human gray matter dMRI dataset (BIDS format).
- **Clinical 3T NEXI & MWF dataset** (*Uhl et al., Imaging Neuroscience 2025*): [Zenodo record `22286444`](https://zenodo.org/records/22286444) — human 3T NEXI and myelin water fraction (MWF) imaging dataset.
