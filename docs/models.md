# Microstructure Models

All models operate on direction-averaged (**powder-averaged**) PGSE signals normalized by $S(b=0)$ at each diffusion time $\Delta$, and can be fitted either with **Rician noise-floor correction** (`estimate_model`, recommended) or noiselessly (`estimate_model_noiseless`).

## Model Overview

| `model_name` | Description | Finite pulse $\delta$ | Exchange | Soma compartment | Parameters (ordered) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `Nexi` | Neurite Exchange Imaging (narrow-pulse) | No ($t_d = \Delta - \delta/3$) | Yes | No | `["t_ex", "Di", "De", "f"]` |
| `Smex` | Standard Model with Exchange (**fast exact v2.0.0 solver**) | Yes | Yes | No | `["t_ex", "Di", "De", "f"]` |
| `SmexLegacy` | Original pre-v2.0.0 SciPy `SMEX` solver | Yes | Yes | No | `["t_ex", "Di", "De", "f"]` |
| `NexiDot` | NEXI + immobile dot compartment | No | Yes | Dot | `["t_ex", "Di", "De", "f", "f_dot"]` |
| `Sandi` | Soma And Neurite Density Imaging | Yes (Murday–Cotts sphere) | No | Impermeable sphere | `["Di", "De", "f", "rs", "fs"]` |
| `Sandix` | SMEX + impermeable soma compartment | Yes | Neurites $\leftrightarrow$ extra | Impermeable sphere | `["t_ex", "Di", "De", "f", "rs", "fs"]` |

!!! tip "Units & Parameter Ordering"
    Always follow these physical units throughout `graymatter_swissknife`:

    - **$t_{\text{ex}}$**: inter-compartment exchange time in **ms**
    - **$D_i, D_e$**: intra-neurite and extra-cellular diffusivities in **$\mu\text{m}^2/\text{ms}$** (constrained to $D_i \ge D_e$)
    - **$f, f_s, f_{\text{dot}}$**: compartment signal fractions (**unitless**, in $[0, 1]$)
    - **$r_s$**: soma radius in **$\mu\text{m}$** (with fixed intra-soma diffusivity $D_{s,0} = 3\,\mu\text{m}^2/\text{ms}$)
    - **$b$**: b-value in **$\text{ms}/\mu\text{m}^2$** (i.e. $b_{\text{s/mm}^2} / 1000$)
    - **$\Delta, \delta$**: gradient separation and pulse duration in **ms**

## Default Parameter Bounds

| Parameter | NEXI / SMEX | NEXI-Dot | SANDI | SANDIX |
| :--- | :---: | :---: | :---: | :---: |
| $t_{\text{ex}}$ (ms) | `[1, 150]` | `[1, 150]` | — | `[1, 150]` |
| $D_i$ ($\mu\text{m}^2/\text{ms}$) | `[0.1, 3.5]` | `[0.1, 3.5]` | `[0.1, 3.5]` | `[0.1, 3.5]` |
| $D_e$ ($\mu\text{m}^2/\text{ms}$) | `[0.1, 3.5]` | `[0.1, 3.5]` | `[0.1, 3.5]` | `[0.1, 3.5]` |
| $f$ | `[0.1, 0.9]` | `[0.1, 0.9]` | `[0.05, 0.95]` | `[0.05, 0.95]` |
| $f_{\text{dot}}$ | — | `[0.0, 0.3]` | — | — |
| $r_s$ ($\mu\text{m}$) | — | — | `[1, 30]` | `[1, 30]` |
| $f_s$ | — | — | `[0.05, 0.5]` | `[0.05, 0.5]` |

## Fast Exact `SMEX` Solver (v2.0.0)

In `SMEX`, the finite-pulse Kärger ODE over gradient pulse 1 ($[0, \delta]$), mixing interval ($[\delta, \Delta]$), and pulse 2 ($[\Delta, \Delta + \delta]$) is:

$$
\frac{\mathrm{d}\mathbf{S}}{\mathrm{d}t} = \left(\mathbf{R} - q(t)^2 \mathbf{D}(\varepsilon)\right)\mathbf{S}(t), \qquad \mathbf{S}(0) = \begin{pmatrix} f \\ 1 - f \end{pmatrix},
$$

where $\varepsilon = \cos\theta \in [0, 1]$ is integrated via Gauss–Legendre quadrature over the sphere.

Starting in **v2.0.0**, `Smex`, `SmexRiceMean`, `Sandix`, and `SandixRiceMean` use [smex_fast.py](https://github.com/QuentinUhl/graymatter_swissknife/blob/main/src/graymatter_swissknife/models/NEXI/functions/smex_fast.py):

1. **Detailed-balance symmetrization**: transforms $\mathbf{R}$ into a symmetric matrix via $\Pi = \operatorname{diag}(\sqrt{f}, \sqrt{1-f})$, making the Pulse-2 propagator the exact transpose of the Pulse-1 propagator ($\mathbf{U}_{\text{pulse2}} = \mathbf{U}_{\text{pulse1}}^{\top}$).
2. **4th-order Commutator-Free Magnus (`CF4:2`)**: integrates Pulse 1 directly using closed-form $2\times 2$ matrix exponentials with adaptive step count (forward error $< 10^{-7}$ across the entire parameter domain, and $< 10^{-13}$ agreement with `NEXI` in the narrow-pulse limit $\delta \to 0$).
3. **Exact analytical Fréchet Jacobian**: replaces the truncated 6-term BCH/Lie expansion of `scipy_smex_legacy.py` (which diverged at large $b D_i$), giving machine-consistent gradients for `L-BFGS-B`, `TRF`, and `LM`.
4. **Batched grid-search evaluation**: optional `numba` JIT (`pip install "graymatter_swissknife[fast]"`) gives **~150–270× speedup** over legacy `SMEX`; the pure-NumPy fallback is **~30–50× faster** and numerically identical.

### Preserving Legacy `SMEX`

To reproduce pre-v2.0.0 results exactly, select the legacy backend explicitly:

```python
from graymatter_swissknife import estimate_model
from graymatter_swissknife.models.NEXI import Smex, SmexLegacy

# Via the high-level pipeline:
estimate_model("SmexLegacy", ...)

# Or directly via the model class:
model = Smex(backend="legacy")  # identical to SmexLegacy()
```

## Removal of `GEM` in v2.0.0

!!! warning "Why `GEM` was removed"
    The `Gem` and `GemRiceMean` models previously shipped in `v1.4.3` combined a Gaussian-phase finite-radius sphere approximation with a Kärger exchange matrix. Physical validation showed that this approximation breaks down systematically whenever the intra-sphere diffusive timescale $R^2 / (15 D)$ is comparable to $t_{\text{ex}}$ or at moderate-to-high $q R$, leading to inaccurate forward signals and biased parameter estimates.

    Rather than keeping an inaccurate model in the toolbox, `GEM` has been removed in `v2.0.0`. Historical runs remain reproducible via git tag **`v1.4.3`**. A physically exact formulation for exchanging spherical compartments may be released in a separate, dedicated repository in the future.
