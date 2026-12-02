# A zero-point obstruction for the gravitational clock on a round null cone

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24737872.svg)](https://doi.org/10.5281/zenodo.24737872)

Author: Habib Hamam.

Code and data for the article *A Zero-Point Obstruction for the Gravitational Clock on a Round Null Cone*.

On a null cone, gravitational shear lengthens the affine extent of the generators through the Raychaudhuri equation, so this extent acts as a clock. In a model of the two linearized polarizations on a round cone of areal radius b, the focusing exponent is quantized with Weyl ordering under a cutoff that keeps tensor harmonics up to degree L and N_r radial Fourier pairs, and the clock is the operator exponential averaged over the cone. In every regular representation and for every vector, the clock form is bounded below by b δ_N exp(B_N/2), with δ_N = (1 - ε)/(8 N_r) and B_N = π (L - 1)(L + 3) N_r (N_r + 1) ℓ_P² / [(1 - ε) b²]. This repository contains the numerical checks of that result and of the polarization-rotation identities.

## Contents

| Path | Content |
|---|---|
| `ZeroPoint_Obstruction.ipynb` | Notebook that reproduces every number, table and figure of the article |
| `scripts/zero_point_numerics.py` | The checks E0-E7 as a stand-alone script; writes `zero_point_results.json` |
| `scripts/make_figures.py` | Builds the figures from `zero_point_results.json` |
| `data/zero_point_results.json` | Output of the checks E0-E7 |
| `figures/` | The four figures of the article (vector PDF) |

## What is computed

All quantities refer to one angular channel, in units ħ/c_b = 1 with c_b = b²/(16πG).

- **E0** Darboux normalization of the radial basis and diagonal form of the comparison exponent.
- **E1** Exact ground value of the quantized corner exponent, compared with the bound Σ_n a_n = π N_r (N_r + 1) / [8 (1 - ε)].
- **E2** Ground value of the restricted exponent K(v) as a function of the areal parameter v.
- **E3** Matrix inequality K(v) ≥ K''/2 on the strip 1 - δ_N ≤ v ≤ 1, and the widest strip on which it holds.
- **E4** Logarithm of the lower bound on the clock form against the resolution length, in units of √(b ℓ_P).
- **E5** Polarization rotation: orthonormality of electric- and magnetic-parity tensor harmonics (ℓ ≤ 4) and equality of the zero-point exponents of a squeezed state and its rotation, by covariance contraction.
- **E6** Overlap 1/(1 + sinh² r sin² φ) between rotated two-mode block states, with a direct wavefunction check.
- **E7** First versus exponential moment of a single-mode quadratic exponent.

Every matrix is computed with two Gauss–Legendre rules (n_q and 2 n_q nodes), and the larger difference is reported as the quadrature uncertainty.

## Running it

Requirements: Python 3 with NumPy, SymPy and Matplotlib (tested with Python 3.13.18, NumPy 2.5.3, SymPy 1.14.0, Matplotlib 3.11.2). The full run takes under one minute on one CPU core, and every step prints its progress.

Notebook: run all cells. Results are written to `./outputs`, or to `MyDrive/Outputs/null-cone-zero-point-obstruction` on Google Drive when the notebook runs in Colab.

Scripts:

```
python3 scripts/zero_point_numerics.py outputs
python3 scripts/make_figures.py outputs/zero_point_results.json outputs
```

## Citation

Archived release: H. Hamam, *A zero-point obstruction for the gravitational clock on a round null cone: code and data*, version v1.0.0, Zenodo (2026), https://doi.org/10.5281/zenodo.24737872.

## License

MIT. See `LICENSE`.
