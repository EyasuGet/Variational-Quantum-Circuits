# Variational Quantum Circuits and Spherical Harmonics on $S^2$

Code, verification checks, plots, and technical report for the training task *Variational Quantum Circuits for Quantum Neural Networks*. The project studies how data encoding, circuit ansatz, measurement observable, and optimization determine whether a VQC can learn functions on the unit sphere $S^2$, focusing on the real degree-2 spherical harmonic $g(x, y, z) = xz$.

All results come from noiseless statevector simulation and Born-rule shot simulation (no quantum hardware used).

## Setup and Usage

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python verify.py
python experiments.py
python plots.py
```

The optimization sweeps use vectorized NumPy evaluators in `circuits.py` (~37 s total), while `pennylane_circuits.py` defines the matching PennyLane QNodes. `verify.py` cross-checks all 12 PennyLane QNodes (`val_err = 6.11e-16`), the Model C parameter-shift gradient (`grad_err = 0.00e+00`), and the Model C unit test at $(\theta=\pi/4, \phi=0, w=-\pi/2)$ (`0.500000`).

## Summary of Results

- `verify.py`: 28/28 checks pass (with PennyLane `0.45.1`).
- Non-symmetric split on $g = xz$ (128 train, 1,024 test):

| Model | Qubits | Params | Test MSE | Note |
|---|---:|---:|---:|---|
| `A` (separate angles) | 2 | 1 | `0.0351` | Amplitude fixed at `1.0`; fails pole test |
| `A-local` ($\theta, \phi$) | 2 | 4 | `0.0086` | Near 2q angle bound (`0.0088`); fails pole test |
| `A3-local` ($\theta, \theta, \phi$) | 3 | 6 | `2.99e-09` | Fits `xz`/`yz`; pole max `|f|=2.75e-05`; misses `xy` |
| `B` (1 Bloch copy) | 1 | 1 | `0.3794` | Degree $\le 1$ limit (population floor `0.400`) |
| `C-local` ($Z_0$ only) | 2 | 1 | `0.3794` | Ignores second qubit; matches Model `B` |
| `C` (2 Bloch copies) | 2 | 1 | `6.88e-18` | Exact `xz` at $w = -\pi/2$; passes pole test |

- Symmetric-split two-path run (`default_rng(7)`, 64 + 64 reflected train pts, $\eta=1$, 20 steps): $w_0 = 0 \to w_{20} = -1.570398$ (test MSE `3.15298125e-08`); $w_0 = +\pi/2 \to w_{20} = +1.570796$ (test MSE `0.262617164`, gradient `3.33e-18`).

## Random Seeds

| Component | Seed |
|---|---|
| Symmetric train (64 + 64 reflections) and test (1,024) | `default_rng(7)` |
| Non-symmetric train (128 uniform) | `default_rng(19)` |
| 8 multi-start angles (Exp 1) | `default_rng(42)` |
| Multi-start initializations (Exp 1b and Exp 3) | `default_rng(77)` |
| Shot evaluation / noisy training (Exp 4, 10 seeds) | `default_rng(2026)` / `314 + 100 * n_shots + s` |
