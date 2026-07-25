# Physics-Informed Neural Network vs. Classical FEM — 2D Elasticity

A **displacement-based Physics-Informed Neural Network (PINN)** in PyTorch, compared head-to-head
with a **from-scratch Constant-Strain-Triangle Finite Element Method (FEM)** in NumPy, for a 2D
plane-stress elasticity problem (a loaded right-triangular plate). Both solvers are verified
against the **exact analytical (Airy) solution** with an automated 8-test suite.

> Two solvers, one exact reference, and a rigorous test harness — built to *evaluate* a neural
> solver critically rather than to advertise it.

---

## Highlights

- **PINN (PyTorch):** two `4×20` tanh networks (~2,700 parameters), a custom **11-term loss**
  (equilibrium + boundary tractions + rigid-body pins) built on **two-level automatic
  differentiation**, trained with an **Adam → L-BFGS** schedule (5,000 + 500 steps).
- **FEM (NumPy, no SciPy):** constant-strain-triangle solver with a hand-written
  Jacobi-preconditioned conjugate-gradient solve.
- **Verification, not just visuals:** 8 automated tests (autograd vs. finite differences, patch /
  rigid-body, held-out points, cross-solver) — the suite exits non-zero on any failure.
- **Key result — hyperparameter sensitivity:** a loss-weight sweep showed the prescribed gauge
  weight `λ = 100` was *over-weighted*; lowering it to `λ ≈ 1` cut the displacement error **~10×
  (4.95% → 0.48%)**.

## Results at a glance

| Quantity | PINN (λ = 100) | Notes |
|---|---|---|
| Stress error (rel-L2) | **0.6 – 2.4 %** | vs. exact Airy field |
| Displacement error (rel-L2) | **3.8 – 5.0 %** | improves to **< 0.5 %** at λ ≈ 1 |
| Equilibrium residual | ~0.04 | interior mean |
| FEM convergence slopes | **0.97 (stress) / 1.46 (disp.)** | vs. exact solution |
| Verification tests | **8 / 8 passing** | — |

<p align="center">
  <img src="figures/loss_weight_study.png" width="48%"/>
  <img src="figures/fem_convergence.png" width="48%"/>
</p>
<p align="center">
  <img src="figures/stress_fields.png" width="80%"/>
</p>

## Repository structure

```
src/
  fem.py       # problem definition, exact Airy solution, CST-FEM, failure/gauge/cost studies
  pinn.py      # displacement-based PINN, 11-term loss, training, loss-weight sweep
  verify.py    # 8-test verification suite + figure generation
figures/       # generated result figures
PROMPT.md      # the structured prompt used to draft the code (AI-assisted workflow)
report.pdf     # full write-up (method, verification, discussion)
requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
cd src
python fem.py            # FEM convergence + failure-case / gauge / cost studies
python pinn.py           # train the PINN (writes pinn_model.pt, history.json)
python pinn.py --sweep   # loss-weight sensitivity study
python verify.py         # run all 8 tests + regenerate figures
```

Requires Python 3.10+, PyTorch, NumPy, and Matplotlib.

## The problem

A right-triangular plate `A(0,0), B(L,0), C(L,L)` under plane stress: a triangular pressure on
`AB`, reaction tractions on `BC`, a traction-free hypotenuse `AC`, and three point pins that
remove the rigid-body gauge. Because the exact Airy stress field and matching displacement are
known in closed form, every numerical ingredient can be checked against ground truth.

## Notes on the AI-assisted workflow

The initial code was drafted from a single structured prompt (see `PROMPT.md`) and then verified
and corrected by hand — most notably the `float64` finite-difference checks, the `create_graph`
two-level autograd, and the point-pin gauge. See `report.pdf` for the full discussion.

## License

MIT — see [LICENSE](LICENSE).
