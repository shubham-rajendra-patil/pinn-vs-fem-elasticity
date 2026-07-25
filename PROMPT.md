# The three-part prompt

This is the single structured prompt that generates the whole implementation as
exactly three files: `fem.py`, `pinn.py`, `verify.py`.

> **Tip for a fair comparison:** to keep the verification honest, ask for
> `verify.py` in a *separate* conversation, or add: "write the tests from the
> physics spec alone; do not look at how fem.py / pinn.py implemented it."

---

```
You are an expert in computational mechanics and scientific Python. Produce a
complete, runnable solution as EXACTLY THREE self-contained Python files and
nothing else: fem.py, pinn.py, verify.py. Use only numpy, matplotlib, and
(for pinn.py / verify.py) torch. No scipy, no other dependencies.

PROBLEM (put this block verbatim at the top of fem.py; pinn.py and verify.py
import it from fem.py):
- Domain: right triangle A(0,0), B(L,0), C(L,L), plane stress.
- Constants (nondimensional, consistent units): L=1, E=1, nu=0.3, q0=10.
  Comment that these are nondimensional, so order-ten displacements are expected
  and no small-strain limit is implied.
- Boundary conditions:
    * Face AB (y=0): applied traction t=(0, -q0*x/L)  (triangular load).
    * Face BC (x=L): reaction tractions t=(q0*(2y/L-1), q0*y/L).
    * Face AC (hypotenuse y=x): traction-free.
    * Remove rigid-body modes with three point pins: ux(A)=uy(A)=uy(B)=0.
- Exact Airy solution (provide as functions):
    sigma_x=(q0/L)(2y-x), sigma_y=(q0/L)x, tau_xy=(q0/L)y,
    and the matching displacement field integrated with the SAME three pins.

PART 1 - fem.py (no torch):
- Constant-strain-triangle (P1) plane-stress FEM: structured triangular mesh,
  B-matrix, Ke=Be^T D Be*Ae, assembly, consistent nodal load from the AB and BC
  edge tractions (2-node exact), the three point pins, solve K u = f with a
  hand-written Jacobi-preconditioned conjugate gradient (no scipy).
- Return nodal displacements and per-element stresses.
- A convergence() helper: RMS error vs the EXACT solution at n=5,10,20,40,60
  with fitted log-log slopes. Comment that the displacement rate is ~1.5, below
  the ideal O(h^2), because the three point pins are not H^1-bounded functionals
  in 2D (the Aubin-Nitsche duality that gives the optimal L2 rate fails).
- failure_case(): drop the three pins and show the pure-traction stiffness is
  singular (three zero eigenvalues = the rigid-body modes); report the smallest
  eigenvalues and the error of the meaningless unpinned solve.
- gauge_weight_sensitivity(): impose the pins as a penalty of weight lambda_p
  instead of an exact constraint; report displacement error vs lambda_p (singular
  at lambda_p=0, weight-independent once the gauge is present).
- cost_study(): wall-clock solve time vs number of degrees of freedom.
- plot_studies(): draw the gauge-weight sensitivity plot and the cost-vs-DOF plot.
- main(): print the convergence table + slopes, check stiffness symmetry, print
  the failure case, the gauge-weight sensitivity and the cost table, call
  plot_studies(), and save fem_reference.npz at n=200.

PART 2 - pinn.py (torch):
- Two independent 4x20 tanh MLPs -> ux, uy. Fixed seed.
- Autograd chain: first derivatives -> strains -> plane-stress Hooke -> stresses;
  a SECOND autograd pass on the stresses -> equilibrium residual (R1,R2). Use
  create_graph=True.
- Eleven-term MSE loss: 2 equilibrium + 6 traction (2 per face) + 3 pins, with
  pin weight lambda_p=100.
- Full-batch training: Adam (lr=1e-3, 5000 iters, resample interior points every
  500 steps) then L-BFGS (500 iters, strong_wolfe, history 50). Save
  pinn_model.pt. main() reports RMS and relative-L2 errors of both displacements
  and all three stresses vs the exact field.
- During training, log the displacement relative-L2 error at each checkpoint
  (error vs iteration) and save it to history.json next to the loss.
- loss_weight_study(), run via `python pinn.py --sweep`: retrain from the same
  seed at lambda_p in {1,10,100,1000}, report the relative-L2 errors, and plot
  the displacement/stress error vs lambda_p (sensitivity to the pin loss weight).

PART 3 - verify.py (imports fem.py and pinn.py):
- EIGHT independent tests; the script exits 0 only if all pass:
   1. Airy self-consistency: finite-difference the exact displacement, recover
      D^{-1} sigma to <1e-6; traction-free AC holds exactly.
   2. Autograd vs central finite differences, RUN IN float64: strain and
      2nd-order equilibrium-residual error < 1e-3.
   3. Loss wiring: feed the EXACT displacement into the production 11-term loss;
      every term must be ~0.
   4. FEM convergence + stiffness symmetry: displacement slope >=1.4, stress
      slope >=0.7, K symmetric.
   5. FEM patch + rigid-body test: a linear displacement field reproduces the
      constant element strain exactly, and a rigid-body motion gives zero stress,
      both to machine precision.
   6. Trained PINN on a held-out disjoint-seed point set: RMS stress < 0.16 AND
      mean equilibrium residual < 0.15.
   7. Trained PINN boundary tractions: mean traction residual on each of AB, BC
      and AC < 0.15.
   8. Trained PINN vs FEM(n=200) on a common grid: per-field rel L2 < 0.10 and
      RMS stress < 0.16; cross-check FEM(200) matches Airy to < 5%.
- Also draw the training-loss curve, the FEM-convergence plot, the PINN-vs-exact
  field figures with labelled axes, and the equilibrium-residual map.

REQUIREMENTS:
- Return the three files in full, in three separate code blocks, in this order.
- Every function fully implemented; no stubs, no TODO, no placeholders.
- Deterministic seeds; do NOT claim bit-exact reproducibility.
- Comment the non-obvious physics: why tanh (nonzero 2nd derivative), why float64
  in test 2, and the point-pin / Aubin-Nitsche caveat.
```
