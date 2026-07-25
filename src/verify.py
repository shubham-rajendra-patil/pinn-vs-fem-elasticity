"""Part 3 of 3: verification suite and comparison figures.

Eight independent tests; the script exits 0 only if all pass.  The FEM-only
tests (1, 4, 5) need no torch; the rest exercise the trained PINN.  Verification
is authored from the physics spec, not from the solvers' internals, so a shared
wrong assumption cannot pass silently.

Prerequisites for the post-training tests:
    python fem.py        # writes fem_reference.npz
    python pinn.py       # writes pinn_model.pt

Run:  python verify.py            # runs all tests, then draws figures
"""
from __future__ import annotations
import os
import numpy as np

import fem
from fem import (L, E, NU, Q0, D_plane_stress, sample_interior,
                 sig_x_exact, sig_y_exact, tau_xy_exact,
                 ux_exact, uy_exact, von_mises)

TORCH = True
try:
    import torch
    import pinn
except Exception:                      # allow the FEM-only tests to run
    TORCH = False


# --------------------------------------------------------------------------
# Test 1 -- self-consistency of the exact Airy reference (no torch)
# --------------------------------------------------------------------------
def test_airy():
    x, y = sample_interior(3000, seed=1).T
    h = 1e-5
    dux_dx = (ux_exact(x + h, y) - ux_exact(x - h, y)) / (2 * h)
    dux_dy = (ux_exact(x, y + h) - ux_exact(x, y - h)) / (2 * h)
    duy_dx = (uy_exact(x + h, y) - uy_exact(x - h, y)) / (2 * h)
    duy_dy = (uy_exact(x, y + h) - uy_exact(x, y - h)) / (2 * h)
    eps = np.stack([dux_dx, duy_dy, dux_dy + duy_dx], 1)
    sig = eps @ D_plane_stress().T
    err = np.max(np.abs(sig - np.stack([sig_x_exact(x, y), sig_y_exact(x, y),
                                        tau_xy_exact(x, y)], 1)))
    # traction-free hypotenuse AC (y=x): sx=txy and sy=txy
    t = np.linspace(0, L, 200)
    ac = max(np.max(np.abs(sig_x_exact(t, t) - tau_xy_exact(t, t))),
             np.max(np.abs(sig_y_exact(t, t) - tau_xy_exact(t, t))))
    ok = err < 1e-6 and ac < 1e-12
    print(f"[1] Airy self-consistency : strain<->stress err={err:.2e}, "
          f"AC free={ac:.1e}  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 2 -- autograd vs central finite differences (float64)
# --------------------------------------------------------------------------
def test_autograd():
    """Finite-difference-check the autograd chain the PINN relies on: the strains
    (first derivatives) to <1e-4 and the equilibrium residual (second
    derivatives) to <1e-3, in float64."""
    torch.set_default_dtype(torch.float64)
    m = pinn.PINN().double()
    x, y = sample_interior(200, seed=2).T

    def to(a):
        return torch.tensor(a.reshape(-1, 1), requires_grad=True)

    # autograd first derivatives -> strains
    xt, yt = to(x), to(y)
    ux, uy = m(xt, yt)
    ex = pinn._grad(ux, xt).detach().numpy().ravel()
    ey = pinn._grad(uy, yt).detach().numpy().ravel()
    gxy = (pinn._grad(ux, yt) + pinn._grad(uy, xt)).detach().numpy().ravel()

    # autograd second derivatives -> equilibrium residual
    R1, R2 = pinn.equilibrium(m, to(x), to(y))
    R1 = R1.detach().numpy().ravel(); R2 = R2.detach().numpy().ravel()

    # central finite differences
    def disp(xx, yy):
        a, b = m(to(xx), to(yy))
        return a.detach().numpy().ravel(), b.detach().numpy().ravel()

    def stress(xx, yy):
        _, _, sx, sy, txy = pinn.stresses(m, to(xx), to(yy))
        return (sx.detach().numpy().ravel(), sy.detach().numpy().ravel(),
                txy.detach().numpy().ravel())

    h = 1e-5
    ex_fd = (disp(x + h, y)[0] - disp(x - h, y)[0]) / (2 * h)
    ey_fd = (disp(x, y + h)[1] - disp(x, y - h)[1]) / (2 * h)
    gxy_fd = ((disp(x, y + h)[0] - disp(x, y - h)[0]) / (2 * h)
              + (disp(x + h, y)[1] - disp(x - h, y)[1]) / (2 * h))
    d1 = max(np.max(np.abs(ex - ex_fd)), np.max(np.abs(ey - ey_fd)),
             np.max(np.abs(gxy - gxy_fd)))

    h2 = 1e-4
    R1_fd = ((stress(x + h2, y)[0] - stress(x - h2, y)[0]) / (2 * h2)
             + (stress(x, y + h2)[2] - stress(x, y - h2)[2]) / (2 * h2))
    R2_fd = ((stress(x + h2, y)[2] - stress(x - h2, y)[2]) / (2 * h2)
             + (stress(x, y + h2)[1] - stress(x, y - h2)[1]) / (2 * h2))
    d2 = max(np.max(np.abs(R1 - R1_fd)), np.max(np.abs(R2 - R2_fd)))

    torch.set_default_dtype(torch.float32)
    ok = d1 < 1e-4 and d2 < 1e-3
    print(f"[2] Autograd vs finite diff: strains {d1:.1e} (<1e-4), "
          f"residual {d2:.1e} (<1e-3)  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 3 -- production loss on the exact solution collapses to ~0
# --------------------------------------------------------------------------
class _ExactModel(torch.nn.Module if TORCH else object):
    """Returns the exact displacement, so autograd yields exact stresses."""
    def __call__(self, x, y):
        ux = (Q0 / (E * L)) * (-0.5 * (1 + NU) * x**2 + 2 * x * y
                               + 0.5 * (1 + NU) * y**2 - L * y)
        uy = (Q0 / (E * L)) * ((1 + NU) * x * y - NU * y**2 - x**2 + L * x)
        return ux, uy


def test_boundary():
    m = _ExactModel()
    xi, yi = pinn.interior(1000, seed=3)
    bnd = pinn.boundary(60)
    val = pinn.loss_fn(m, xi, yi, bnd).item()
    ok = val < 1e-8
    print(f"[3] Loss on exact solution : total={val:.2e}  "
          f"{'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 4 -- FEM convergence order + stiffness symmetry (no torch)
# --------------------------------------------------------------------------
def test_fem():
    _, ed, es, sd, ss = fem.convergence()
    sym = fem.stiffness_is_symmetric()
    ok = sd >= 1.4 and ss >= 0.7 and sym
    print(f"[4] FEM convergence        : disp slope={sd:.2f} (>=1.4), "
          f"stress={ss:.2f} (>=0.7), symmetric={sym}  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 5 -- FEM patch test + rigid-body test (no torch)
# --------------------------------------------------------------------------
def test_fem_patch():
    """Standard CST checks: a linear displacement (constant strain) is
    reproduced exactly, and a rigid-body motion produces zero stress."""
    p = fem.patch_test()
    r = fem.rigid_body_test()
    ok = p < 1e-10 and r < 1e-10
    print(f"[5] FEM patch / rigid-body : patch={p:.1e}, rigid-body={r:.1e} "
          f"(both <1e-10)  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 6 -- trained PINN on held-out points + equilibrium residual
# --------------------------------------------------------------------------
def _load_model():
    m = pinn.PINN()
    m.load_state_dict(torch.load("pinn_model.pt", map_location="cpu",
                                 weights_only=True))
    m.eval()
    return m


def test_vs_analytical():
    if not os.path.exists("pinn_model.pt"):
        print("[6] SKIP: pinn_model.pt not found (run pinn.py)."); return False
    m = _load_model()
    x, y = sample_interior(4000, seed=10_000_001).T
    xt = torch.tensor(x.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    _, _, sx, sy, txy = pinn.stresses(m, xt, yt)
    R1, R2 = pinn.equilibrium(m, xt, yt)
    sx, sy, txy = [z.detach().numpy().ravel() for z in (sx, sy, txy)]
    rms = lambda a, b: np.sqrt(np.mean((a - b) ** 2))
    stress_ok = all(rms(p, e) < 0.16 for p, e in
                    [(sx, sig_x_exact(x, y)), (sy, sig_y_exact(x, y)),
                     (txy, tau_xy_exact(x, y))])
    res = max(R1.abs().mean().item(), R2.abs().mean().item())
    ok = stress_ok and res < 0.15
    print(f"[6] PINN vs exact (holdout): stress RMS<0.16={stress_ok}, "
          f"mean residual={res:.3f} (<0.15)  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 7 -- trained PINN satisfies the prescribed boundary tractions
# --------------------------------------------------------------------------
def test_pinn_bc():
    """The trained PINN must satisfy the prescribed tractions on AB, BC and AC
    (mean traction residual per face < 0.15)."""
    if not os.path.exists("pinn_model.pt"):
        print("[7] SKIP: pinn_model.pt not found (run pinn.py)."); return False
    m = _load_model()

    def face_stress(xf, yf):
        xt = torch.tensor(xf.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
        yt = torch.tensor(yf.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
        _, _, sx, sy, txy = pinn.stresses(m, xt, yt)
        return (sx.detach().numpy().ravel(), sy.detach().numpy().ravel(),
                txy.detach().numpy().ravel())

    s = np.linspace(0, L, 200)
    sx, sy, txy = face_stress(s, 0 * s)                 # AB (y=0): tau=0, sy=q0 x/L
    ab = np.mean(np.abs(txy)) + np.mean(np.abs(sy - Q0 * s / L))
    sx, sy, txy = face_stress(0 * s + L, s)            # BC (x=L)
    bc = np.mean(np.abs(sx - Q0 * (2 * s / L - 1))) + np.mean(np.abs(txy - Q0 * s / L))
    sx, sy, txy = face_stress(s, s)                    # AC (y=x): traction-free
    ac = np.mean(np.abs(sx - txy)) + np.mean(np.abs(sy - txy))
    mx = max(ab, bc, ac)
    ok = mx < 0.15
    print(f"[7] PINN boundary tractions: AB={ab:.3f} BC={bc:.3f} AC={ac:.3f} "
          f"(<0.15)  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Test 8 -- trained PINN vs FEM(n=200) on a common grid
# --------------------------------------------------------------------------
def test_vs_fem():
    if not (os.path.exists("pinn_model.pt") and os.path.exists("fem_reference.npz")):
        print("[8] SKIP: need pinn_model.pt and fem_reference.npz."); return False
    from matplotlib.tri import Triangulation, LinearTriInterpolator
    m = _load_model()
    x, y, ux, uy, sx, sy, txy = pinn.evaluate_grid(m, 200)
    ref = np.load("fem_reference.npz")
    nodes, elems, U, se = ref["nodes"], ref["elems"], ref["U"], ref["sigma_elem"]
    # node-average element stresses
    sn = np.zeros((len(nodes), 3)); cnt = np.zeros(len(nodes))
    for v in range(3):
        np.add.at(sn, elems[:, v], se); np.add.at(cnt, elems[:, v], 1)
    sn /= np.maximum(cnt, 1)[:, None]
    tri = Triangulation(nodes[:, 0], nodes[:, 1], elems)
    interp = lambda z: np.nan_to_num(np.asarray(LinearTriInterpolator(tri, z)(x, y)))
    rel = lambda a, b: np.sqrt(np.mean((a - b)**2)) / (np.sqrt(np.mean(b**2)) + 1e-30)
    rms = lambda a, b: np.sqrt(np.mean((a - b)**2))
    fields = {"ux": (ux, interp(U[0::2])), "uy": (uy, interp(U[1::2])),
              "sx": (sx, interp(sn[:, 0])), "sy": (sy, interp(sn[:, 1])),
              "txy": (txy, interp(sn[:, 2]))}
    rel_ok = all(rel(p, r) < 0.10 for p, r in fields.values())
    rms_ok = all(rms(fields[k][0], fields[k][1]) < 0.16 for k in ("sx", "sy", "txy"))
    # reference sanity: FEM(200) vs the exact Airy field (all three stresses)
    ref_ok = all(rel(interp(z), ex) < 0.05 for z, ex in
                 [(sn[:, 0], sig_x_exact(x, y)), (sn[:, 1], sig_y_exact(x, y)),
                  (sn[:, 2], tau_xy_exact(x, y))])
    ok = rel_ok and rms_ok and ref_ok
    print(f"[8] PINN vs FEM(200)       : relL2<0.10={rel_ok}, RMSstress<0.16="
          f"{rms_ok}, ref-vs-Airy<0.05={ref_ok}  {'OK' if ok else 'FAIL'}")
    return ok


# --------------------------------------------------------------------------
# Comparison figures (optional; only if the model + reference exist)
# --------------------------------------------------------------------------
def figures():
    """Regenerate every report figure from the trained model + history.json."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 12,
                         "font.family": "DejaVu Sans"})

    def sg(ax):
        ax.set_axisbelow(True)   # no background gridlines

    def _xt(ax, ticks):
        ax.set_xticks(ticks); ax.set_xticks([], minor=True)
        ax.set_xticklabels(["%g" % v for v in ticks])

    def _yt(ax, ticks):
        ax.set_yticks(ticks); ax.set_yticks([], minor=True)
        ax.set_yticklabels(["%g" % v for v in ticks])

    # (1) training loss vs epoch
    if os.path.exists("history.json"):
        import json
        d = json.load(open("history.json")); h = d["history"]; na = d.get("n_adam", 5000)
        ep = [r["epoch"] for r in h]; ls = [r["loss"] for r in h]
        fig, ax = plt.subplots(figsize=(6.6, 4.4))
        ax.semilogy(ep, ls, "o-", color="#0b7a4b", mfc="white", mew=1.6, ms=7, lw=2.0,
                    label="total loss")
        ax.axvline(na, color="0.45", ls="--", lw=1.4)
        ax.annotate(r"Adam $\rightarrow$ L-BFGS", xy=(na, ls[-2]), xytext=(na * 0.62, ls[-2] * 6),
                    fontsize=11, color="0.3",
                    arrowprops=dict(arrowstyle="->", color="0.45", lw=1.1))
        ax.set_xlabel("epoch"); ax.set_ylabel(r"total loss  $\mathcal{L}$")
        ax.set_title("Training loss versus epoch"); sg(ax)
        ax.set_ylim(6e-3, 2e2); _yt(ax, [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100])
        _xt(ax, [0, 1000, 2000, 3000, 4000, 5000])
        ax.legend(frameon=True, framealpha=0.95, edgecolor="0.7", loc="upper right")
        fig.tight_layout(); fig.savefig("training_history.png", dpi=170); plt.close(fig)
        print("wrote training_history.png")

    # (2) FEM convergence (log-log, vs exact)
    ns, ed, es, sd, ss = fem.convergence()
    hh = np.array([L / x for x in ns])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.loglog(hh, ed, "o-", color="#1f5fbf", mfc="white", mew=1.6, ms=8, lw=2.0,
              label="displacement  (slope %.2f)" % sd)
    ax.loglog(hh, es, "s-", color="#c1272d", mfc="white", mew=1.6, ms=8, lw=2.0,
              label="stress  (slope %.2f)" % ss)
    ax.set_xlabel(r"mesh size  $h = L/n$"); ax.set_ylabel("RMS error vs exact solution")
    ax.set_title("FEM convergence"); sg(ax)
    ax.set_xlim(0.014, 0.24); _xt(ax, [0.02, 0.03, 0.05, 0.1, 0.2])
    ax.set_ylim(0.015, 1.3); _yt(ax, [0.02, 0.05, 0.1, 0.2, 0.5, 1])
    ax.legend(frameon=True, framealpha=0.95, edgecolor="0.7", loc="lower right")
    fig.tight_layout(); fig.savefig("fem_convergence.png", dpi=170); plt.close(fig)
    print("wrote fem_convergence.png")

    if not os.path.exists("pinn_model.pt"):
        return
    m = _load_model()
    x, y, ux, uy, sx, sy, txy = pinn.evaluate_grid(m, 200)
    tri = Triangulation(x, y)

    def panel(ax, f, cm, t):
        im = ax.tricontourf(tri, f, levels=24, cmap=cm)
        cb = plt.colorbar(im, ax=ax, shrink=0.9, pad=0.02); cb.ax.tick_params(labelsize=10)
        ax.set_title(t, fontsize=15)
        ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_aspect("equal"); ax.tick_params(labelsize=10)

    # (3) stress fields
    fig, ax = plt.subplots(3, 3, figsize=(14, 12.5))
    for r, (sym, pr, ex) in enumerate([(r"\sigma_x", sx, sig_x_exact(x, y)),
                                       (r"\sigma_y", sy, sig_y_exact(x, y)),
                                       (r"\tau_{xy}", txy, tau_xy_exact(x, y))]):
        panel(ax[r, 0], pr, "viridis", "PINN  $%s$" % sym)
        panel(ax[r, 1], ex, "viridis", "exact  $%s$" % sym)
        panel(ax[r, 2], np.abs(pr - ex), "YlOrRd", "absolute error  $%s$" % sym)
    fig.tight_layout(pad=1.4); fig.savefig("stress_fields.png", dpi=150); plt.close(fig)
    print("wrote stress_fields.png")

    # (4) displacement fields
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.6))
    for r, (sym, pr, ex) in enumerate([("u_x", ux, ux_exact(x, y)),
                                       ("u_y", uy, uy_exact(x, y))]):
        panel(ax[r, 0], pr, "coolwarm", "PINN  $%s$" % sym)
        panel(ax[r, 1], ex, "coolwarm", "exact  $%s$" % sym)
        panel(ax[r, 2], np.abs(pr - ex), "YlOrRd", "absolute error  $%s$" % sym)
    fig.tight_layout(pad=1.4); fig.savefig("displacement_fields.png", dpi=150); plt.close(fig)
    print("wrote displacement_fields.png")

    # (5) von Mises
    vmp = von_mises(sx, sy, txy)
    vme = von_mises(sig_x_exact(x, y), sig_y_exact(x, y), tau_xy_exact(x, y))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6))
    panel(ax[0], vmp, "viridis", r"PINN  $\sigma_{\mathrm{vM}}$")
    panel(ax[1], vme, "viridis", r"exact  $\sigma_{\mathrm{vM}}$")
    panel(ax[2], np.abs(vmp - vme), "YlOrRd", r"absolute error  $\sigma_{\mathrm{vM}}$")
    fig.tight_layout(pad=1.4); fig.savefig("von_mises.png", dpi=150); plt.close(fig)
    print("wrote von_mises.png")

    # (6) equilibrium residual map -- the trained PINN's PDE residual (light colormap)
    xt = torch.tensor(x.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    yt = torch.tensor(y.reshape(-1, 1), dtype=torch.float32, requires_grad=True)
    R1, R2 = pinn.equilibrium(m, xt, yt)
    R1 = np.abs(R1.detach().numpy().ravel()); R2 = np.abs(R2.detach().numpy().ravel())
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.9))
    for a, (RR, tt) in zip(ax, [
            (R1, r"$|R_1| = |\partial_x\sigma_x+\partial_y\tau_{xy}|$"),
            (R2, r"$|R_2| = |\partial_x\tau_{xy}+\partial_y\sigma_y|$")]):
        im = a.tricontourf(tri, RR, levels=24, cmap="YlOrRd")
        cb = plt.colorbar(im, ax=a, shrink=0.9, pad=0.02); cb.ax.tick_params(labelsize=10)
        a.set_title(tt, fontsize=14)
        a.set_xlabel("$x$"); a.set_ylabel("$y$"); a.set_aspect("equal"); a.tick_params(labelsize=10)
    fig.suptitle("Equilibrium residual of the trained PINN", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig("residual_map.png", dpi=150); plt.close(fig)
    print("wrote residual_map.png")


if __name__ == "__main__":
    import sys
    tests = [test_airy, test_fem, test_fem_patch]       # always runnable (no torch)
    if TORCH:
        tests = [test_airy, test_autograd, test_boundary, test_fem, test_fem_patch,
                 test_vs_analytical, test_pinn_bc, test_vs_fem]
    results = [t() for t in tests]
    if TORCH:
        figures()
    n_ok = sum(results)
    print(f"\n{n_ok}/{len(results)} tests passed.")
    sys.exit(0 if all(results) else 1)
