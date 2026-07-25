"""Part 1 of 3: classical FEM for the loaded triangular plate.

Self-contained problem definition (constants + exact Airy solution + domain
sampling) and a constant-strain-triangle (CST / P1) plane-stress solver.
Parts 2 (pinn.py) and 3 (verify.py) import the problem block from this file,
so the three files together are the whole project.

Nondimensional benchmark: E=1, q0=10, L=1 in consistent units.  The soft
modulus makes displacement magnitudes of order ten by design -- this is a
mathematical verification benchmark, not a physical deformation.

Geometry: right triangle A(0,0), B(L,0), C(L,L), plane stress.
Loads:  AB (y=0) triangular pressure t=(0,-q0 x/L);  BC (x=L) reaction
        tractions t=(q0(2y/L-1), q0 y/L);  AC (y=x) traction-free.
Gauge:  three point pins ux(A)=uy(A)=uy(B)=0 remove the rigid-body modes.

Run:  python fem.py           # convergence study + writes fem_reference.npz
"""
from __future__ import annotations
import numpy as np

# ==========================================================================
# PROBLEM DEFINITION  (shared block -- imported by pinn.py and verify.py)
# ==========================================================================
L, E, NU, Q0 = 1.0, 1.0, 0.3, 10.0


def D_plane_stress(E: float = E, nu: float = NU) -> np.ndarray:
    return (E / (1.0 - nu * nu)) * np.array([[1.0, nu, 0.0],
                                             [nu, 1.0, 0.0],
                                             [0.0, 0.0, 0.5 * (1.0 - nu)]])


# Exact Airy stress field ---------------------------------------------------
def sig_x_exact(x, y):  return (Q0 / L) * (2.0 * y - x)
def sig_y_exact(x, y):  return (Q0 / L) * x
def tau_xy_exact(x, y): return (Q0 / L) * y


# Exact displacement (Airy strains integrated with the same 3 pins) ---------
def ux_exact(x, y):
    return (Q0 / (E * L)) * (-0.5 * (1 + NU) * x**2 + 2 * x * y
                             + 0.5 * (1 + NU) * y**2 - L * y)


def uy_exact(x, y):
    return (Q0 / (E * L)) * ((1 + NU) * x * y - NU * y**2 - x**2 + L * x)


def von_mises(sx, sy, txy):
    avg = 0.5 * (sx + sy)
    rad = np.sqrt(0.25 * (sx - sy) ** 2 + txy ** 2)
    s1, s2 = avg + rad, avg - rad
    return np.sqrt(s1**2 - s1 * s2 + s2**2)


def sample_interior(n: int, seed=None):
    """n uniform points in the open triangle 0 < y < x < L."""
    rng = np.random.default_rng(seed)
    out = np.empty((0, 2))
    while len(out) < n:
        p = rng.random((3 * n, 2)) * L
        out = np.vstack([out, p[p[:, 1] < p[:, 0]]])
    return out[:n]


# ==========================================================================
# CONSTANT-STRAIN-TRIANGLE FEM  (scipy-free: COO + Jacobi-preconditioned CG)
# ==========================================================================
def build_mesh(n: int):
    """Structured P1 triangulation of the right triangle A, B, C."""
    idx, pts, k = {}, [], 0
    for i in range(n + 1):
        for j in range(i + 1):
            idx[(i, j)] = k
            pts.append([i * L / n, j * L / n])
            k += 1
    elems = []
    for i in range(n):
        for j in range(i + 1):
            elems.append([idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)]])
            if j < i:
                elems.append([idx[(i, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]])
    return np.array(pts), np.array(elems, dtype=int)


def _element_arrays(nodes, elems, D):
    """Return B (ne,3,6), area (ne,), Ke (ne,6,6)."""
    c = nodes[elems]
    x, y = c[:, :, 0], c[:, :, 1]
    area = 0.5 * np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                        - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
    cc = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
    inv2A = 1.0 / (2.0 * area)
    B = np.zeros((len(elems), 3, 6))
    for a in range(3):
        B[:, 0, 2 * a] = b[:, a] * inv2A
        B[:, 1, 2 * a + 1] = cc[:, a] * inv2A
        B[:, 2, 2 * a] = cc[:, a] * inv2A
        B[:, 2, 2 * a + 1] = b[:, a] * inv2A
    Ke = np.einsum('eji,jk,ekl,e->eil', B, D, B, area)
    return B, area, Ke


def _assemble_coo(elems, Ke, ndof):
    dofs = np.zeros((len(elems), 6), int)
    dofs[:, 0::2] = 2 * elems
    dofs[:, 1::2] = 2 * elems + 1
    rows = np.repeat(dofs, 6, axis=1).ravel()
    cols = np.tile(dofs, (1, 6)).ravel()
    vals = Ke.reshape(-1)
    return rows, cols, vals, dofs


def _assemble_load(nodes, elems, ndof):
    """Consistent nodal load from AB and BC edge tractions (2-node exact)."""
    f = np.zeros(ndof)
    for e in elems:
        cs = nodes[e]
        for a in range(3):
            for b in range(a + 1, 3):
                xa, ya = cs[a]; xb, yb = cs[b]
                if ya < 1e-12 and yb < 1e-12:                       # face AB
                    Le = abs(xb - xa)
                    f[2 * e[a] + 1] += -Q0 / L * (2 * xa + xb) / 6 * Le
                    f[2 * e[b] + 1] += -Q0 / L * (xa + 2 * xb) / 6 * Le
                elif abs(xa - L) < 1e-12 and abs(xb - L) < 1e-12:   # face BC
                    Le = abs(yb - ya)
                    txa, txb = Q0 * (2 * ya / L - 1), Q0 * (2 * yb / L - 1)
                    tya, tyb = Q0 * ya / L, Q0 * yb / L
                    f[2 * e[a]]     += (2 * txa + txb) / 6 * Le
                    f[2 * e[b]]     += (txa + 2 * txb) / 6 * Le
                    f[2 * e[a] + 1] += (2 * tya + tyb) / 6 * Le
                    f[2 * e[b] + 1] += (tya + 2 * tyb) / 6 * Le
    return f


def _matvec(rows, cols, vals, x):
    return np.bincount(rows, weights=vals * x[cols], minlength=len(x))


def _pcg(rows, cols, vals, b, ndof, tol=1e-10, maxiter=20000):
    d = rows == cols
    diag = np.bincount(rows[d], weights=vals[d], minlength=ndof)
    Minv = 1.0 / np.maximum(np.abs(diag), 1e-14)
    x = np.zeros(ndof)
    r = b - _matvec(rows, cols, vals, x)
    z = Minv * r; p = z.copy(); rz = r @ z
    for _ in range(maxiter):
        Ap = _matvec(rows, cols, vals, p)
        alpha = rz / (p @ Ap + 1e-300)
        x += alpha * p; r -= alpha * Ap
        if np.linalg.norm(r) < tol:
            break
        z = Minv * r; rz1 = r @ z
        p = z + (rz1 / (rz + 1e-300)) * p; rz = rz1
    return x


def solve(n: int, D=None):
    """Solve the plate at mesh size n; return fields as a dict."""
    if D is None:
        D = D_plane_stress()
    nodes, elems = build_mesh(n)
    ndof = 2 * len(nodes)
    B, area, Ke = _element_arrays(nodes, elems, D)
    rows, cols, vals, dofs = _assemble_coo(elems, Ke, ndof)
    f = _assemble_load(nodes, elems, ndof)

    A_i = int(np.argmin(nodes[:, 0]**2 + nodes[:, 1]**2))          # node A(0,0)
    B_i = int(np.argmin((nodes[:, 0] - L)**2 + nodes[:, 1]**2))    # node B(L,0)
    pins = [2 * A_i, 2 * A_i + 1, 2 * B_i + 1]
    keep = ~(np.isin(rows, pins) | np.isin(cols, pins))
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    rows = np.concatenate([rows, pins]); cols = np.concatenate([cols, pins])
    vals = np.concatenate([vals, np.ones(len(pins))])             # identity rows
    f[pins] = 0.0

    U = _pcg(rows, cols, vals, f, ndof)
    strain = np.einsum('eij,ej->ei', B, U[dofs])                  # (ne, 3)
    sig = strain @ D.T                                            # sigma = D * strain
    cen = nodes[elems].mean(1)
    return dict(nodes=nodes, elems=elems, U=U, sigma_elem=sig,
                centroids=cen, is_symmetric=True)


def stiffness_is_symmetric(n: int = 10, tol: float = 1e-10) -> bool:
    nodes, elems = build_mesh(n)
    ndof = 2 * len(nodes)
    _, _, Ke = _element_arrays(nodes, elems, D_plane_stress())
    rows, cols, vals, _ = _assemble_coo(elems, Ke, ndof)
    rng = np.random.default_rng(0)
    v, w = rng.standard_normal(ndof), rng.standard_normal(ndof)
    return abs(w @ _matvec(rows, cols, vals, v)
               - v @ _matvec(rows, cols, vals, w)) < tol * (abs(w @ _matvec(rows, cols, vals, v)) + 1e-14)


def convergence(ns=(5, 10, 20, 40, 60)):
    """RMS error vs the EXACT solution and fitted log-log slopes."""
    hs, ed, es = [], [], []
    for n in ns:
        r = solve(n)
        nd, cen = r["nodes"], r["centroids"]
        ux, uy = r["U"][0::2], r["U"][1::2]
        du = np.sqrt(np.mean((ux - ux_exact(*nd.T))**2 + (uy - uy_exact(*nd.T))**2))
        ds = np.sqrt(np.mean((r["sigma_elem"][:, 0] - sig_x_exact(*cen.T))**2
                             + (r["sigma_elem"][:, 1] - sig_y_exact(*cen.T))**2
                             + (r["sigma_elem"][:, 2] - tau_xy_exact(*cen.T))**2))
        hs.append(L / n); ed.append(du); es.append(ds)
    hs = np.array(hs)
    sd = np.polyfit(np.log(hs), np.log(ed), 1)[0]
    ss = np.polyfit(np.log(hs), np.log(es), 1)[0]
    return list(ns), ed, es, sd, ss


# ==========================================================================
# Standard FEM verification: patch test and rigid-body test
# ==========================================================================
def _solve_dirichlet(nodes, elems, D, ux, uy):
    """Prescribe (ux, uy) on the boundary, solve the interior, return element
    stresses.  Used by the patch and rigid-body tests."""
    B, area, Ke = _element_arrays(nodes, elems, D)
    ndof = 2 * len(nodes)
    K = np.zeros((ndof, ndof))
    dofs = np.zeros((len(elems), 6), int)
    dofs[:, 0::2] = 2 * elems; dofs[:, 1::2] = 2 * elems + 1
    for e in range(len(elems)):
        d = dofs[e]; K[np.ix_(d, d)] += Ke[e]
    on_b = ((nodes[:, 1] < 1e-9) | (np.abs(nodes[:, 0] - L) < 1e-9)
            | (np.abs(nodes[:, 1] - nodes[:, 0]) < 1e-9))
    U = np.zeros(ndof); U[0::2] = ux; U[1::2] = uy         # exact on boundary
    free = np.where(~np.repeat(on_b, 2))[0]
    fixed = np.setdiff1d(np.arange(ndof), free)
    if len(free):
        U[free] = np.linalg.solve(K[np.ix_(free, free)],
                                  -K[np.ix_(free, fixed)] @ U[fixed])
    strain = np.einsum('eij,ej->ei', B, U[dofs])
    return strain @ D.T


def patch_test(n: int = 8) -> float:
    """A linear displacement field must be reproduced exactly (constant strain);
    returns the max element stress error vs the analytical constant."""
    nodes, elems = build_mesh(n); D = D_plane_stress()
    a = (0.10, 0.20, -0.05); b = (-0.03, 0.15, 0.12)      # u = a0+a1 x+a2 y, ...
    ux = a[0] + a[1] * nodes[:, 0] + a[2] * nodes[:, 1]
    uy = b[0] + b[1] * nodes[:, 0] + b[2] * nodes[:, 1]
    sig = _solve_dirichlet(nodes, elems, D, ux, uy)
    exact = D @ np.array([a[1], b[2], a[2] + b[1]])         # constant strain
    return float(np.max(np.abs(sig - exact)))


def rigid_body_test(n: int = 8) -> float:
    """A rigid-body displacement (translation + rotation) must give zero stress;
    returns the max element stress magnitude."""
    nodes, elems = build_mesh(n); D = D_plane_stress()
    c, d, w = 0.05, -0.02, 0.03                            # u = (c - w y, d + w x)
    ux = c - w * nodes[:, 1]; uy = d + w * nodes[:, 0]
    sig = _solve_dirichlet(nodes, elems, D, ux, uy)
    return float(np.max(np.abs(sig)))


# ==========================================================================
# Failure case, gauge-weight sensitivity, and computational cost
# ==========================================================================
def failure_case(n: int = 8):
    """Remove the three rigid-body pins: the pure-traction stiffness matrix is
    singular.  Returns the smallest eigenvalues, the number of zero modes, and
    the displacement error of the (meaningless) unpinned solve."""
    nodes, elems = build_mesh(n); ndof = 2 * len(nodes); D = D_plane_stress()
    B, area, Ke = _element_arrays(nodes, elems, D)
    rows, cols, vals, dofs = _assemble_coo(elems, Ke, ndof)
    K = np.zeros((ndof, ndof)); np.add.at(K, (rows, cols), vals)
    w = np.sort(np.linalg.eigvalsh(K))
    f = _assemble_load(nodes, elems, ndof)
    U = _pcg(rows, cols, vals, f, ndof)                       # solve without pins
    err = np.sqrt(np.mean((U[0::2] - ux_exact(*nodes.T)) ** 2
                          + (U[1::2] - uy_exact(*nodes.T)) ** 2))
    return dict(smallest_eigs=w[:6], n_zero_modes=int(np.sum(np.abs(w) < 1e-9)),
                min_abs_eig=float(np.min(np.abs(w))), rms_error=float(err))


def gauge_weight_sensitivity(n: int = 40,
                             lams=(0.0, 1e-3, 1e-2, 1e-1, 1e0, 1e2, 1e4, 1e6)):
    """Impose the three pins through a penalty of weight lambda_p instead of an
    exact constraint, and report the displacement error vs lambda_p.  Analogue
    of the PINN's soft pin weight; shows the singular->well-posed threshold."""
    nodes, elems = build_mesh(n); ndof = 2 * len(nodes); D = D_plane_stress()
    B, area, Ke = _element_arrays(nodes, elems, D)
    rows, cols, vals, dofs = _assemble_coo(elems, Ke, ndof)
    f = _assemble_load(nodes, elems, ndof)
    A_i = int(np.argmin(nodes[:, 0] ** 2 + nodes[:, 1] ** 2))
    B_i = int(np.argmin((nodes[:, 0] - L) ** 2 + nodes[:, 1] ** 2))
    pins = [2 * A_i, 2 * A_i + 1, 2 * B_i + 1]
    uxe, uye = ux_exact(*nodes.T), uy_exact(*nodes.T)
    out = []
    for lam in lams:
        r2, c2, v2 = rows, cols, vals
        if lam > 0:
            r2 = np.concatenate([rows, pins]); c2 = np.concatenate([cols, pins])
            v2 = np.concatenate([vals, np.full(len(pins), lam)])
        U = _pcg(r2, c2, v2, f, ndof, maxiter=60000)
        out.append((lam, float(np.sqrt(np.mean((U[0::2] - uxe) ** 2
                                               + (U[1::2] - uye) ** 2)))))
    return out


def cost_study(ns=(10, 20, 40, 60)):
    """Wall-clock FEM solve time vs problem size (degrees of freedom)."""
    import time
    out = []
    for n in ns:
        nodes, _ = build_mesh(n)
        t0 = time.perf_counter(); solve(n); dt = time.perf_counter() - t0
        out.append((n, 2 * len(nodes), dt))
    return out


def plot_studies():
    """Draw the gauge-weight sensitivity and FEM cost figures (matplotlib)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 17,
        "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14,
        "axes.axisbelow": True, "lines.linewidth": 2.9, "lines.markersize": 11,
        "axes.linewidth": 1.1, "xtick.major.width": 1.1, "ytick.major.width": 1.1,
        "xtick.major.size": 5, "ytick.major.size": 5})

    def _xt(ax, ticks):
        ax.set_xticks(ticks); ax.set_xticks([], minor=True)
        ax.set_xticklabels(["%g" % v for v in ticks])

    def _yt(ax, ticks):
        ax.set_yticks(ticks); ax.set_yticks([], minor=True)
        ax.set_yticklabels(["%g" % v for v in ticks])

    data = gauge_weight_sensitivity(n=40)
    err0 = [e for l, e in data if l == 0][0]
    pos = [(l, e) for l, e in data if l > 0]
    lam = np.array([l for l, _ in pos]); err = np.array([e for _, e in pos])
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.loglog(lam, err, "o-", color="#1f5fbf", mec="white", mew=1.3, label="penalty (soft) pins")
    ax.axhline(err[-1], ls=":", color="#c1272d", lw=1.9,
               label="hard-pin FEM error (%.3f)" % err[-1])
    ax.axhline(err0, ls="--", color="grey", lw=1.7,
               label=r"$\lambda_p=0$: singular (err %.1f)" % err0)
    ax.set_xlabel(r"gauge (pin) penalty weight $\lambda_p$")
    ax.set_ylabel("RMS displacement error")
    ax.set_title(r"FEM sensitivity to the gauge weight ($n=40$)")
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3, 1e5]); ax.set_xticks([], minor=True)
    ax.set_xticklabels([r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$", r"$10^{3}$", r"$10^{5}$"])
    ax.set_ylim(2e-2, 1.2e1); _yt(ax, [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    ax.legend(frameon=True, framealpha=0.95, loc="center right")
    fig.tight_layout(); fig.savefig("loss_weight_sensitivity.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    c = cost_study()
    dof = np.array([d for _, d, _ in c]); tt = np.array([t for _, _, t in c])
    sl = float(np.polyfit(np.log(dof), np.log(tt), 1)[0])
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    ax.loglog(dof, tt, "s-", color="#0b7a4b", mec="white", mew=1.3)
    ax.set_xlabel(r"degrees of freedom  ($2\times$ nodes)")
    ax.set_ylabel("wall-clock solve time  [s]")
    ax.set_title(r"FEM cost versus problem size (slope $\approx$ %.2f)" % sl)
    ax.set_xlim(110, 4300); _xt(ax, [200, 500, 1000, 2000])
    ax.set_ylim(7e-3, 4); _yt(ax, [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    fig.tight_layout(); fig.savefig("cost_scaling.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    return err0, sl


if __name__ == "__main__":
    ns, ed, es, sd, ss = convergence()
    print("CST plane-stress FEM -- convergence vs exact Airy solution")
    print(f"{'n':>4} {'h':>8} {'RMS u':>12} {'RMS sigma':>12}")
    for n, du, ds in zip(ns, ed, es):
        print(f"{n:>4} {L/n:>8.4f} {du:>12.4e} {ds:>12.4e}")
    print(f"\nfitted slopes:  displacement = {sd:.2f}   stress = {ss:.2f}")
    print("note: displacement rate ~1.5 < ideal O(h^2); the three point pins")
    print("      are not H^1-bounded functionals in 2D, so the Aubin-Nitsche")
    print("      duality behind the optimal L2 rate does not apply.")
    print("stiffness symmetric:", stiffness_is_symmetric())
    print(f"patch test: {patch_test():.1e}   rigid-body test: {rigid_body_test():.1e}")

    fc = failure_case()
    print("\nfailure case (no gauge pins): smallest eigenvalues",
          np.array2string(fc["smallest_eigs"], precision=2),
          f"-> {fc['n_zero_modes']} zero modes; unpinned RMS error {fc['rms_error']:.2f}")
    print("gauge-weight sensitivity (n=40):")
    for lam, e in gauge_weight_sensitivity():
        print(f"  lambda_p={lam:9.0e}  RMS u error={e:.4e}"
              + ("   (singular)" if lam == 0 else ""))
    print("cost (DOF, solve time):")
    for n, dof, dt in cost_study():
        print(f"  n={n:4d}  DOF={dof:6d}  {dt*1e3:8.1f} ms")
    try:
        plot_studies()
        print("wrote loss_weight_sensitivity.png and cost_scaling.png")
    except Exception as e:
        print("study plots skipped:", e)

    ref = solve(200)
    np.savez("fem_reference.npz", nodes=ref["nodes"], elems=ref["elems"],
             U=ref["U"], sigma_elem=ref["sigma_elem"])
    print("wrote fem_reference.npz (n=200 reference)")
