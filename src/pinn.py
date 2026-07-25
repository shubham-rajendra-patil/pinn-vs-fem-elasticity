"""Part 2 of 3: displacement-based PINN for the same plate.

Two independent tanh MLPs predict (u_x, u_y).  Strains come from a first
autograd pass, stresses from Hooke's law, and the equilibrium residual from a
SECOND autograd pass on the stresses.  The loss has eleven terms: 2 equilibrium
+ 6 traction (2 per face) + 3 rigid-body pins (weight lambda_p=100).  Training
is full-batch: Adam (interior points resampled every 500 steps) then L-BFGS.

The problem definition and the exact solution are imported from fem.py, so the
two files stay consistent.

Run:  python pinn.py           # trains, writes pinn_model.pt, prints errors
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

from fem import (L, E, NU, Q0, sample_interior,
                 sig_x_exact, sig_y_exact, tau_xy_exact,
                 ux_exact, uy_exact)

torch.set_default_dtype(torch.float32)


def set_seed(s=0):
    np.random.seed(s); torch.manual_seed(s)


# ==========================================================================
# Model: two 4x20 tanh MLPs
# ==========================================================================
def _mlp(width=20, depth=4):
    layers = [nn.Linear(2, width), nn.Tanh()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.Tanh()]
    layers += [nn.Linear(width, 1)]
    return nn.Sequential(*layers)


class PINN(nn.Module):
    def __init__(self, width=20, depth=4):
        super().__init__()
        self.Nx, self.Ny = _mlp(width, depth), _mlp(width, depth)
        for net in (self.Nx, self.Ny):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x, y):
        xy = torch.cat([x, y], 1)
        return self.Nx(xy), self.Ny(xy)


def _grad(o, i):
    return torch.autograd.grad(o, i, torch.ones_like(o), create_graph=True)[0]


def stresses(model, x, y):
    """Return (ux, uy, sx, sy, txy) via autograd + plane-stress Hooke."""
    ux, uy = model(x, y)
    ex, ey = _grad(ux, x), _grad(uy, y)
    gxy = _grad(ux, y) + _grad(uy, x)
    c = E / (1 - NU * NU)
    sx = c * (ex + NU * ey)
    sy = c * (NU * ex + ey)
    txy = E / (2 * (1 + NU)) * gxy
    return ux, uy, sx, sy, txy


def equilibrium(model, x, y):
    """Second autograd pass -> (R1, R2) = (dsx/dx+dtxy/dy, dtxy/dx+dsy/dy)."""
    _, _, sx, sy, txy = stresses(model, x, y)
    R1 = _grad(sx, x) + _grad(txy, y)
    R2 = _grad(txy, x) + _grad(sy, y)
    return R1, R2


# ==========================================================================
# Collocation sampling
# ==========================================================================
def _t(a):
    return torch.tensor(a.reshape(-1, 1), dtype=torch.float32, requires_grad=True)


def interior(n, seed=None):
    p = sample_interior(n, seed)
    return _t(p[:, 0]), _t(p[:, 1])


def boundary(nb):
    s = np.linspace(0, L, nb)
    z = np.zeros(nb); Lf = np.full(nb, L)
    return {                                   # (x, y) tensors per face
        "AB": (_t(s), _t(z)),                  # y = 0
        "BC": (_t(Lf), _t(s)),                 # x = L
        "AC": (_t(s), _t(s)),                  # y = x
    }


# ==========================================================================
# Eleven-term loss
# ==========================================================================
def loss_fn(model, xi, yi, bnd, lam_p=100.0, lam_eq=1.0, lam_bc=1.0):
    mse = lambda a: torch.mean(a ** 2)
    R1, R2 = equilibrium(model, xi, yi)
    Leq = mse(R1) + mse(R2)

    xa, ya = bnd["AB"]; _, _, sxa, sya, txya = stresses(model, xa, ya)
    Lab = mse(txya) + mse(sya - Q0 * xa / L)                     # tau=0, sy=q0 x/L
    xb, yb = bnd["BC"]; _, _, sxb, syb, txyb = stresses(model, xb, yb)
    Lbc = mse(sxb - Q0 * (2 * yb / L - 1)) + mse(txyb - Q0 * yb / L)
    xc, yc = bnd["AC"]; _, _, sxc, syc, txyc = stresses(model, xc, yc)
    Lac = mse(sxc - txyc) + mse(syc - txyc)                      # traction-free

    # pins: ux(A)=uy(A)=uy(B)=0
    zero = torch.zeros(1, 1)
    uxA, uyA = model(zero, zero)
    _, uyB = model(torch.full((1, 1), L), zero)
    Lpin = uxA.pow(2).mean() + uyA.pow(2).mean() + uyB.pow(2).mean()

    total = lam_eq * Leq + lam_bc * (Lab + Lbc + Lac) + lam_p * Lpin
    return total


# ==========================================================================
# Training: Adam (resample every 500) then L-BFGS
# ==========================================================================
def _disp_relL2(model, n=80):
    """Cheap displacement relative-L2 error, for error-vs-iteration logging."""
    x, y, ux, uy, *_ = evaluate_grid(model, n)
    uxe, uye = ux_exact(x, y), uy_exact(x, y)
    num = np.sqrt(np.mean((ux - uxe) ** 2 + (uy - uye) ** 2))
    den = np.sqrt(np.mean(uxe ** 2 + uye ** 2)) + 1e-30
    return num / den


def train(model, n_int=1275, n_b=50, adam_iters=5000, lbfgs_iters=500,
          resample=500, lr=1e-3, seed=0, log_every=500, lam_p=100.0):
    set_seed(seed)
    bnd = boundary(n_b)
    xi, yi = interior(n_int, seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, err_hist = [], []
    for it in range(1, adam_iters + 1):
        if it % resample == 0:
            xi, yi = interior(n_int, seed=seed + it)
        opt.zero_grad()
        loss = loss_fn(model, xi, yi, bnd, lam_p=lam_p)
        loss.backward(); opt.step()
        if it % log_every == 0 or it == 1:
            hist.append((it, loss.item()))
            err_hist.append((it, _disp_relL2(model)))   # error vs iteration
            print(f"  adam {it:5d}  loss {loss.item():.4e}  relL2(u) {err_hist[-1][1]*100:.2f}%")
    lb = torch.optim.LBFGS(model.parameters(), max_iter=lbfgs_iters,
                           line_search_fn="strong_wolfe", history_size=50)

    def closure():
        lb.zero_grad(); loss = loss_fn(model, xi, yi, bnd, lam_p=lam_p)
        loss.backward(); return loss
    lb.step(closure)
    final = loss_fn(model, xi, yi, bnd, lam_p=lam_p).item()
    hist.append((adam_iters + lbfgs_iters, final))
    err_hist.append((adam_iters + lbfgs_iters, _disp_relL2(model)))
    print(f"  lbfgs done  loss {final:.4e}")
    return hist, adam_iters, err_hist


# ==========================================================================
# Evaluation
# ==========================================================================
def evaluate_grid(model, n=200):
    xs = np.linspace(0, L, n)
    X, Y = np.meshgrid(xs, xs); m = Y <= X
    xf, yf = X[m], Y[m]
    xt, yt = _t(xf), _t(yf)
    ux, uy, sx, sy, txy = stresses(model, xt, yt)
    to = lambda z: z.detach().numpy().ravel()
    return xf, yf, to(ux), to(uy), to(sx), to(sy), to(txy)


def report_errors(model):
    x, y, ux, uy, sx, sy, txy = evaluate_grid(model, 200)
    exact = dict(ux=ux_exact(x, y), uy=uy_exact(x, y),
                 sx=sig_x_exact(x, y), sy=sig_y_exact(x, y), txy=tau_xy_exact(x, y))
    pred = dict(ux=ux, uy=uy, sx=sx, sy=sy, txy=txy)
    print("\nfield          RMS        rel-L2")
    for k in ["ux", "uy", "sx", "sy", "txy"]:
        rms = np.sqrt(np.mean((pred[k] - exact[k]) ** 2))
        rel = rms / (np.sqrt(np.mean(exact[k] ** 2)) + 1e-30)
        print(f"  {k:>4}   {rms:10.4e}   {rel*100:6.2f}%")
    return pred, exact


def loss_weight_study(lams=(1.0, 10.0, 100.0, 1000.0)):
    """Sensitivity to the gauge (pin) loss weight lambda_p: retrain from the same
    seed at each weight and record the relative-L2 errors.  Writes
    loss_weight_study.json and loss_weight_study.png."""
    import json
    rows = []
    for lam in lams:
        set_seed(0)
        m = PINN()
        train(m, lam_p=lam)
        x, y, ux, uy, sx, sy, txy = evaluate_grid(m, 200)
        rel = lambda p, e: np.sqrt(np.mean((p - e) ** 2)) / (np.sqrt(np.mean(e ** 2)) + 1e-30)
        r = dict(lam_p=lam,
                 ux=rel(ux, ux_exact(x, y)), uy=rel(uy, uy_exact(x, y)),
                 sx=rel(sx, sig_x_exact(x, y)), sy=rel(sy, sig_y_exact(x, y)),
                 txy=rel(txy, tau_xy_exact(x, y)))
        rows.append(r)
        print(f"lam_p={lam:8.1f}  ux={r['ux']*100:.2f}%  uy={r['uy']*100:.2f}%  "
              f"sx={r['sx']*100:.2f}%  sy={r['sy']*100:.2f}%  txy={r['txy']*100:.2f}%")
    json.dump(rows, open("loss_weight_study.json", "w"), indent=2)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.size": 16, "axes.titlesize": 18, "axes.labelsize": 17,
            "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14,
            "axes.axisbelow": True, "lines.linewidth": 2.9, "lines.markersize": 11,
            "axes.linewidth": 1.1, "xtick.major.width": 1.1, "ytick.major.width": 1.1,
            "xtick.major.size": 5, "ytick.major.size": 5})
        L_ = np.array([r["lam_p"] for r in rows])
        du = np.array([max(r["ux"], r["uy"]) for r in rows]) * 100
        ds = np.array([max(r["sx"], r["sy"], r["txy"]) for r in rows]) * 100
        fig, ax = plt.subplots(figsize=(8.0, 5.2))
        ax.semilogx(L_, du, "o-", color="#1f5fbf", mec="white", mew=1.3,
                    label="displacement rel-$L_2$ (worst)")
        ax.semilogx(L_, ds, "s-", color="#e08214", mec="white", mew=1.3,
                    label="stress rel-$L_2$ (worst)")
        if 100.0 in L_:
            ax.axvline(100, color="grey", ls=":", lw=1.6)
            ax.annotate("production\n$\\lambda_p=100$", xy=(100, du[list(L_).index(100.0)]),
                        xytext=(118, du.max() * 0.92), fontsize=13.5, color="grey",
                        ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", color="grey", lw=1.2))
        ib = int(np.argmin(du))
        ax.annotate("best ($<1\\%$)", xy=(L_[ib], du[ib]), xytext=(L_[ib] * 1.1, du.max() * 0.22),
                    fontsize=13.5, color="#0b7a4b",
                    arrowprops=dict(arrowstyle="->", color="#0b7a4b", lw=1.2))
        ax.set_xlabel(r"pin (gauge) loss weight $\lambda_p$")
        ax.set_ylabel(r"relative $L_2$ error  [%]")
        ax.set_title("PINN sensitivity to the pin loss weight")
        ax.set_ylim(-0.6, du.max() * 1.10)
        from matplotlib.ticker import MultipleLocator
        ax.set_xticks([1, 10, 100, 1000]); ax.set_xticks([], minor=True)
        ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.yaxis.set_major_locator(MultipleLocator(2)); ax.yaxis.set_minor_locator(MultipleLocator(1))
        ax.legend(frameon=True, framealpha=0.95, loc="upper left")
        fig.tight_layout(); fig.savefig("loss_weight_study.png", dpi=170, bbox_inches="tight")
        print("wrote loss_weight_study.json and loss_weight_study.png")
    except Exception as e:
        print("plot skipped:", e)
    return rows


if __name__ == "__main__":
    import sys, json
    if "--sweep" in sys.argv:                       # loss-weight sensitivity study
        loss_weight_study()
        sys.exit(0)
    set_seed(0)
    model = PINN()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PINN: {n_params} trainable parameters")
    hist, n_adam, err_hist = train(model)
    torch.save(model.state_dict(), "pinn_model.pt")
    json.dump({"n_adam": n_adam,
               "history": [{"epoch": e, "loss": l} for e, l in hist],
               "err_history": [{"epoch": e, "relL2_u": r} for e, r in err_hist]},
              open("history.json", "w"), indent=2)
    print("wrote pinn_model.pt and history.json")
    report_errors(model)
