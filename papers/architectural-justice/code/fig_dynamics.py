"""fig_dynamics.py -- draws the model-illustration figure (credit-information dynamics).

Simulates the information-stock model of Section 3 for 100,000 applicants per group with
rho = 0.3, alpha = 0.2, beta = 0.5, b = 0.2, a0 = 0.35, a1 = 0.15 (q = 0.8), starting both
groups at pi = 0.3; states are projected onto [0, 1] each period. No real data are used.

  Panel a: mean information gap over 40 periods for Gaussian shocks with sd 0.02 and 0.15,
           against the interior-regime closed form.
  Panel b: empirical distribution functions of the information stock after 300 periods: group 0
           and group 1 with equal shock sd 0.10, and group 1 with sd 0.30.

The numbers quoted in the text about this figure come from code/proofs_verification.py.

Usage: python code/fig_dynamics.py
Output: paper/figures/paper1/fig2_bounded_dynamics.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures", "paper1", "fig2_bounded_dynamics.png")
RHO, ALPHA, BETA, B, A0, A1 = 0.3, 0.2, 0.5, 0.2, 0.35, 0.15
N = 100_000


def simulate(a, sigma, T, rng, pi0=0.3):
    pi = np.full(N, pi0); means = [pi.mean()]
    for _ in range(T):
        A = (rng.random(N) < np.clip(a + BETA * pi, 0, 1)).astype(float)
        pi = np.clip((1 - RHO) * pi + RHO * B + ALPHA * A + sigma * rng.standard_normal(N), 0, 1)
        means.append(pi.mean())
    return np.array(means), pi


def main(seed=0):
    rng = np.random.default_rng(seed)
    q = 1 - RHO + ALPHA * BETA
    t = np.arange(41)
    cf = ALPHA * (A0 - A1) * (1 - q ** t) / (1 - q)                     # closed form from a zero initial gap
    gaps = {}
    for s in (0.02, 0.15):
        m0, _ = simulate(A0, s, 40, rng); m1, _ = simulate(A1, s, 40, rng); gaps[s] = m0 - m1
    _, p0 = simulate(A0, 0.10, 300, rng); _, p1 = simulate(A1, 0.10, 300, rng); _, p1v = simulate(A1, 0.30, 300, rng)
    grid = np.linspace(0, 1, 201)
    F = lambda x: (np.sort(x)[None, :] <= grid[:, None]).mean(1)

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                         "savefig.bbox": "tight", "axes.titlelocation": "left"})
    # Methods:
    # 1. Simulates the information-stock model for 100,000 applicants per group (rho=0.3, alpha=0.2, beta=0.5, b=0.2, a0=0.35, a1=0.15), both groups starting at 0.3, with projection onto [0,1].
    # 2. Panel a: mean information gap over 40 periods for Gaussian shocks with sd 0.02 and 0.15, against the interior-regime closed form from a zero initial gap.
    # 3. Panel b: empirical distribution functions after 300 periods; group 0 and group 1 with shock sd 0.10, and group 1 with sd 0.30.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(wspace=0.35))
    ax1.plot(t, cf, color="0.2", lw=1.6, label="Closed form (interior regime)")
    ax1.plot(t, gaps[0.02], "o", ms=3, color="#1f5fa8", label="Simulated, shock sd 0.02")
    ax1.plot(t, gaps[0.15], "s", ms=3, mfc="none", color="#d17a00", label="Simulated, shock sd 0.15")
    ax1.set_xlabel("Period t"); ax1.set_ylabel(r"Mean information gap $\Delta_t$")
    ax1.set_title("Closed form holds only for small shocks"); ax1.legend(loc="lower right"); ax1.margins(0.04)
    ax2.plot(grid, F(p0), color="#1f5fa8", lw=1.6, label="Group 0")
    ax2.plot(grid, F(p1), color="#d17a00", lw=1.6, label="Group 1, same shocks")
    ax2.plot(grid, F(p1v), color="#d17a00", lw=1.6, ls="--", label="Group 1, 3× shock sd")
    ax2.set_xlabel(r"Information stock $\pi$"); ax2.set_ylabel("Cumulative share")
    ax2.set_title("Dominance fails if group 1 is more volatile"); ax2.legend(loc="upper left"); ax2.margins(0.02)
    for ax, l in ((ax1, "a"), (ax2, "b")):
        ax.text(-0.16, 1.04, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT); plt.close(fig)
    print("max |simulated - closed form|, sd 0.02:", round(float(np.max(np.abs(gaps[0.02] - cf))), 4))


if __name__ == "__main__":
    main()
