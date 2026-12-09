"""Draw the RBF shapes and the GCV-family score curves for the manual.

Usage: python extra_figures.py <repo copy> <figures folder>
"""

import sys

import matplotlib
import numpy as np


def main(root, out):
    # The backend and the repo copy on sys.path must be set before pyplot and pyDRTtools are imported.
    matplotlib.use("Agg")
    sys.path.insert(0, root)
    import matplotlib.pyplot as plt

    from pyDRTtools import rbf_kernels, run_simple
    from pyDRTtools.plotting import apply_plot_style

    apply_plot_style(11)
    u = np.linspace(-4, 4, 801)
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    for name in ("Gaussian", "C0 Matern", "C2 Matern", "C4 Matern", "C6 Matern", "Inverse Quadratic"):
        ax.plot(u, rbf_kernels.rbf_eval(name, u, 1.0), label=name.replace("Matern", "Matérn"))
    ax.set_xlabel(r"$x=\ln(\tau/\tau_m)$ (shape factor $\varepsilon=1$)")
    ax.set_ylabel(r"$\phi(\varepsilon x)$")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(f"{out}/rbf_shapes.pdf", metadata={"CreationDate": None})

    data = root + "/tutorial/data/2ZARC3.csv"
    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    for cv in ("GCV", "mGCV", "rGCV"):
        r = run_simple(data, cv_type=cv)
        s = r.lambda_selection
        sc = np.asarray(s.scores)
        g = np.asarray(s.grid)
        (line,) = ax.loglog(g, sc / np.nanmin(sc), label=f"{cv}: λ = {s.lambda_:.2g}")
        ax.loglog(
            [s.lambda_], [np.interp(np.log(s.lambda_), np.log(g), sc) / np.nanmin(sc)], "o", color=line.get_color()
        )
        print(cv, s.lambda_, s.effective_method)
    ax.set_ylim(0.95, 3)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("score / minimum score")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(f"{out}/lambda_scores.pdf", metadata={"CreationDate": None})
    for cv in ("LC", "re-im", "kf", "blocked-kf-1se"):
        r = run_simple(data, cv_type=cv)
        print(cv, r.lambda_selection.lambda_, r.lambda_selection.effective_method)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
