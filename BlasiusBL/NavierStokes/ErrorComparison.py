# -*- coding: utf-8 -*-
"""
Compare the wall-normal integrated squared error of several trained models.

Loads every *_error.npy file in this folder (shape (2, nx, ny): the absolute
u and v errors on the reference grid) and plots them together.

@author: alexm
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PLOT_DIR = HERE / "plots"

X_LIM, Y_LIM = [-0.5, 1.5], [0, 0.4]   # Domain limits of the reference grid


def integrated_error(err, y):
    """E(x) = int err^2 dy (trapezoidal rule) for an (nx, ny) error grid."""
    e2 = err ** 2
    return 0.5 * np.sum((e2[:, 1:] + e2[:, :-1]) * np.diff(y), axis=1)


if __name__ == "__main__":

    files = sorted(HERE.glob("*_error.npy"))
    if not files:
        raise FileNotFoundError(f"No *_error.npy files found in {HERE}")

    fig, (ax_u, ax_v) = plt.subplots(2, 1, sharex=True, figsize=(7, 7))

    for file in files:
        errors = np.load(file)                  # (2, nx, ny): u error, v error
        x = np.linspace(*X_LIM, errors.shape[1])
        y = np.linspace(*Y_LIM, errors.shape[2])
        name = file.stem.removesuffix("_error")

        ax_u.plot(x, integrated_error(errors[0], y), label=name)
        ax_v.plot(x, integrated_error(errors[1], y), label=name)

    ax_u.set_title("Wall-normal integrated squared error")
    ax_u.set_ylabel(r"$\int (u - \hat{u})^2\,dy$")
    ax_v.set_ylabel(r"$\int (v - \hat{v})^2\,dy$")
    ax_v.set_xlabel("x")
    for ax in (ax_u, ax_v):
        ax.set_yscale("log")
        ax.legend()

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_DIR / "IntegratedError.png", dpi=200, bbox_inches="tight")
    plt.show()
