import jax.numpy as jnp
import jax
from jax import grad, jit, vmap, random, tree_util, value_and_grad
from jax.nn import tanh, relu
import numpy as np
import optax
from tqdm import trange
import matplotlib.pyplot as plt
from typing import NamedTuple, Callable
from functools import partial
from pydoe import lhs
from matplotlib.lines import Line2D
import pickle
import os
import optimistix as optx 
import equinox as eqx
from pathlib import Path

BATCH_SIZE = 50_000
RE = 10000
X_LIM, Y_LIM = [-0.5,1.5], [0,0.4]
SQRE = float(np.sqrt(RE))
YSCALE = 10.0
X0 = 0.005

HERE = Path(__file__).resolve().parent
PLOT_DIR = HERE / "plots"

# Input data: read from the repo.
data_path = Path(os.environ.get("BLASIUS_DATA_DIR", HERE.parent / "Data"))

jax.config.update("jax_enable_x64", True)

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_d: list
    loss_f: list


def load_state(path):
    with open(path, 'rb') as f:     #read binary file
        state = pickle.load(f)
    return TrainOutput(**state) 

@jit
def predict(params, X):
    """
    Compute the neural network output for input X.

    Parameters:
        params : network parameters
        X : input data (scaled)

    Returns:
        H : predicted output
    """
    H = X

    # Pass through all hidden layers with tanh activation
    for w, b in params[:-1]:
        H = tanh(jnp.dot(H, w) + b)

    # Final layer is linear
    final_w, final_b = params[-1]
    H = jnp.dot(H, final_w) + final_b

    return H

@jit
def net_u(params, x, y):
    """
    Predict the physical solution (u, v, p) at one point (x, y).

    Internally the network sees the stretched coordinate Y = sqrt(Re) y and
    outputs (u, V, P) = (u, sqrt(Re) v, sqrt(Re) p), which are all O(1) in the
    boundary layer. Converting back to (u, v, p) here means autodiff w.r.t.
    physical y applies the chain rule automatically.
    """
    Y = SQRE * y

    s = jnp.sqrt(X0 + 0.5 * (x + jnp.sqrt(x**2 + 1e-4)))     # smooth sqrt(max(x, 0))

    x_con = jnp.array([x, Y / YSCALE, s, jnp.tanh(Y / (5.0 * s))])     # combine x and Y into one input vector
    
    uVP = predict(params, x_con)

    return uVP * jnp.array([1.0, 1.0 / SQRE, 1.0 / SQRE])   # (u, V, P) -> (u, v, p)

def save_fig(name, dpi=200):
    """Save the current figure next to this script, then close it so nothing blocks."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOT_DIR / name, dpi=dpi, bbox_inches="tight")
    plt.close()


def batched_eval(fn, params, x, y, bs=BATCH_SIZE):
    """Evaluate a pointwise fn(params, x, y) over many points in chunks of bs,
    so only one chunk's intermediates (e.g. jacfwd tangents) are on the GPU at once."""
    f = jit(vmap(fn, (None, 0, 0)))
    return jnp.concatenate([f(params, x[i:i + bs], y[i:i + bs])
                            for i in range(0, x.shape[0], bs)])

def integrated_error(errors, names, X, Y, name="IntegratedError.png"):
    """Integrate the squared u and v errors across the boundary layer at each x-station,
    E_u(x) = int (u - u_hat)^2 dy,  E_v(x) = int (v - v_hat)^2 dy  (trapezoidal rule),
    and plot them against x for every model, one line per model labelled by `names`.

    errors : list of (u_error_grid, v_error_grid) tuples, one per model.
             Grids are (nx, ny) with indexing='ij'.
    names  : list of labels, same length and order as `errors`.

    Returns a dict {name: (E_u, E_v)}.
    """
    if len(errors) != len(names):
        raise ValueError(f"Got {len(errors)} error sets but {len(names)} names.")

    x_grid = np.asarray(X[:, 0])
    y_grid = np.asarray(Y[0, :])
    dy = np.diff(y_grid)                                     # (ny-1,), allows non-uniform y

    def int_y(err):
        e2 = np.asarray(err) ** 2
        return 0.5 * np.sum((e2[:, 1:] + e2[:, :-1]) * dy, axis=1)

    results = {}
    fig, (ax_u, ax_v) = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    fig.suptitle('Wall-normal integrated squared error')

    for (u_err, v_err), label in zip(errors, names):
        E_u, E_v = int_y(u_err), int_y(v_err)
        results[label] = (E_u, E_v)
        ax_u.plot(x_grid, E_u, label=label)
        ax_v.plot(x_grid, E_v, label=label)

    ax_u.set_title(r'$\int (u-\hat{u})^2\,dy$')
    ax_v.set_title(r'$\int (v-\hat{v})^2\,dy$')
    for ax in (ax_u, ax_v):
        ax.set_yscale('log')
        ax.set_xlabel('x')
        ax.set_ylabel('Integrated error')
        ax.legend()
    fig.tight_layout()
    save_fig(name)

    return results

"Initialisation"
if __name__ == "__main__":
    
    # Load data relative to this script's folder, independent of the working directory

    data_file = os.path.join(data_path, f"sol_Re{RE}.npz")   # must match Re used in Data/BlasiusData.py
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"No reference data for Re = {RE}: {data_file}. "
                                f"Run Data/BlasiusData.py with Re = {RE} first.")
    with np.load(data_file) as sol:   # compressed float64, keys 'u' and 'v'
        u_data, v_data = sol["u"], sol["v"]

    x = jnp.linspace(X_LIM[0],X_LIM[1], u_data.shape[0])
    y = jnp.linspace(Y_LIM[0],Y_LIM[1], u_data.shape[1])

    # Create meshgrid for full domain
    X, Y = jnp.meshgrid(x, y, indexing='ij')  
    
    # Flatten coordinates into test points
    X_star = jnp.hstack((X.flatten()[:,None], Y.flatten()[:,None]))
    u_star = jnp.stack((u_data.flatten(), v_data.flatten()), axis=1)

    
    # Generate collocation points using Latin Hypercube Sampling

    # Separate x and y for full test grid
    x_star = X_star[:, 0]
    y_star = X_star[:, 1]
    

    #initialise network shape
    layers = [4, 50, 50, 50, 50, 3]

    # Models to compare: pkl files (relative to this script) and their plot labels.
    # MODEL_NAMES[i] is the legend label for MODEL_FILES[i].
    MODEL_FILES = [
        'opt_NSFullModel.pkl',
    ]
    MODEL_NAMES = [
        'NS Full Model',

    u_ = u_star[:, 0].reshape(X.shape)
    v_ = u_star[:, 1].reshape(X.shape)
    x_star, y_star = X.ravel(), Y.ravel()

    errors = []
    for fname, label in zip(MODEL_FILES, MODEL_NAMES):
        out = load_state(HERE / fname)
        params = out.params['net']

        u_pred = batched_eval(net_u, params, x_star, y_star)

        u_pred_grid = u_pred[:, 0].reshape(X.shape)
        v_pred_grid = u_pred[:, 1].reshape(X.shape)

        u_error_grid = jnp.abs(u_ - u_pred_grid)
        v_error_grid = jnp.abs(v_ - v_pred_grid)
        errors.append((u_error_grid, v_error_grid))
        print(f"{label}: max |u err| = {float(u_error_grid.max()):.3e}, "
              f"max |v err| = {float(v_error_grid.max()):.3e}")

    integrated_error(errors, MODEL_NAMES, X, Y)

    
   