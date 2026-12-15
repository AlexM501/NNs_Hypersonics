
# %%
"""Imports"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import equinox as eqx
from jax import jit, vmap, random, value_and_grad
from typing import NamedTuple, Callable
from functools import partial
from tqdm import trange
import matplotlib.pyplot as plt
from pydoe import lhs
from scipy.optimize import brentq, minimize_scalar
from pathlib import Path
import os
import pickle
from jax import tree_util
import argparse

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- command line
# Usage: python 2D_OSW_visc.py --ma 4 --theta 15     (theta in degrees)
parser = argparse.ArgumentParser(description="PINN for an oblique shock wave")
parser.add_argument("--ma", type=float, default=2, help="freestream Mach number")
parser.add_argument("--theta", type=float, default=10.0, help="wedge angle in degrees")
cli, _ = parser.parse_known_args()   # ignore unknown args (e.g. from the interactive window)

# ---------------------------------------------------------------- physics
GAMMA = 1.4
MA = cli.ma
THETA = np.radians(cli.theta)

RHO0 = 1  #kgm^-3
e_INF = 1.0 / (GAMMA*(GAMMA - 1)*MA**2)

# ---------------------------------------------------------------- SETUP

LAYERS = [2, 20, 20, 20, 20, 20, 20, 20, 5]

NADAM = 30000   #Number of ADAM iterations
N_IN_ADAM = 5000  #Number of col points in ADAM stage
LR_NET, LR_END = 1e-3, 1e-6

NBROYDEN = 20000  #Number of broyden iterations
N_IN_BROYDEN = 5000   #Number of col points in Broyden stage

BATCH_SIZE = 50000    # post-processing: points per GPU batch for network/residual evaluation

NDATA = 2300

W_BC = 5   #Weight penalty of boundary conditions
W_VISC = 1   #Weight penalty of artificial viscosity


WIND_UP = 1000   #Determines how quickly physics is added to loss funciton
REDUCE_V = [10000,20000]    #Start reducing nu after this step between these steps
K = 1               #Exponent of nu decay
nu0 = 7.5e-4  #Inital artificial viscosity

HERE = Path(__file__).resolve().parent
PLOT_DIR = HERE / "plots"
MODEL_NAME = f"opt_OSW_M{MA:g}_T{np.degrees(THETA):g}.pkl"
SAVE_DIR = HERE.parent

BPD = True    #Boundary point density (increases BPD by 4 in [0,0.1]^2)



# %%
"""Functions""" 

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_d: list
    loss_f: list
    loss_v: list 

# ---------------------------------------------------------------- network
def init_params(key, sizes):
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        W = jax.random.normal(sub, (n_in, n_out)) / jnp.sqrt(n_in)
        params.append((W, jnp.zeros(n_out)))
    return params

def mlp(params, xy):
    h = xy
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = params[-1]
    return h @ W + b

def prim(params, xy):

    """
        Predict the non-dimensional solution (u, v, rho, e, nu) at one point (x, y).

        rho/rhoinf = exp(o2), e/einf = exp(o3),  network predicts ln(rho), ln(e)
    """

    x_con = jnp.array([xy[0], xy[1]])     # combine x and Y into one input vector

    o = mlp(params, x_con)

    return jnp.array([o[0], o[1], jnp.exp(o[2]), jnp.exp(o[3]), jnp.exp(o[4])])

# ---------------------------------------------------------------- PDE
def fluxes(params, xy):
    """Convective fluxes at one point. Shape (2, 4) = [Fx, Fy]."""
    u, v, rho, e_hat, nu = prim(params, xy)                  # prim returns [u, v, rho, e'/einf']

    q = jnp.sqrt(u**2 + v**2)

    e = e_INF * e_hat

    E = e + (q*q) /2
    p = rho*e*(GAMMA-1)

    H = E + p / rho

    Fx = jnp.array([rho * u,
                    rho * u * u + p,
                    rho * u * v,
                    rho*H*u ])
    Fy = jnp.array([rho * v,
                    rho * u * v,
                    rho * v * v + p,
                    rho*H*v])

    visc = nu*((jnp.sqrt(GAMMA*p / rho)) + q)
    
    return jnp.stack([Fx, Fy]), visc

@jit
def conserved(params, xy):

    u, v, rho, e_hat, *_ = prim(params, xy)   
    e = e_INF * e_hat
    E = e + (u**2 + v**2) / 2
    return jnp.array([rho, rho*u, rho*v, rho*E])

@jit
def laplacian_W(params, xy):
    H = jax.hessian(conserved, argnums=1)(params, xy)   # H[k, i, j] = d²W_k / dx_i dx_j
    return H[:, 0, 0] + H[:, 1, 1]                       # (4,)  = d²W/dx² + d²W/dy²

@jit
def residual(params, xy):
    """div(F) at one point via autodiff of the flux. Shape (4,)."""
    J, visc = jax.jacfwd(fluxes, argnums=1, has_aux=True)(params, xy)   # J[d, k, j] = dF_{d,k}/dx_j
    G = visc * laplacian_W(params, xy) 

    div_F = J[0, :, 0] + J[1, :, 1]

    return div_F - G

@jit
def loss_ff(params, xy):

    res = vmap(residual, in_axes=(None, 0))(params, xy)

    return jnp.mean(res ** 2) 

@jit 
def loss_visc(params, xy, nu_tilda):

    visc = vmap(prim, in_axes=(None, 0))(params, xy)[:, 4]

    return jnp.mean(jnp.abs(visc - nu_tilda))


@jit
def loss_df(params, bc):
    """Boundary-condition loss. bc = (inflow, wall, top, outflow) from boundary_points()."""

    IN_, WALL, TOP, OUTFLOW = bc

    f = jax.vmap(prim, in_axes=(None, 0))

    q_in, q_wall, q_top = (f(params, p) for p in (IN_, WALL, TOP))

    loss_bc = (
    jnp.mean((q_in[:, 0] - np.cos(THETA)) ** 2          # u = cos(θ)
               + (q_in[:, 1] + np.sin(THETA)) ** 2      # v = -sin(θ)
               + (q_in[:, 2] - 1.0) ** 2                # rho = rho_inf
               + (q_in[:, 3] - 1.0) ** 2   )            # e = e_inf

    + jnp.mean((q_top[:, 0] - np.cos(THETA)) ** 2            # u = cos(θ)
                   + (q_top[:, 1] + np.sin(THETA)) ** 2      # v = -sin(θ)
                   + (q_top[:, 2] - 1.0) ** 2                # rho = rho_inf
                   + (q_top[:, 3] - 1.0) ** 2   )            # e = e_inf

    + jnp.mean(  (q_wall[:, 1]) ** 2)                        # v = 0
        
    )

    return loss_bc

def boundary_points(ndata, X_LIM, Y_LIM):

    x0 = X_LIM[0]
    x1 = X_LIM[1]
    y0 = Y_LIM[0]
    y1 = Y_LIM[1]
    
    # Create evenly spaced points around boundary
    dx = 4.6/ndata

    n_inlet1 = round(ndata*2/23 - 1)
    n_inlet2 = round(ndata*9/46)
    n_top = round(ndata*1/4.6 + 1)
    n_wall1 = round(ndata*2/23)
    n_wall2 = round(ndata*9/46 + 1)
    n_out = round(ndata*1/4.6 - 1)

    in_Y = jnp.concatenate([jnp.linspace(y0+(dx/4), 0.1*y1, n_inlet1, endpoint=False), jnp.linspace(0.1*y1, 1*y1, n_inlet2, endpoint=False)])
    in_X = jnp.ones_like(in_Y)*x0
    inflow = jnp.stack([in_X, in_Y], axis=1)

    top_X = jnp.linspace(x0, x1, n_top, endpoint=True)
    top_Y = jnp.ones_like(top_X)*y1
    top = jnp.stack([top_X, top_Y], axis=1)

    out_Y = jnp.linspace(y0+(dx), 1*y1, n_out, endpoint=False)
    out_X = jnp.ones_like(out_Y)*x1
    outflow = jnp.stack([out_X, out_Y], axis=1)

    wall_X = jnp.concatenate([jnp.linspace(x0, 0.1*x1, n_wall1, endpoint=False), jnp.linspace(0.1*x1, 1*x1, n_wall2, endpoint=True)])
    wall_Y = jnp.ones_like(wall_X)*y0
    wall = jnp.stack([wall_X, wall_Y], axis=1)

    return inflow, wall, top, outflow

def generate_cols(ncols):
        
    s = lhs(2, samples=ncols)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((ncols,2), dtype='float64')
    
    p = 1 # unclustered
    
    X_f_train[:,0] = (s[:, 0])*(X_LIM[1]-X_LIM[0]) + X_LIM[0]
    X_f_train[:,1] = (s[:, 1]**p)*(Y_LIM[1]-Y_LIM[0]) + Y_LIM[0]

    return jnp.asarray(X_f_train)

# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_y(params, xy):
    """
    Predict u(x, y) for a full set of test points.
    """
    u_pred = vmap(prim, (None, 0))(params, xy)
    
    return u_pred

def make_adam(lr_net, end_value, decay_steps):

    # Linear decay from lr_net to end_value over decay_steps
    lr_sched = optax.linear_schedule(
        init_value=lr_net,
        end_value=end_value,
        transition_steps=decay_steps)

    return optax.adam(lr_sched)

# ---------------------------------------------------------
# One adam optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step_adam(opt_state, params, xy, bc, optimizer, it):

    """One Adam step on the network parameters."""

    t1, t2 = REDUCE_V
    frac = jnp.clip((it - t1) / (t2 - t1), 0.0, 1.0)    
    nu_tilda = nu0 * (1.0 - frac) ** K                  

    def total_loss(params, it):
        a = WIND_UP
        b = jnp.exp(-a / (it + 1))   # +1 avoids dividing by zero on the first step

        bias_f = b / (1 + b)    #slowly adds in physics
        bias_d = 1 / (1 + b)

        ld = loss_df(params, bc)*W_BC
        lp = loss_ff(params, xy)
        lv = loss_visc(params, xy, nu_tilda)*W_VISC

        return ld*bias_d + lp*bias_f + lv, (ld, lp, lv)              # (value to differentiate, aux)

    (_, (ld, lp, lv)), grads = value_and_grad(total_loss, has_aux=True)(params, it)  #pass unbiased loss
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, ld, lp, lv

# ---------------------------------------------------------
# (optimistix SSBFGS)
# ---------------------------------------------------------

class BFGSBacktracking(optx.AbstractSSBFGS):
    """Self-scaled BFGS + backtracking Armijo line search."""

    rtol: float
    atol: float
    norm: Callable
    use_inverse: bool
    descent: optx.AbstractDescent
    search: optx.AbstractSearch
    verbose: Callable[..., None]

    def __init__(self, rtol, atol, norm=optx.max_norm, use_inverse=True, verbose=False):
        self.rtol = rtol
        self.atol = atol
        self.norm = norm
        self.use_inverse = use_inverse
        self.descent = optx.NewtonDescent()
        self.search = optx.BacktrackingArmijo()
        # Borrow optimistix's own conversion of `verbose` into a print function
        self.verbose = optx.BFGS(rtol=rtol, atol=atol, verbose=verbose).verbose


def train_optimistix(xy, bc, nIter, state, print_every=500,
                     save_every=5000, save_path=HERE / MODEL_NAME):
    """SSBFGS stage, driven step by step so the Hessian approximation is built up over the
    whole run (calling optx.minimise in chunks resets it to the identity every chunk, and the
    line search then spends ~40 rejected steps finding the step scale again).

    Note: optimistix counts every line-search trial as a step, accepted or not."""

    solver = optx.BestSoFarMinimiser(BFGSBacktracking(rtol=1e-14, atol=1e-14, verbose=False))

    params, opt_state, epoch, loss_d, loss_f, loss_v = state
    args = (jnp.asarray(xy), bc)

    def total_loss(params, args):

        xy, bc = args

        ld = loss_df(params, bc)*W_BC
        lp = loss_ff(params, xy)
        lv = loss_visc(params, xy, 0.0)*W_VISC     # phase 3: nu_tilda = 0

        return ld + lp + lv, (ld, lp, lv)

    options, tags = {}, frozenset()
    f_struct, aux_struct = jax.eval_shape(total_loss, params, args)
    s = solver.init(total_loss, params, args, options, f_struct, aux_struct, tags)

    @eqx.filter_jit
    def step(params, s, args):
        params, s, aux = solver.step(total_loss, params, args, options, s, tags)
        done, result = solver.terminate(total_loss, params, args, options, s, tags)
        return params, s, aux, done


    list_d, list_f, list_v = [], [], []

    def snapshot():
        """Current state: best params so far (BestSoFarMinimiser) and the full loss history."""
        return TrainOutput(
            s.best_y, opt_state, epoch + len(list_d),
            np.concatenate([np.asarray(loss_d, dtype=float), np.asarray(jnp.stack(list_d))]),
            np.concatenate([np.asarray(loss_f, dtype=float), np.asarray(jnp.stack(list_f))]),
            np.concatenate([np.asarray(loss_v, dtype=float), np.asarray(jnp.stack(list_v))]))

    last_saved = 0
    for it in range(nIter):
        params, s, (ld, lp, lv), done = step(params, s, args)
        list_d.append(ld)
        list_f.append(lp)
        list_v.append(lv)

        # Checkpoint every save_every accepted steps (rejected line-search trials don't count)
        n_acc = int(s.state.num_accepted_steps)
        if n_acc >= last_saved + save_every:
            last_saved = n_acc - n_acc % save_every
            save_state(save_path, snapshot())

        if it % print_every == 0 or it == nIter - 1:
            print(f"  ssbfgs step {it:6d}  accepted {n_acc:6d}  "
                  f"loss p {float(lp):.5e}  loss d {float(ld):.5e}")

        if done:
            print(f"  converged after {it + 1} steps")
            break

    return snapshot()

# ---------------------------------------------------------
# Training function
# ---------------------------------------------------------

def train_adam(lr_net, end_value, nIter, bc):


    optimizer = make_adam(lr_net, end_value, decay_steps=nIter)

    # Move collocation points to the device once, instead of a host->device copy every step
    xy = generate_cols(N_IN_ADAM)

    #---Initizialise weights---
    
    key_net = random.PRNGKey(1234)

    params = init_params(key_net, LAYERS)
    opt_state = optimizer.init(params)
  
    list_d, list_f, list_v = [], [], []

     #---Training loop---

    epoch = 0
    

    pbar = trange(nIter)
    for it in pbar:

        params, opt_state, ld, lp, lv = step_adam(opt_state, params, xy, bc, optimizer, it)
        epoch = it + 1

        list_d.append(ld)
        list_f.append(lp)
        list_v.append(lv)

        if it % 10 ==0:

            xy = generate_cols(N_IN_ADAM)     # resample collocation points

            pbar.set_postfix({'Loss (physics)': f"{float(lp):.5e}",
                              'Loss (data)':    f"{float(ld):.5e}"})

    # One device->host transfer for the whole history, instead of one per entry later on
    loss_d = np.asarray(jnp.stack(list_d))
    loss_f = np.asarray(jnp.stack(list_f))
    loss_v = np.asarray(jnp.stack(list_v))

    return TrainOutput(params, opt_state, epoch, loss_d, loss_f, loss_v)


# ---------------------------------------------------------
# Post-processing
# ---------------------------------------------------------

NAMES  = ["u", "v", "rho", "T"]
LABELS = [r"$u/U_\infty$", r"$v/U_\infty$", r"$\rho/\rho_\infty$", r"$T/T_\infty$"]
EQNS   = ["continuity", "x-momentum", "y-momentum", "energy"]

residual_batch = jit(vmap(residual, in_axes=(None, 0)))

def batched(fn, params, xy, batch=BATCH_SIZE):
    """Evaluate fn(params, xy) in chunks to avoid running out of memory. Returns a NumPy array."""
    return np.concatenate([np.asarray(fn(params, xy[i:i + batch])) for i in range(0, len(xy), batch)])

def save_fig(name, dpi=200):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOT_DIR / name, dpi=dpi, bbox_inches="tight")
    plt.close()

def plot_field(X, Y, Z, title, fname, label, vmin=None, vmax=None, cmap="inferno"):
    """Filled contour of one field on the (x, y) grid. NaNs are left blank."""
    vmin = np.nanmin(Z) if vmin is None else vmin
    vmax = np.nanmax(Z) if vmax is None else vmax
    vmax = max(vmax, vmin + 1e-12)                       # guard against constant fields
    plt.figure()
    cf = plt.contourf(X, Y, Z, levels=np.linspace(vmin, vmax, 101), cmap=cmap, extend="both")
    plt.colorbar(cf, label=label)
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    save_fig(fname)

def solveOSW(theta, ma):
    """Return (weak, strong) shock ratios, each as (ur, pr, rhor, Tr).
    Both are NaN if theta exceeds the maximum deflection (detached shock)."""

    def theta_of_beta(beta):
        # theta-beta-M relation
        return np.arctan(2*(1/np.tan(beta)) * ((np.sin(beta)**2)*(ma**2) - 1) / ((ma**2)*(GAMMA+np.cos(2*beta)) + 2))

    mu = np.arcsin(1/ma)  # Mach angle: theta = 0 (weak limit)

    # Maximum deflection angle splits the weak and strong branches
    res = minimize_scalar(lambda b: -theta_of_beta(b), bounds=(mu, np.pi/2), method="bounded")
    beta_max, theta_max = res.x, -res.fun

    if theta >= theta_max:
        nan4 = (np.nan,) * 4
        return nan4, nan4, np.nan, np.nan

    def fun(beta):
        return theta_of_beta(beta) - theta

    # Weak root lies in [mu, beta_max]; strong root in [beta_max, 90 deg]
    beta_weak = brentq(fun, mu, beta_max)
    beta_strong = brentq(fun, beta_max, np.pi/2)

    return shock_ratios(beta_weak, theta, ma), shock_ratios(beta_strong, theta, ma), beta_weak, beta_strong

def shock_ratios(beta, theta, ma):

    MNs = (ma**2)*np.sin(beta)**2

    pr = 1 + (2*GAMMA)*( MNs - 1)/(GAMMA+1)

    rhor = (GAMMA+1)*MNs/((GAMMA-1)*MNs + 2)

    Tr = pr/rhor

    M2 = np.sqrt(  ((GAMMA-1)*MNs  + 2 )/( 2*GAMMA*MNs - (GAMMA-1)  ) )  *(1 / np.sin(beta-theta))

    u = M2*np.sqrt(Tr) / ma

    return u, pr, rhor, Tr

def reference_fields(theta, ma, X_star):
    X_star = np.asarray(X_star)

    (ur, pr, rhor, Tr), _, beta, _ = solveOSW(theta, ma)
    mask = np.arctan2(X_star[:, 1], X_star[:, 0]) < beta - theta   # below the shock

    n = len(X_star)
    u, v = np.full(n, np.cos(theta)), np.full(n, -np.sin(theta))

    rho, T, p = np.ones(n), np.ones(n), np.ones(n)
    u[mask], v[mask], rho[mask], T[mask], p[mask] = ur, 0.0, rhor, Tr, pr

    return np.stack([u, v, rho, T, p], axis=1)


def post_process(out, X_star, X, Y, bc, cols=None):

    params = out.params
    X, Y = np.asarray(X), np.asarray(Y)
    shape = X.shape

    q_pred = batched(predict_y, params, X_star)          # (N, 5)

    q_ref= reference_fields(THETA, MA, X_star)                # (N, 5) 

    for k, name in enumerate(NAMES):
        base = q_ref[:, k]
        err = np.linalg.norm(q_pred[:, k] - q_ref[:, k]) / np.linalg.norm(base)
        print(f"Rel L2 error {name:>3s}: {err:.3e}")


    def eval_properties(q_pred, X_star):

        (ur, pr, rhor, tr), _, beta, _ = solveOSW(THETA, MA)

        mr = ur*MA*np.sqrt(1/tr)

        BUFFER = 0.05

        mask = X_star[:, 1] < np.tan(beta-THETA)*X_star[:, 0] - (BUFFER/np.cos(beta-THETA))   # below the shock

        q_post = q_pred[mask, :]                           # post-shock points only; keep q_pred full-size for the grid

        Mr = np.mean(np.sqrt(q_post[:, 0]**2 + q_post[:, 1]**2) * MA * np.sqrt( 1 / q_post[:, 3]))
        Tr = np.mean(q_post[:, 3])
        Rhor = np.mean(q_post[:, 2])
        Pr =  np.mean(q_post[:, 3] * q_post[:, 2])

        rho = q_pred.reshape(*shape, 5)[..., 2]            # (nx, ny); row i = constant x
        x, y = X[:, 0], Y[0, :]

        drho = np.gradient(rho, y, axis=1)                 # d rho/dy along each row
        j = np.argmax(np.abs(drho), axis=1)                # shock index in each row
        y_s = y[j]

        keep = (x > 0.1) & (j > 0) & (j < len(y) - 1)      # skip leading edge and rows where the shock leaves the domain
        m = np.sum(x[keep] * y_s[keep]) / np.sum(x[keep]**2)   # least-squares slope through origin
        beta_pred = THETA + np.arctan(m)

        # One row per run: [MA, THETA, predictions (5), errors (5)]  -> shape (1, 12)
        # Columns: 0 MA | 1 THETA | 2 Pr | 3 Rhor | 4 Tr | 5 Mr | 6 beta |
        #          7 ePr | 8 eRhor | 9 eTr | 10 eMr | 11 ebeta     (angles in radians)
        Predict = np.array([[MA, THETA,
                             Pr, Rhor, Tr, Mr, beta_pred,
                             Pr - pr, Rhor - rhor, Tr - tr, Mr - mr, beta_pred - beta]])

        fname = SAVE_DIR / "Output.npy"
        if fname.is_file():
            data = np.vstack([np.load(fname), Predict])    # append this run as a new row
        else:
            data = Predict                                 # first run: start a new file
        np.save(fname, data)
        print(f"Saved run {len(data)} to {fname}")


    eval_properties(q_pred, X_star)

    # ---- Loss history
    plt.figure()
    plt.semilogy(out.loss_d, label="BC loss")
    plt.semilogy(out.loss_f, label="Physics loss")
    plt.semilogy(out.loss_v, label="Viscosity loss")
    plt.title("Model performance during training")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.legend(loc="lower left")
    save_fig("ModelPerformance.png")

    # ---- PINN, reference and error fields (same colour limits for PINN and reference)
    P = q_pred.reshape(*shape, 5)
    R = q_ref[:, :4].reshape(*shape, 4)                  # drop the pressure column
    for k, (name, lab) in enumerate(zip(NAMES, LABELS)):
        lo, hi = np.nanmin(R[..., k]), np.nanmax(R[..., k])
        plot_field(X, Y, P[..., k], f"PINN {name}", f"{name}_PINN.png", lab, lo, hi)
        plot_field(X, Y, R[..., k], f"Reference {name}", f"{name}_ref.png", lab, lo, hi)
        E = np.abs(P[..., k] - R[..., k])
        plot_field(X, Y, E, f"|error| {name}", f"{name}_error.png", lab, 0.0, np.nanquantile(E, 0.99))

    # ---- Pressure: p/p_inf = (rho/rho_inf)(e/e_inf), same colour limits for PINN and reference
    p_pred = P[..., 2] * P[..., 3]
    p_ref = q_ref[:, 4].reshape(shape)
    lo, hi = np.nanmin(p_ref), np.nanmax(p_ref)
    plot_field(X, Y, p_pred, "PINN pressure", "p_PINN.png", r"$p/p_\infty$", lo, hi, cmap="RdBu_r")
    plot_field(X, Y, p_ref, "Reference pressure", "p_ref.png", r"$p/p_\infty$", lo, hi, cmap="RdBu_r")
    E = np.abs(p_pred - p_ref)
    plot_field(X, Y, E, "|error| p", "p_error.png", r"$p/p_\infty$", 0.0, np.nanquantile(E, 0.99))
    plot_field(X, Y, P[..., 4], "PINN viscosity factor", "nu_PINN.png", r"$\nu$")


    # ---- PDE residuals, one plot per equation (log scale)
    res = batched(residual_batch, params, X_star).reshape(*shape, 4)
    for k, eqn in enumerate(EQNS):
        plot_field(X, Y, np.log10(np.asarray(res[..., k]) ** 2 + 1e-32), f"Squared residual: {eqn}",
                   f"Res_{eqn}.png", r"$\log_{10} r^2$")

    # ---- Training points (optional)
    if cols is not None:
        B = np.vstack(bc)
        plt.figure()
        plt.plot(cols[:, 0], cols[:, 1], "k.", ms=1, label="Collocation")
        plt.plot(B[:, 0], B[:, 1], "bx", ms=3, label="Boundary")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        save_fig("Points.png")

def save_state(path, out):
    state = {
        'params': out.params,
        'opt_state': out.opt_state,
        'epoch': out.epoch,                 # whichever field holds start_epoch + nIter
        'loss_d': np.asarray(out.loss_d, dtype=float),
        'loss_f': np.asarray(out.loss_f, dtype=float),
        'loss_v': np.asarray(out.loss_v, dtype=float),
    }
    state = tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, state)
    with open(path, 'wb') as f:    #write binary file
        pickle.dump(state, f)
    print(f"Saved state to {path}")

def load_state(path):
    with open(path, 'rb') as f:     #read binary file
        state = pickle.load(f)
    return TrainOutput(**state) 

# %%
"Initialisation"
if __name__ == "__main__":

    # Create Boundary points

    _, _, beta, _ = solveOSW(THETA, MA)
    
    X_LIM, Y_LIM = [0, 1],[0, np.ceil(20*np.tan(beta-THETA)) / 10]  

    BC = boundary_points(NDATA, X_LIM, Y_LIM)      # (inflow, wall, top, outflow)

    x = jnp.linspace(X_LIM[0],X_LIM[1], 1000)
    y = jnp.linspace(Y_LIM[0],Y_LIM[1], 1000)
    
        
    # Create meshgrid for full domain
    X, Y = jnp.meshgrid(x, y, indexing='ij')  
        
    # Flatten coordinates into plot points
    X_star = jnp.hstack((X.flatten()[:,None], Y.flatten()[:,None]))
    
    # Generate collocation points using Latin Hypercube Sampling

    # %%
    """ADAM"""
    out = train_adam(lr_net=LR_NET, end_value=LR_END, nIter=NADAM, bc=BC)

    # %%
    """SSBROYDEN"""
    xy_f = generate_cols(N_IN_BROYDEN)
    out = train_optimistix(xy_f, BC, nIter=NBROYDEN, state=out)

    # %%
    """Post process"""
    
    save_state(HERE / MODEL_NAME, out)
    post_process(out, X_star, X, Y, BC, cols=None)      # pass cols=xy_f to also plot the collocation points