
# %%
"""Imports"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import equinox as eqx
from jax import grad, jit, vmap, random, value_and_grad
from typing import NamedTuple, Callable
from functools import partial
from tqdm import trange
import matplotlib.pyplot as plt
from pydoe import lhs
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp, cumulative_trapezoid
from pathlib import Path
import os
import pickle
from jax import tree_util

jax.config.update("jax_enable_x64", True)   

# ---------------------------------------------------------------- physics
GAMMA, PR, R, MA, RE, S, TREF = 1.4, 0.72, 287, 0.4, 10000, 110.4, 273.15

T0 = 300 #K
RHO0 = 1  #kgm^-3
P0 = RHO0 / (MA**2 * GAMMA)     # 71.43

# Non-dimensional temperature is T* = R T / U_inf^2 so p* = rho* T*.
# Freestream value: T*_inf = p*_inf / rho*_inf = 1 / (gamma Ma^2). Ratio to freestream: T/T_inf = T* / TINF.
TINF =  P0 / RHO0  


X_LIM, Y_LIM = [-0.5, 1.5],[0, 0.4]  

AdiabaticWall = True
T_WALL = 300 #K only used if AdiabaticWall is false

SQRE = float(np.sqrt(RE))


# ---------------------------------------------------------------- SETUP

LAYERS = [2, 20, 20, 20, 20, 20, 20, 20, 5]

YSCALE = 10.0
NADAM = 20000   #Number of ADAM iterations
N_IN_ADAM = 5000 #Number of col points in ADAM stage
LR_NET, LR_END = 1e-3, 1e-6

NBROYDEN = 80000   #Number of broyden iterations
N_IN_BROYDEN = 10000    #Number of col points in Broyden stage
X0 = 0.005

PLOT_STRIDE = 1       # post-processing: plot every x-station of the reference grid
BATCH_SIZE = 50000    # post-processing: points per GPU batch for network/residual evaluation

NBC = 2000

NSLICES = 5
NDATA = 50

W_BC = 100   #Weight penalty of boundary conditions
W_VISC = 1   #Weight penalty of artificial viscosity
W_DAT = 100  #Weight penalty of data

WIND_UP = 1000   #Determines how quickly physics is added to loss funciton
REDUCE_V = [10000,15000]    #Start reducing nu after this step between these steps
K = 1               #Exponent of nu decay
nu0 = 7.5e-4  #Initial artificial viscosity

HERE = Path(__file__).resolve().parent
PLOT_DIR = HERE / "plots"



# %%
"""Functions""" 

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_b: list
    loss_f: list
    loss_v: list 
    loss_d: list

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
        Predict the non-dimensional solution (u, v, rho, T) at one point (x, y).
        Scales: u, v by U0, rho by RHO0, T  T'by R/U0^2.
    """

    Y = jnp.sqrt(RE) * xy[1]
     
    x_con = jnp.array([xy[0], Y / YSCALE])     # combine x and Y into one input vector

    o = mlp(params, x_con)

    return jnp.array([o[0], o[1], jnp.exp(o[2]), TINF * jnp.exp(o[3]), jnp.exp(o[4])])

# ---------------------------------------------------------------- PDE
def fluxes(params, xy):
    """Convective + viscous fluxes at one point. Shape (2, 4) = [Fx, Fy]."""
    u, v, rho, T, nu = prim(params, xy)                  # prim returns [u, v, rho, T]
    g = jax.jacfwd(prim, argnums=1)(params, xy)      # g[i, j] = d q_i / d x_j
    ux, uy = g[0, 0], g[0, 1]
    vx, vy = g[1, 0], g[1, 1]
    Tx, Ty = g[3, 0], g[3, 1]

    mu = viscosity(T) / RE

    kappa = GAMMA * mu / ((GAMMA - 1.0) * PR)
    div = ux + vy
    txx = mu * (2.0 * ux - 2.0 / 3.0 * div)          # Stokes hypothesis
    tyy = mu * (2.0 * vy - 2.0 / 3.0 * div)
    txy = mu * (uy + vx)

    q = jnp.sqrt(u**2 + v**2)

    p = rho * T
    rhoE = p / (GAMMA - 1.0) + 0.5 * rho * (u**2 + v**2)

    Fx = jnp.array([rho * u,
                    rho * u * u + p - txx,
                    rho * u * v - txy,
                    (rhoE + p) * u - u * txx - v * txy - kappa * Tx])
    Fy = jnp.array([rho * v,
                    rho * u * v - txy,
                    rho * v * v + p - tyy,
                    (rhoE + p) * v - u * txy - v * tyy - kappa * Ty])

    visc = nu*((jnp.sqrt(GAMMA*p / rho)) + q)
    
    return jnp.stack([Fx, Fy]), visc

@jit
def conserved(params, xy):
    u, v, rho, T, *_ = prim(params, xy)   
    p = rho * T
    rhoE = p / (GAMMA - 1.0) + 0.5 * rho * (u**2 + v**2)
    return jnp.array([rho, rho*u, rho*v, rhoE])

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
    """Boundary-condition loss. bc = (inflow, sym, wall, top, outflow) from boundary_points()."""

    IN_, SYM, WALL, TOP, OUTFLOW = bc

    f = jax.vmap(prim, in_axes=(None, 0))
    g = vmap(jax.jacfwd(prim,argnums=1), in_axes=(None, 0))

    q_in, q_sym, q_wall, q_top, q_out = (f(params, p) for p in (IN_, SYM, WALL, TOP, OUTFLOW))

    g_sym, g_top, g_wall = g(params, SYM), g(params, TOP), g(params, WALL)    # g[:, i, j] = d q_i / d x_j


    loss_bc = (
      jnp.mean((q_in[:, 0] - 1.0) ** 2                  # u = 1
               + q_in[:, 1] ** 2                        # v = 0
               + ((q_in[:, 2] - 1.0)) ** 2         # rho = 1
               + ((q_in[:, 3] / TINF - 1.0)) ** 2) # T = T_inf

    + jnp.mean(q_sym[:, 1] ** 2                         # v = 0
               + g_sym[:,0,1] ** 2                      # du/dy = 0
               + g_sym[:,2,1] ** 2                      # drho/dy = 0
               + (g_sym[:,3,1] / TINF) ** 2)            # dT/dy = 0

    + jnp.mean(((q_top[:, 2] * q_top[:, 3] / TINF - 1.0)) ** 2)   # p = p_inf (= TINF)

    + jnp.mean(((q_out[:, 2] * q_out[:, 3] / TINF - 1.0)) ** 2)  # p = p_inf (= TINF)
    )

    if AdiabaticWall:
        loss_bc += jnp.mean(q_wall[:, 0]**2 + q_wall[:, 1]**2 + ((g_wall[:,3,1]) / TINF)**2)     # dT/dy = 0
    else:
        loss_bc += jnp.mean(q_wall[:, 0]**2 + q_wall[:, 1]**2 + (q_wall[:, 3] / TINF - T_WALL / T0)**2)  # T = T_wall

    return loss_bc

@jit
def loss_datf(params, dat, q_dat):

    pred = predict_y(params, dat)[:, :4]
    pred = pred.at[:, 3].divide(TINF) 

    loss_dat = jnp.mean( (q_dat - pred)**2 )

    return loss_dat

def boundary_points(ndata, X_LIM, Y_LIM):

    x0 = X_LIM[0]
    x1 = X_LIM[1]
    y0 = Y_LIM[0]
    y1 = Y_LIM[1]
    
    # Create evenly spaced points around boundary
    n_inlet = round(ndata*0.5*( (y1 - y0) / (x1 - x0 + y1 - y0)))
    n_top = round(ndata*0.5*( (x1 - x0) / (x1 - x0 + y1 - y0)))
    n_wall = round(n_top*x1 / (x1 - x0))
    n_sym = round(n_top* (0-x0 )/ (x1 - x0))

    in_Y = jnp.linspace(y0, y1, n_inlet, endpoint=True)
    in_X = jnp.ones_like(in_Y)*x0

    inflow = jnp.stack([in_X, in_Y], axis=1)

    top_X = jnp.linspace(x0, x1, n_top, endpoint=True)
    top_Y = jnp.ones_like(top_X)*y1

    top = jnp.stack([top_X, top_Y], axis=1)

    out_Y = jnp.linspace(y0, y1, n_inlet, endpoint=True)
    out_X = jnp.ones_like(in_Y)*x1
    
    outflow = jnp.stack([out_X, out_Y], axis=1)

    wall_X = jnp.linspace(0, x1, n_wall, endpoint=True)
    wall_Y = jnp.ones_like(wall_X)*0

    wall = jnp.stack([wall_X, wall_Y], axis=1)

    sym_X = jnp.linspace(x0, 0, n_sym, endpoint=False)
    sym_Y = jnp.ones_like(sym_X)*0

    sym = jnp.stack([sym_X, sym_Y], axis=1)

    return inflow, sym, wall, top, outflow

def data_points(ndata, X_LIM, Y_LIM, slices):

    y_points = ndata // slices

    x = jnp.linspace(X0, 1 + X0, slices)
    y = jnp.linspace(Y_LIM[0], Y_LIM[1] / 5, y_points+2)   #Put sufficient number of points inside boundary layer
    y = y[1:-1]
            
    # Create meshgrid for data points
    X, Y = jnp.meshgrid(x, y, indexing='ij')  

    X_data = jnp.hstack((X.flatten()[:,None], Y.flatten()[:,None]))

    return X_data

def viscosity(T_p):
    """Sutherland ratio mu/mu_inf for non-dimensional T_p = R T / U0^2."""
    theta = T_p / TINF                                  # T / T_inf
    mu = theta**(3/2)*(T0 + S) / (theta*T0 + S)

    return mu

def generate_cols(ncols):
        
    s = lhs(2, samples=ncols)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((ncols,2), dtype='float64')
    
    p = 2 # clustered toward the wall
    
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
def step_adam(opt_state, params, xy, bc, dat, q_dat, optimizer, it):

    """One Adam step on the network parameters."""

    t1, t2 = REDUCE_V
    frac = jnp.clip((it - t1) / (t2 - t1), 0.0, 1.0)    
    nu_tilda = nu0 * (1.0 - frac) ** K    

    def total_loss(params, it):
        a = WIND_UP
        b = jnp.exp(-a / (it + 1))   # +1 avoids dividing by zero on the first step

        bias_p = b / (1 + b)    #slowly adds in physics
        bias_b = 1 / (1 + b)

        lb = loss_df(params, bc)*W_BC
        lp = loss_ff(params, xy)
        lv = loss_visc(params, xy, nu_tilda)*W_VISC
        ld = loss_datf(params, dat, q_dat)*W_DAT

        return lb*bias_b + lp*bias_p + lv + ld*bias_b, (lb, lp, lv, ld)                  # (value to differentiate, aux)

    (_, (lb, lp, lv, ld)), grads = value_and_grad(total_loss, has_aux=True)(params, it)  #pass unbiased loss
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, lb, lp, lv, ld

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


def train_optimistix(xy, bc, dat, nIter, state, print_every=500,
                     save_every=5000, save_path="opt_NS.pkl"):
    """SSBFGS stage, driven step by step so the Hessian approximation is built up over the
    whole run (calling optx.minimise in chunks resets it to the identity every chunk, and the
    line search then spends ~40 rejected steps finding the step scale again).

    Note: optimistix counts every line-search trial as a step, accepted or not."""

    solver = optx.BestSoFarMinimiser(BFGSBacktracking(rtol=1e-14, atol=1e-14, verbose=False))

    params, opt_state, epoch, loss_b, loss_f, loss_v, loss_d = state
    args = (jnp.asarray(xy), bc)

    q_dat = reference_fields(compressible_blasius(), dat)

    def total_loss(params, args):

        xy, bc = args

        lb = loss_df(params, bc)*W_BC
        lp = loss_ff(params, xy)
        lv = loss_visc(params, xy, 0.0)*W_VISC     # phase 3: nu_tilda = 0
        ld = loss_datf(params, dat, q_dat)*W_DAT

        return lb + lp + lv+ ld, (lb, lp, lv, ld)

    options, tags = {}, frozenset()
    f_struct, aux_struct = jax.eval_shape(total_loss, params, args)
    s = solver.init(total_loss, params, args, options, f_struct, aux_struct, tags)

    @eqx.filter_jit
    def step(params, s, args):
        params, s, aux = solver.step(total_loss, params, args, options, s, tags)
        done, result = solver.terminate(total_loss, params, args, options, s, tags)
        return params, s, aux, done


    list_b, list_f, list_v, list_d = [], [], [], []

    def snapshot():
        """Current state: best params so far (BestSoFarMinimiser) and the full loss history."""
        return TrainOutput(
            s.best_y, opt_state, epoch + len(list_d),
            np.concatenate([np.asarray(loss_b, dtype=float), np.asarray(jnp.stack(list_b))]),
            np.concatenate([np.asarray(loss_f, dtype=float), np.asarray(jnp.stack(list_f))]),
            np.concatenate([np.asarray(loss_v, dtype=float), np.asarray(jnp.stack(list_v))]),
            np.concatenate([np.asarray(loss_d, dtype=float), np.asarray(jnp.stack(list_d))]),
            )

    last_saved = 0
    for it in range(nIter):
        params, s, (lb, lp, lv, ld), done = step(params, s, args)
        list_b.append(lb)
        list_f.append(lp)
        list_v.append(lv)
        list_d.append(ld)

        # Checkpoint every save_every accepted steps (rejected line-search trials don't count)
        n_acc = int(s.state.num_accepted_steps)
        if n_acc >= last_saved + save_every:
            last_saved = n_acc - n_acc % save_every
            save_state(save_path, snapshot())

        if it % print_every == 0 or it == nIter - 1:
            print(f"  ssbfgs step {it:6d}  accepted {n_acc:6d}  "
                  f"loss p {float(lp):.5e}  loss b {float(lb):.5e}")

        if done:
            print(f"  converged after {it + 1} steps")
            break

    return snapshot()

# ---------------------------------------------------------
# Training function
# ---------------------------------------------------------

def train_adam(lr_net, end_value, nIter, bc, dat):


    optimizer = make_adam(lr_net, end_value, decay_steps=nIter)

    # Move collocation points to the device once, instead of a host->device copy every step
    xy = generate_cols(N_IN_ADAM)
    q_dat = reference_fields(compressible_blasius(), dat)

    #---Initizialise weights---
    
    key_net = random.PRNGKey(1234)

    params = init_params(key_net, LAYERS)
    opt_state = optimizer.init(params)
  
    list_b, list_f, list_v, list_d = [], [], [], []

     #---Training loop---

    epoch = 0
    

    pbar = trange(nIter)
    for it in pbar:

        params, opt_state, lb, lp, lv, ld = step_adam(opt_state, params, xy, bc, dat, q_dat, optimizer, it)
        epoch = it + 1

        list_b.append(lb)
        list_f.append(lp)
        list_v.append(lv)
        list_d.append(ld)

        if it % 10 ==0:

            xy = generate_cols(N_IN_ADAM)     # resample collocation points

            pbar.set_postfix({'Loss (physics)': f"{float(lp):.5e}",
                              'Loss (bc)':      f"{float(lb):.5e}",
                              'Loss (visc)':    f"{float(lv):.5e}",
                              'Loss (data)':    f"{float(ld):.5e}"})

    # One device->host transfer for the whole history, instead of one per entry later on
    loss_b = np.asarray(jnp.stack(list_b))
    loss_f = np.asarray(jnp.stack(list_f))
    loss_v = np.asarray(jnp.stack(list_v))
    loss_d = np.asarray(jnp.stack(list_d))

    return TrainOutput(params, opt_state, epoch, loss_b, loss_f, loss_v, loss_d)

def skin_cf(params, x_wall):
    xy = jnp.stack([x_wall, jnp.zeros_like(x_wall)], axis=1)
    q = predict_y(params, xy)                                       # u, v, rho, T
    g = vmap(jax.jacfwd(prim, argnums=1), in_axes=(None, 0))(params, xy)
    mu_w = viscosity(q[:, 3])
    return 2.0 * mu_w * g[:, 0, 1] / RE                             # Cf

#=====================================================
#       Blaisus Compressible Solver
#=====================================================
def compressible_blasius(Ma=MA, Pr=PR, gamma=GAMMA, T_inf=T0, S=S,
                         adiabatic=AdiabaticWall, Tw_ratio = (T_WALL / T0), eta_max=10.0, n=2001):
    """Howarth–Dorodnitsyn similarity solution, eta = sqrt(U/(2 nu_e x)) ∫ rho/rho_e dy.
    State: [f, f', tau=C f'', g, s=(C/Pr) g' + (1-1/Pr) K C f' f'']  (exact, no dC/deta dropped)."""
    th = S / T_inf
    a  = 0.5 * (gamma - 1.0) * Ma**2
    K  = 2.0 * a / (1.0 + a)                                   # ue^2 / h0e
    T_of = lambda g, fp: g * (1.0 + a) - a * fp**2
    C_of = lambda T: np.sqrt(T) * (1.0 + th) / (T + th)       # Sutherland

    def rhs(eta, y):
        f, fp, tau, g, s = y
        C = C_of(T_of(g, fp)); fpp = tau / C
        gp = Pr / C * (s - (1.0 - 1.0 / Pr) * K * C * fp * fpp)
        return [fp, fpp, -f * fpp, gp, -f * gp]

    eta = np.linspace(0.0, eta_max, n)
    def shoot(z):
        tau0, w = z
        y0 = [0, 0, tau0, w, 0.0] if adiabatic else [0, 0, tau0, Tw_ratio / (1 + a), w]
        return solve_ivp(rhs, (0, eta_max), y0, t_eval=eta, rtol=1e-10, atol=1e-12)
    z, _, ier, msg = fsolve(lambda z: [shoot(z).y[1, -1] - 1, shoot(z).y[3, -1] - 1],
                            [0.4696, 1.0 if adiabatic else 0.0], xtol=1e-12, full_output=True)
    assert ier == 1, msg
    f, fp, tau, g, s = shoot(z).y
    T = T_of(g, fp)
    I = np.concatenate([[0], np.cumsum(0.5 * (T[1:] + T[:-1]) * np.diff(eta))])  # ∫T dη
    return dict(eta=eta, f=f, fp=fp, T=T, I=I, Cf_sqrtRex=np.sqrt(2) * tau[0], Tw=T[0])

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

def reference_fields(ref, xy):
    """Similarity solution mapped onto physical points xy (N, 2).
    Returns (N, 4) = [u, v, rho, T], NaN upstream of X0 where similarity does not apply."""
    eta_r, I_r = ref["eta"], ref["I"]
    x, y = np.asarray(xy[:, 0]), np.asarray(xy[:, 1])
    q = np.full((len(x), 4), np.nan)
    m = x >= X0
    x, y = x[m], y[m]

    I_t = y / np.sqrt(2 * x / RE)                        # target value of I(eta) = int T deta
    eta = np.interp(I_t, I_r, eta_r)
    far = I_t > I_r[-1]                                  # beyond eta_max: T = 1, so I grows with slope 1
    eta[far] = eta_r[-1] + (I_t[far] - I_r[-1])

    u = np.interp(eta, eta_r, ref["fp"]); u[far] = 1.0
    T = np.interp(eta, eta_r, ref["T"]);  T[far] = 1.0
    f = np.interp(eta, eta_r, ref["f"]);  f[far] = ref["f"][-1] + (eta[far] - eta_r[-1])
    v = (u * I_t - T * f) / np.sqrt(2 * RE * x)

    q[m] = np.stack([u, v, 1.0 / T, T], axis=1)
    return q

def plot_similarity_profiles(params, ref, stations=np.linspace(0.1, 1.0, 6), eta_max=8.0, n=400):
    """u and T profiles against the Howarth-Dorodnitsyn variable.
    Each station gets its own fine y-line (the plotting grid is too coarse inside the BL), and eta is
    computed from the PINN's own density, eta = sqrt(RE/(2x)) * int rho dy, so a converged PINN
    collapses onto the similarity curve."""
    I_max = np.interp(eta_max, ref["eta"], ref["I"])
    fig, (ax_u, ax_T) = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    ax_u.plot(ref["fp"], ref["eta"], "k-", lw=2, label="Similarity")
    ax_T.plot(ref["T"],  ref["eta"], "k-", lw=2, label="Similarity")

    for xs in stations:
        y = np.linspace(0.0, 1.2 * I_max * np.sqrt(2 * xs / RE), n)
        xy = jnp.stack([jnp.full(n, xs), jnp.asarray(y)], axis=1)
        q = np.asarray(predict_y(params, xy))
        eta = np.sqrt(RE / (2 * xs)) * cumulative_trapezoid(q[:, 2], y, initial=0.0)
        ax_u.plot(q[:, 0], eta, "--", label=f"PINN x={xs:.2f}")
        ax_T.plot(q[:, 3] / TINF, eta, "--", label=f"PINN x={xs:.2f}")

    ax_u.set_xlabel(LABELS[0])
    ax_T.set_xlabel(LABELS[3])
    ax_u.set_ylabel(r"$\eta = \sqrt{Re/(2x)}\int_0^y \rho\,dy$")
    ax_u.set_ylim(0, eta_max)
    ax_u.legend(fontsize=7)
    fig.suptitle(f"Similarity profiles, Ma = {MA}")
    save_fig("Similarity_profiles.png")

def post_process(out, X_star, X, Y, bc, dat, cols=None):

    params = out.params
    X, Y = np.asarray(X), np.asarray(Y)
    shape = X.shape

    ref = compressible_blasius()
    q_pred = batched(predict_y, params, X_star)       # (N, 4): u, v, rho, T (T in U^2/R units)
    q_pred[:, 3] /= TINF                                 # T -> T/T_inf, to match the similarity solution
    q_ref = reference_fields(ref, X_star)                # (N, 4), NaN for x < X0
    m = ~np.isnan(q_ref[:, 0])

    # ---- Relative L2 errors. rho and T are ~1 at low Ma, so normalise by their deviation from freestream
    for k, name in enumerate(NAMES):
        base = q_ref[m, k] - (1.0 if name in ("rho", "T") else 0.0)
        err = np.linalg.norm(q_pred[m, k] - q_ref[m, k]) / np.linalg.norm(base)
        print(f"Rel L2 error {name:>3s}: {err:.3e}")

    # ---- Loss history
    plt.figure()
    plt.semilogy(out.loss_b, label="BC loss")
    plt.semilogy(out.loss_f, label="Physics loss")
    plt.semilogy(out.loss_v, label="Viscosity loss")
    plt.semilogy(out.loss_d, label="Data loss")
    plt.title("Model performance during training")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss")
    plt.legend(loc="lower left")
    save_fig("ModelPerformance.png")

    # ---- PINN, reference and error fields (same colour limits for PINN and reference)
    P = q_pred.reshape(*shape, 5)
    R = q_ref.reshape(*shape, 4)
    for k, (name, lab) in enumerate(zip(NAMES, LABELS)):
        lo, hi = np.nanmin(R[..., k]), np.nanmax(R[..., k])
        plot_field(X, Y, P[..., k], f"PINN {name}", f"{name}_PINN.png", lab, lo, hi)
        plot_field(X, Y, R[..., k], f"Similarity {name}", f"{name}_ref.png", lab, lo, hi)
        E = np.abs(P[..., k] - R[..., k])
        plot_field(X, Y, E, f"|error| {name}", f"{name}_error.png", lab, 0.0, np.nanquantile(E, 0.99))

    p_pred = P[..., 2] * P[..., 3]
    p_ref = (q_ref[:, 2] * q_ref[:, 3]).reshape(shape)

    dev = np.nanmax(np.abs(p_pred[~np.isnan(p_ref)] - 1.0))
    lo, hi = 1.0 - dev, 1.0 + dev
    plot_field(X, Y, p_pred, "PINN pressure", "p_PINN.png", r"$p/p_\infty$", lo, hi, cmap="RdBu_r")
    plot_field(X, Y, p_ref, "Reference pressure", "p_ref.png", r"$p/p_\infty$", lo, hi, cmap="RdBu_r")
    E = np.abs(p_pred - p_ref)
    plot_field(X, Y, E, "|error| p", "p_error.png", r"$p/p_\infty$", 0.0, np.nanquantile(E, 0.99))
    plot_field(X, Y, P[..., 4], "PINN viscosity factor", "nu_PINN.png", r"$\nu$")

    # ---- Similarity profiles and skin friction
    plot_similarity_profiles(params, ref)

    x_w = jnp.linspace(X0, X_LIM[1], 500)
    plt.figure()
    plt.plot(x_w, skin_cf(params, x_w) * jnp.sqrt(RE * x_w), label="PINN")
    plt.axhline(ref["Cf_sqrtRex"], color="k", ls="--", label="Similarity")
    plt.title("Skin friction")
    plt.xlabel("x")
    plt.ylabel(r"$C_f\sqrt{Re_x}$")
    plt.legend()
    save_fig("Cf.png")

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
        plt.plot(dat[:, 0], dat[:, 1], "rx", ms=4, label="Data")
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
        'loss_b': np.asarray(out.loss_b, dtype=float),
        'loss_f': np.asarray(out.loss_f, dtype=float),
        'loss_v': np.asarray(out.loss_v, dtype=float),
        'loss_d': np.asarray(out.loss_d, dtype=float)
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

    BC = boundary_points(NBC, X_LIM, Y_LIM)      # (inflow, sym, wall, top, outflow)
    DAT = data_points(NDATA, X_LIM, Y_LIM, slices= NSLICES)
    
    x = jnp.linspace(X_LIM[0],X_LIM[1], 1000)
    y = jnp.linspace(Y_LIM[0],Y_LIM[1], 100)
     
    # Create meshgrid for full domain
    X, Y = jnp.meshgrid(x, y, indexing='ij')  
    
    # Flatten coordinates into plot points
    X_star = jnp.hstack((X.flatten()[:,None], Y.flatten()[:,None]))
    
    # Generate collocation points using Latin Hypercube Sampling

    # %%
    """ADAM"""
    out = train_adam(lr_net=LR_NET, end_value=LR_END, nIter=NADAM, bc=BC, dat=DAT)

    # %%
    """SSBROYDEN"""
    xy_f = generate_cols(N_IN_BROYDEN)
    out = train_optimistix(xy_f, BC, DAT, nIter=NBROYDEN, state=out)

    # %%
    """Post process"""
    
    save_state("opt_NS.pkl", out)
    post_process(out, X_star, X, Y, BC, DAT, cols=xy_f)      # pass cols=xy_f to also plot the collocation points