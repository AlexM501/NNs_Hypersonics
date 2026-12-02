 # -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 15:13:15 2026

@author: alexm
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 15:17:24 2026

@author: alexm
"""

# %%
"""Imports"""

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

HERE = Path(__file__).resolve().parent

# Input data: read from the repo.
data_path = Path(os.environ.get("BLASIUS_DATA_DIR", HERE.parent / "Data"))

jax.config.update("jax_enable_x64", True)

#PDE to be learned is steady NS equation 

# u_x + v_y = 0   mass continuity

# u*u_x + v*u_y = -p_x + 1/Re * ( u_xx + u_yy)   u momentum
# u*v_x + v*v_y = -p_y + 1/Re * ( v_xx + v_yy)   v momentum

# Boundary conditions  (in scaled variables)
# Inlet  v=0 u=1     
# Symmetry  x<0   : V=0 du/dy = 0      
# Wall      y=0   : u = 0, v = 0              #no slip, no penetration
# Top       y=0.5 : du/dy = 0, P=0
# Outlet    x=1   : P=0


RE = 10000

X_LIM, Y_LIM = [-0.5,1.5], [0,0.4]   #Domain Limits

NADAM = 20000   #Number of ADAM iterations
N_IN_ADAM = 4000  #Number of col points in ADAM stage
LR_NET, LR_END = 5e-3, 1e-5

NBROYDEN = 80000    #Number of broyden iterations
N_IN_BROYDEN = 14000    #Number of col points in Broyden stage
X0 = 0.005

PLOT_STRIDE = 1       # post-processing: plot every x-station of the reference grid
BATCH_SIZE = 50_000    # post-processing: points per GPU batch for network/residual evaluation

NDATA = 1500
N_CHUNKS = 15

W_BC = 10.0   #Weight penalty of boundary conditios

# Boundary-layer (stretched) scaling: Y = sqrt(Re) y, V = sqrt(Re) v, P = sqrt(Re) p.
# The network works internally in (x, Y) -> (u, V, P); everything outside net_u stays physical.
# Set USE_BL_SCALING = False to recover the original unscaled formulation exactly.
USE_BL_SCALING = True
SQRE = float(np.sqrt(RE)) if USE_BL_SCALING else 1.0
YSCALE = 10.0 if USE_BL_SCALING else 1.0      # network input is Y / YSCALE (keeps it O(1))

key = random.key(12)  # Random key with seed 12
key_test = random.split(key, 2)


# %%
"""Function Def"""

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_d: list
    loss_f: list

def random_layer_params(m, n, key, scale):
    
    """
    Initialize weights and biases for one layer.

    Parameters:
        m : int
            Number of input neurons
        n : int
            Number of output neurons
        key : JAX random key
            Random key for parameter generation
        scale : float
            Scaling factor for weight initialization

    Returns:
        (W, b) : tuple
            W = weight matrix of shape (m, n)
            b = bias vector of shape (n,)
    """
    w_key, b_key = random.split(key)

    # Randomly initialize weights and set biases to zero
    return scale * random.normal(w_key, (m, n)), jnp.zeros(n)

def init_network_params(sizes, key):
    """
    Initialize the full neural network.

    Parameters:
        sizes : list
            Example: [2, 20, 20, 1]
            means input layer = 2, two hidden layers of 20, output = 1
        key : JAX random key

    Returns:
        params : list of (W, b) tuples for all layers
    """
    keys = random.split(key, len(sizes))

    return [
        random_layer_params(m, n, k, 2.0 / (jnp.sqrt(m + n)))
        for m, n, k in zip(sizes[:-1], sizes[1:], keys)
    ]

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

# ---------------------------------------------------------
# Forward-pass
# ---------------------------------------------------------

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

# ---------------------------------------------------------
# Boundary points
# ---------------------------------------------------------

def boundary_points(ndata, X_LIM, Y_LIM):

    x0 = X_LIM[0]
    x1 = X_LIM[1]
    y0 = Y_LIM[0]
    y1 = Y_LIM[1]
    
    # Create evenly spaced points around boundary
    n_inlet = round(NDATA*0.5*( (y1 - y0) / (x1 - x0 + y1 - y0)))
    n_top = round(NDATA*0.5*( (x1 - x0) / (x1 - x0 + y1 - y0)))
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

# ---------------------------------------------------------
# Collocation points
# ---------------------------------------------------------

def generate_cols(ncols):
        
    s = lhs(2, samples=ncols)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((ncols,2), dtype='float64')
    
    p = 2 # clustered toward the wall
    
    X_f_train[:,0] = (s[:, 0])*(X_LIM[1]-X_LIM[0]) + X_LIM[0]
    X_f_train[:,1] = (s[:, 1]**p)*(Y_LIM[1]-Y_LIM[0]) + Y_LIM[0]

    # Separate x and y for collocation points
    x_f = X_f_train[:, 0]
    y_f = X_f_train[:, 1]

    return jnp.asarray(x_f), jnp.asarray(y_f)

# ---------------------------------------------------------
# Helper functions for gradient
# ---------------------------------------------------------

# scalar u(x, y) at a single point
def u_fn(params, x, y):
    return net_u(params, x, y)[0]

# scalar v(x, y) at a single point
def v_fn(params, x, y):
    return net_u(params, x, y)[1]

# scalar p(x, y) at a single point
def p_fn(params, x, y):
    return net_u(params, x, y)[2]

# ---------------------------------------------------------
# Calculate data loss (BCs and ICs)
# ---------------------------------------------------------

@jit
def loss_df(params):

    f = jax.vmap(net_u, in_axes=(None, 0, 0))
    g = vmap(grad(u_fn,argnums=2), in_axes=(None, 0, 0))

    q_in, q_sym, q_wall, q_top, q_out = (f(params, p[:, 0], p[:, 1]) for p in (IN_, SYM, WALL, TOP, OUTFLOW))
    g_sym = g(params, SYM[:, 0], SYM[:, 1])     # du/dy
    g_top = g(params, TOP[:, 0], TOP[:, 1])

    # Express BCs in stretched variables so every term is O(1):
    # V = sqrt(Re) v, P = sqrt(Re) p, du/dY = (du/dy) / sqrt(Re)
    s = jnp.array([1.0, SQRE, SQRE])
    q_in, q_sym, q_wall, q_top, q_out = (q * s for q in (q_in, q_sym, q_wall, q_top, q_out))
    g_sym, g_top = g_sym / SQRE, g_top / SQRE

    loss_bc = (jnp.mean((q_in[:, 0] - 1.0) ** 2 + q_in[:, 1] ** 2)
         + jnp.mean(q_sym[:, 1] ** 2 + g_sym ** 2)
         + jnp.mean(q_wall[:, 0] ** 2 + q_wall[:, 1] ** 2)
         + jnp.mean(q_top[:, 2] ** 2 + g_top ** 2)
         + jnp.mean(q_out[:, 2] ** 2))

    return loss_bc

# ---------------------------------------------------------
# Physics loss: enforce eq.
# ---------------------------------------------------------
@jit
def residual(params, x, y):

        F = net_u(params, x, y)
        J_x, J_y = jax.jacfwd(net_u, argnums=(1, 2))(params, x, y)
        (H_xx, _), (_, H_yy) = jax.jacfwd(jax.jacfwd(net_u, argnums=(1, 2)),
                                      argnums=(1, 2))(params, x, y)
        
        U, V, P = F[0], F[1], F[2]
        ux, vx, px = J_x
        uy, vy, py = J_y
        uxx, vxx = H_xx[0], H_xx[1]
        uyy, vyy = H_yy[0], H_yy[1]

        res1 = U * ux + V * uy - (1/RE)*(uxx + uyy) + px
        res2 = U * vx + V * vy - (1/RE)*(vxx + vyy) + py
        res3 = ux + vy

        # In stretched variables res1 and res3 are unchanged, but the v-momentum
        # residual is O(1/sqrt(Re)); multiply by sqrt(Re) so it is O(1) like the others.
        res2 = SQRE * res2

        return jnp.array([res1, res2, res3])

@jit
def loss_ff(params, x_f, y_f):
    """
    Residual of NS equations: sum of the mean-squared u-momentum,
    v-momentum and continuity residuals.
    """

    res = jax.vmap(residual, in_axes=(None, 0, 0))(params, x_f, y_f)

    return jnp.sum(jnp.mean(res**2, axis=0))

def residualcont(params, x, y):
    
    F = net_u(params, x, y)
    J_x, J_y = jax.jacfwd(net_u, argnums=(1, 2))(params, x, y)
            
    ux, vx, px = J_x
    uy, vy, py = J_y
    res3 = ux + vy  
    
    return res3**2


# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_y(params, x, y):
    """
    Predict u(x,t) for a full set of test points.
    """
    u_pred = vmap(net_u, (None, 0, 0))(params, x, y)
    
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
def step_adam(opt_state, params, x_f, y_f, optimizer, it):
    
    """One Adam step on the network parameters."""

    def total_loss(params, it):
        a = 1000
        b = jnp.exp(-a/it)

        bias_f = b / (1 + b)    #slowly adds in physics
        bias_d = 1 / (1 + b)
        
        ld = loss_df(params['net'])*W_BC
        lp = loss_ff(params['net'], x_f, y_f)
        return ld*bias_d + lp*bias_f, (ld, lp)                  # (value to differentiate, aux)

    (_, (ld, lp)), grads = value_and_grad(total_loss, has_aux=True)(params, it)  #pass unweighted loss
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, ld, lp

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





def train_optimistix(x_f, y_f, nIter, state):

    solver = BFGSBacktracking(rtol=1e-14, atol=1e-14, verbose=False)
    
    solver = optx.BestSoFarMinimiser(solver)

    params, opt_state, epoch, loss_d, loss_f = state
    # Collect history as NumPy chunks (a new list, so the Adam history isn't modified in place)
    hist_d = [np.asarray(loss_d, dtype=float)]
    hist_f = [np.asarray(loss_f, dtype=float)]

    x_f, y_f = jnp.asarray(x_f), jnp.asarray(y_f)

    def total_loss(params, args):
        
        x_f, y_f = args

        ld = loss_df(params)*W_BC
        lp = loss_ff(params, x_f, y_f)

        return ld + lp, (ld, lp)

    args = (x_f, y_f)

    for c in range(N_CHUNKS):      # chunks only to print progress; each restarts the Hessian approx.
            sol = optx.minimise(total_loss, solver, y0=params['net'], args=args,
                    has_aux=True, max_steps=nIter//N_CHUNKS, throw=False)
            params['net'] = sol.value
            _, (ld, lp) = total_loss(sol.value, args)
            ld, lp = float(ld), float(lp)          # one transfer each per chunk
            steps = int(sol.stats['num_steps'])
            epoch += steps

            print(f"  ssbfgs {c + 1:3d}/{N_CHUNKS}  steps {steps:5d}"
                  f"  loss p{lp:.3e} loss d{ld:.3e}")

            # Hold the chunk's loss constant over every step it took
            hist_d.append(np.full(steps, ld))
            hist_f.append(np.full(steps, lp))

            if sol.result == optx.RESULTS.successful:
                print("  converged")
                break

    return TrainOutput(params, opt_state, epoch, np.concatenate(hist_d), np.concatenate(hist_f))

# ---------------------------------------------------------
# Training function
# ---------------------------------------------------------

def train_adam(lr_net, end_value, nIter):


    optimizer = make_adam(lr_net, end_value, decay_steps=nIter)

    # Move collocation points to the device once, instead of a host->device copy every step
    x_f, y_f = generate_cols(N_IN_ADAM)

    #---Initizialise weights---
    
    key_net = random.PRNGKey(1234)

    params = {'net': init_network_params(layers, key_net)}
    opt_state = optimizer.init(params)
  
    list_d, list_f = [], []

     #---Training loop---

    epoch = 0
    

    pbar = trange(nIter)
    for it in pbar:

        params, opt_state, ld, lp = step_adam(opt_state, params, x_f, y_f, optimizer, it)
        epoch = it + 1

        list_d.append(ld)
        list_f.append(lp)

        if it % 10 ==0:

            x_f, y_f = generate_cols(N_IN_ADAM)

            pbar.set_postfix({'Loss (physics)': lp, 'Loss (data)': ld})

    # One device->host transfer for the whole history, instead of one per entry later on
    loss_d = np.asarray(jnp.stack(list_d))
    loss_f = np.asarray(jnp.stack(list_f))

    return TrainOutput(params, opt_state, epoch, loss_d, loss_f)

# ---------------------------------------------------------
# Solver for Compressible - copied from Author
# ---------------------------------------------------------


def sysFG(eta,u):
    global Pr, gamma, Me, omega, theta, viscosity_model
    # Initial conditions
    f = np.array([u[0],u[1],u[2]]) # f, f', f''
    g = np.array([u[3],u[4]]) # g, g'
    
    T_ratio = g[0] + 0.5*(Me**2.0)*(gamma-1.0)*(g[0]-f[1]**2.0)
    
    if viscosity_model == 'Sutherland':
        invC = (T_ratio**(-0.5))*((T_ratio+theta)/(1.0+theta))
    elif viscosity_model == 'Power law':
        invC = T_ratio**(1.0-omega) # Power law

    K = ((2.0*(gamma-1.0)*Me**2.0)/(2.0+(gamma-1.0)*Me**2.0)) # coefficient ue^2/(h0)e^2 in the energy equation

    # System of 1st order ODEs
    df1 = f[1]
    df2 = f[2]
    df3 = -invC*f[0]*f[2]
    dg1 = g[1]
    dg2 = -Pr*invC*f[0]*g[1] - K*(Pr-1.0)*f[2]*(f[2]-invC*f[0]*f[1])

    return np.array([df1,df2,df3,dg1,dg2])
#=====================================================
def RK4_FG(y):
    global n, h, eta

    for i in range(0,n):
        k1=h*sysFG(eta[i], y[i,:])
        k2=h*sysFG(eta[i]+0.5*h, y[i,:]+0.5*k1)
        k3=h*sysFG(eta[i]+0.5*h, y[i,:]+0.5*k2)
        k4=h*sysFG(eta[i]+h, y[i,:]+k3)
        y[i+1,:]=y[i,:] + (1.0/6.0)*(k1+2.0*k2+2.0*k3+k4)

    return y
#=====================================================
def nonlinear_FG(solverInput):
    if wall_temperature_BC_type == 'Dirichlet':
        f20, g1_wall = solverInput   # unknown: wall heat flux g'(0)
        g0_wall = g00                # fixed wall temperature (global)
    elif wall_temperature_BC_type == 'Neumann':
        f20, g0_wall = solverInput   # unknown: wall temperature g(0)
        g1_wall = g10                # fixed wall heat flux (global)

    u = np.zeros((n+1,m+2))
    u[0,:] = np.array([f00,f10,f20,g0_wall,g1_wall])

    u = RK4_FG(u)

    if wall_temperature_BC_type == 'Dirichlet':
        return (u[n,1] - f1inf, u[n,3] - g0inf)
    elif wall_temperature_BC_type == 'Neumann':
        return (u[n,1] - f1inf, u[n,3] - g0inf)
#=====================================================
def update_FG(f20,g0):
    if wall_temperature_BC_type == 'Dirichlet':
        g0_wall, g1_wall = g00, g0
    elif wall_temperature_BC_type == 'Neumann':
        g0_wall, g1_wall = g0, g10

    u = np.zeros((n+1,m+2))
    u[0,:] = np.array([f00,f10,f20,g0_wall,g1_wall])
    u = RK4_FG(u)

    f = np.empty((n+1,m)) # f, f', f''
    for i in range(0,m):
        f[:,i] = u[:,i]
    
    g = np.empty((n+1,m-1)) # g, g'
    for i in range(m,m+2):
        g[:,i-m] = u[:,i]

    return (f, g)
#=====================================================

# ---------------------------------------------------------
# Post-processing
# ---------------------------------------------------------

def skin_cf(params, x):
    """Skin friction cf = (2/Re) du/dy at the wall (y = 0), for 1D wall x-coordinates."""
    u_yf = grad(u_fn, argnums=2)
    return (2/RE)*vmap(u_yf, in_axes=(None, 0, None))(params, x, 0.)


PLOT_DIR = HERE / "plots"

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


def post_process(out, x_star, y_star, u_star, X, Y, plotcols):

    params = out.params['net']

    # Full-resolution wall coordinates for the skin-friction plot (1D, cheap)
    x_full = X[:, 0]

    # Error over the sub-domain x in [X0, 1], y in [0, 0.4] (excludes leading edge and upstream)
    X_ERR, Y_ERR = [X0, 1.0], [0.0, 0.4]
    mask = ((x_star >= X_ERR[0]) & (x_star <= X_ERR[1]) &
            (y_star >= Y_ERR[0]) & (y_star <= Y_ERR[1]))
    x_sub, y_sub, u_sub = x_star[mask], y_star[mask], u_star[mask]

    u_pred_sub = batched_eval(net_u, params, x_sub, y_sub)
    err_u_sub = jnp.linalg.norm(u_sub[:, 0] - u_pred_sub[:, 0]) / jnp.linalg.norm(u_sub[:, 0])
    err_v_sub = jnp.linalg.norm(u_sub[:, 1] - u_pred_sub[:, 1]) / jnp.linalg.norm(u_sub[:, 1])
    print('Error u : %e' % (err_u_sub))
    print('Error v : %e' % (err_v_sub))

    # Coarse grid for plotting: every PLOT_STRIDE-th station in x, all points in y
    u_ = u_star[:, 0].reshape(X.shape)[::PLOT_STRIDE]
    v_ = u_star[:, 1].reshape(X.shape)[::PLOT_STRIDE]
    X, Y = X[::PLOT_STRIDE], Y[::PLOT_STRIDE]
    x_star, y_star = X.ravel(), Y.ravel()

    u_pred = batched_eval(net_u, params, x_star, y_star)

    epochs = jnp.arange(out.epoch)

    u_pred_grid = u_pred[:, 0].reshape(X.shape)
    v_pred_grid = u_pred[:, 1].reshape(X.shape)
    p_pred_grid = u_pred[:, 2].reshape(X.shape)

    u_error_grid =   jnp.abs(u_ - u_pred_grid)
    v_error_grid =   jnp.abs(v_ - v_pred_grid)
    
    plt.figure(1)
    plt.plot(epochs, out.loss_d)
    plt.plot(epochs, out.loss_f)
    plt.title('Model performance during training') 
    plt.ylabel('MSE Loss') 
    plt.yscale('log')
    plt.xlabel('Epoch') 
    plt.legend(['Data_loss','Physics_loss',], loc='lower left') 
    save_fig("ModelPerformance.png")
    
    plt.figure(2)
    plt.title('Predicted u')
    cf = plt.contourf(X, Y, u_pred_grid, cmap='inferno', levels=np.linspace(0, jnp.max(u_pred_grid), 101))
    plt.colorbar(cf, label="u")              # attach to the filled plot explicitly
    
    cs_n = plt.contour(X, Y, u_pred_grid, levels=[0.99], colors="black", linewidths=1, linestyles="--")
    cs_n = plt.contour(X, Y, u_, levels=[0.99], colors="blue", linewidths=1, linestyles="--")
    cs_99 = plt.plot(X, 5 * np.sqrt(X / RE), "r-", lw=1, label="Blasius δ = 5√(x/Re)")

    legend_lines = [
        Line2D([0], [0], color="black", lw=1, linestyle="--",
               label="ML δ(99)"),
        Line2D([0], [0], color="blue", lw=1, linestyle="-",
               label="Numerical"),
        Line2D([0], [0], color="red", lw=1, linestyle="-",
               label="Blasius δ = 5√(x/Re)")
    ]

    plt.legend(handles=legend_lines)
    if plotcols==True:

        Bpoints = jnp.vstack([IN_ , SYM, WALL, TOP, OUTFLOW])
        
        plt.plot(X_f_train[:,0],X_f_train[:,1],"kx", lw=1)
        plt.plot(Bpoints[:,0], Bpoints[:,1],"bx", lw=1)
    plt.ylabel('Y') 
    plt.xlabel('X') 
    save_fig("U_field.png")

    plt.figure(3)
    plt.title('Predicted v')
    cf2 = plt.contourf(X, Y, v_pred_grid, cmap='inferno', levels=np.linspace(0, 0.2, 101))
    plt.colorbar(cf2, label="v") 
    plt.ylabel('Y') 
    plt.xlabel('X') 
    save_fig("V_field.png")
    
    plt.figure(4)
    plt.title('U_Error')
    cf = plt.contourf(X, Y, u_error_grid, cmap='inferno', levels=np.linspace(0, jnp.quantile(u_error_grid, 0.99), 101))
    plt.colorbar(cf, label="u-upred")              # attach to the filled plot explicitly
    plt.ylabel('Y') 
    plt.xlabel('X') 
    save_fig("U_error.png")

    plt.figure(5)
    plt.title('V_Error')
    cf = plt.contourf(X, Y, v_error_grid, cmap='inferno', levels=np.linspace(0, jnp.quantile(v_error_grid, 0.99), 101))
    plt.colorbar(cf, label="v-vpred")              # attach to the filled plot explicitly
    plt.ylabel('Y') 
    plt.xlabel('X') 
    save_fig("V_error.png")
    
    
    num = 10
    slices = np.linspace(0.1, X_LIM[1], num)  
    
    x_grid = X[:, 0]
    y_grid = Y[0, :]

    plt.figure(6)
    plt.title('Similar Solutions')
    # Single reference curve: numerical solution at the last station
    i_ref = int(np.argmin(np.abs(x_grid - slices[-1])))
    eta_ref = y_grid * np.sqrt(RE / x_grid[i_ref])
    plt.plot(u_[i_ref], eta_ref, 'k-', lw=1.2, label=f'Numerical, x={x_grid[i_ref]:.2f}')
    for xs in slices:
        i  = int(np.argmin(np.abs(x_grid - xs)))   # nearest grid station
        xi = x_grid[i]
        eta = y_grid * np.sqrt(RE / xi)            # Blasius similarity variable
        plt.plot(u_pred_grid[i], eta, ':', label=f'ML, x={xi:.2f}')
    plt.xlabel(r'$u/U_\infty$')
    plt.ylabel(r'$\eta = y\sqrt{Re/x}$')
    plt.ylim(0, 8)
    plt.legend(fontsize=7)
    save_fig("U_profiles.png")


    plt.figure(7)
    plt.title("skin friction")

    x_wall = x_full[x_full > 0]         # plate only (full resolution), skip x = 0 (singular)

    plt.plot(x_wall, skin_cf(params, x_wall)*(np.sqrt(RE*x_wall)), label='ML Pred')
    plt.plot(x_wall, 0.664*jnp.ones_like(x_wall), label='Exact')
    plt.xlabel('x')
    plt.ylabel(r'$cf * \sqrt{Re/x}$')
    plt.legend()
    save_fig("Cf.png")

    # Pressure field: for Blasius flow expect p ~ 0 away from the leading edge
    plt.figure(8)
    plt.title('Predicted p')
    p_lim = float(jnp.max(jnp.abs(p_pred_grid)))
    cf = plt.contourf(X, Y, p_pred_grid, cmap='RdBu_r', levels=np.linspace(-p_lim, p_lim, 101))
    plt.colorbar(cf, label="p")
    plt.ylabel('Y')
    plt.xlabel('X')
    save_fig("P_field.png")

    plt.figure(9)
    plt.title('Blaisus u')
    cf = plt.contourf(X, Y, u_, cmap='inferno', levels=np.linspace(0, jnp.max(u_pred_grid), 101))
    plt.colorbar(cf, label="u")              # attach to the filled plot explicitly
    plt.ylabel('Y')
    plt.xlabel('X')
    save_fig("Blasius_u.png")

    plt.figure(10)
    plt.title('Blaisus v')
    cf = plt.contourf(X, Y, v_, cmap='inferno', levels=np.linspace(0, 0.15, 101))
    plt.colorbar(cf, label="v")              # attach to the filled plot explicitly
    plt.ylabel('Y')
    plt.xlabel('X')
    save_fig("Blasius_v.png")

    # Continuity Error Plot

    cont_e = batched_eval(residualcont, params, x_star, y_star).reshape(X.shape)

    plt.figure(11)
    plt.title('Cont error')
    cf = plt.contourf(X, Y, cont_e, cmap='inferno', levels=np.linspace(0, jnp.quantile(cont_e, 0.99), 101))
    plt.colorbar(cf, label="residual") 
    plt.ylabel('Y')
    plt.xlabel('X')
    save_fig("ContError.png")

    def resplot(params, x, y):

        return jnp.mean(residual(params, x, y)) **2

    cont_p = batched_eval(resplot, params, x_star, y_star).reshape(X.shape)

    plt.figure(12)
    plt.title('Physics error')
    cf = plt.contourf(X, Y, cont_p, cmap='inferno', levels=np.linspace(0, jnp.quantile(cont_p, 0.99), 101))
    plt.colorbar(cf, label="residual") 
    plt.ylabel('Y')
    plt.xlabel('X')
    save_fig("PError.png")

    



def save_state(path, out):
    state = {
        'params': out.params,
        'opt_state': out.opt_state,
        'epoch': out.epoch,                 # whichever field holds start_epoch + nIter
        'loss_d': np.asarray(out.loss_d, dtype=float),
        'loss_f': np.asarray(out.loss_f, dtype=float),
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

    # Create Boundary points

    IN_ , SYM, WALL, TOP, OUTFLOW = boundary_points(NDATA, X_LIM, Y_LIM)
    
    # Generate collocation points using Latin Hypercube Sampling

    # Separate x and y for full test grid
    x_star = X_star[:, 0]
    y_star = X_star[:, 1]
    

    #initialise network shape
    layers = [4, 50, 50, 50, 50, 3]

    # %%
    """ADAM"""
    out = train_adam(lr_net=LR_NET, end_value=LR_END, nIter=NADAM)

    # %%
    """SSBROYDEN"""
    x_f, y_f = generate_cols(N_IN_BROYDEN)
    out = train_optimistix(x_f, y_f, nIter=NBROYDEN, state=out)

    # %%
    """Post process"""
    
    save_state("opt_NS.pkl", out)
    post_process(out, x_star, y_star, u_star, X, Y, plotcols=False)

# %%
