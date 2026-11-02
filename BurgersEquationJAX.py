# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 10:20:30 2026

@author: alexm
"""

import jax.numpy as jnp
from jax import grad, jit, vmap
from jax import random
import numpy as np
import scipy.io
from pydoe import lhs
from jax.nn import tanh, relu
import sys
from jax.example_libraries import optimizers
from tqdm import trange
sys.path.insert(0, 'Utilities/')
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from my_plotting import newfig, savefig
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib as mpl
from matplotlib import gridspec
mpl.rcParams['text.usetex'] = False


# ---------------------------------------------------------
# Initialize parameters for one neural network layer
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# Initialize all network parameters
# ---------------------------------------------------------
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


# ---------------------------------------------------------
# Forward pass through the neural network
# ---------------------------------------------------------
@jit
def predict(params, X, lb, ub):
    """
    Compute the neural network output for input X.

    Parameters:
        params : network parameters
        X : input data
        lb : lower bound of domain
        ub : upper bound of domain

    Returns:
        H : predicted output
    """

    # Normalize inputs to the range [-1, 1]
    H = 2.0 * (X - lb) / (ub - lb) - 1.0

    # Pass through all hidden layers with tanh activation
    for w, b in params[:-1]:
        H = tanh(jnp.dot(H, w) + b)

    # Final layer is linear
    final_w, final_b = params[-1]
    H = jnp.dot(H, final_w) + final_b

    return H


# ---------------------------------------------------------
# Predict u(x,t)
# ---------------------------------------------------------
@jit
def net_u(params, x, t, lb, ub):
    """
    Predict the solution u(x,t) for one point.
    """
    x_con = jnp.array([x, t])     # combine x and t into one input vector
    y_pred = predict(params, x_con, lb, ub)
    return y_pred


# ---------------------------------------------------------
# Helper function for gradient calculation
# ---------------------------------------------------------
@jit
def net_u_grad(params, x, t, lb, ub):
    """
    Return scalar output u(x,t), used for differentiation.
    """
    x_con = jnp.array([x, t])
    y_pred = predict(params, x_con, lb, ub)
    return y_pred[0]


# ---------------------------------------------------------
# First derivatives u_t and u_x
# ---------------------------------------------------------
def net_f(params, lb, ub):
    """
    Return JIT-compiled functions for first derivatives:
        u_t = du/dt
        u_x = du/dx
    """

    def u_t(x, t):
        ut = grad(net_u_grad, argnums=2)(params, x, t, lb, ub)
        return ut

    def u_x(x, t):
        ux = grad(net_u_grad, argnums=1)(params, x, t, lb, ub)
        return ux

    return jit(u_t), jit(u_x)


# ---------------------------------------------------------
# Second derivative u_xx
# ---------------------------------------------------------
def net_fxx(params, lb, ub):
    """
    Return JIT-compiled function for second derivative:
        u_xx = d²u/dx²
    """

    def u_xx(x, t):
        _, u_x = net_f(params, lb, ub)
        ux = grad(u_x, argnums=0)(x, t)
        return ux

    return jit(u_xx)


# ---------------------------------------------------------
# Data loss: fit initial and boundary data
# ---------------------------------------------------------
@jit
def loss_data(params, x, t, lb, ub, u_train):
    """
    Compute mean squared error between prediction and known data.
    """

    # Apply net_u to all (x,t) points using vectorization
    u_pred = vmap(net_u, (None, 0, 0, None, None))(params, x, t, lb, ub)

    # Mean squared error
    loss = jnp.mean((u_pred - u_train) ** 2)
    return loss


# ---------------------------------------------------------
# Physics loss: enforce Burgers' equation
# ---------------------------------------------------------
@jit
def loss_f(params, x, t, lb, ub, nu):
    """
    Compute the PDE residual loss for Burgers' equation:

        u_t + u*u_x - nu*u_xx = 0
    """

    # Predict u at collocation points
    u = vmap(net_u, (None, 0, 0, None, None))(params, x, t, lb, ub)

    # Get derivative functions
    u_tf, u_xf = net_f(params, lb, ub)
    u_xxf = net_fxx(params, lb, ub)

    # Evaluate derivatives at all collocation points
    u_t = vmap(u_tf, (0, 0))(x, t)
    u_x = vmap(u_xf, (0, 0))(x, t)
    u_xx = vmap(u_xxf, (0, 0))(x, t)

    # Burgers' equation residual
    res = u_t + u.flatten() * u_x - nu * u_xx

    # Mean squared residual
    loss_f = jnp.mean((res.flatten()) ** 2)
    return loss_f


# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_u(params, x_star, t_star, lb, ub):
    """
    Predict u(x,t) for a full set of test points.
    """
    u_pred = vmap(net_u, (None, 0, 0, None, None))(
        params, x_star, t_star, lb, ub
    )
    return u_pred


# ---------------------------------------------------------
# Total loss = data loss + physics loss
# ---------------------------------------------------------
def loss_fn(params, x_f, t_f, x_d, t_d, lb, ub, nu, y_d):
    """
    Combine data loss and residual loss.
    """
    loss_res = loss_f(params, x_f, t_f, lb, ub, nu)
    data_loss = loss_data(params, x_d, t_d, lb, ub, y_d)
    return loss_res + data_loss


# ---------------------------------------------------------
# One optimizer step
# ---------------------------------------------------------
@jit
def step(istep, opt_state, t_d, x_d, y_d, t_f, x_f, lb, ub):
    """
    Perform one optimization step using Adam.
    """
    param = get_params(opt_state)

    # Gradient of total loss with respect to parameters
    g = grad(loss_fn, argnums=0)(param, x_f, t_f, x_d, t_d, lb, ub, nu, y_d)

    # Update optimizer state
    return opt_update(istep, g, opt_state)


# ---------------------------------------------------------
# Main training script
# ---------------------------------------------------------
if __name__ == "__main__":

    # Physical parameter: viscosity
    nu = 0.01 / np.pi

    # Number of training points from data
    N_u = 100

    # Number of collocation points for PDE residual
    N_f = 10000

    # Network architecture
    layers = [2, 20, 20, 20, 20, 20, 20, 20, 20, 
              
              20, 1]

    # -----------------------------------------------------
    # Load Burgers' equation dataset
    # -----------------------------------------------------
    data = scipy.io.loadmat('../Data/burgers_shock.mat')

    t = data['t'].flatten()[:, None]
    x = data['x'].flatten()[:, None]
    Exact = np.real(data['usol']).T

    # Create meshgrid for full domain
    X, T = np.meshgrid(x, t)

    # Flatten coordinates into test points
    X_star = np.hstack((X.flatten()[:, None], T.flatten()[:, None]))
    u_star = Exact.flatten()[:, None]
    

    # Domain bounds
    lb = X_star.min(0)
    ub = X_star.max(0)

    # -----------------------------------------------------
    # Initial condition: t = 0
    # -----------------------------------------------------
    xx1 = np.hstack((X[0:1, :].T, T[0:1, :].T))
    uu1 = Exact[0:1, :].T

    # -----------------------------------------------------
    # Boundary condition at x = -1
    # -----------------------------------------------------
    xx2 = np.hstack((X[:, 0:1], T[:, 0:1]))
    uu2 = Exact[:, 0:1]

    # -----------------------------------------------------
    # Boundary condition at x = 1
    # -----------------------------------------------------
    xx3 = np.hstack((X[:, -1:], T[:, -1:]))
    uu3 = Exact[:, -1:]

    # Stack all known points together
    X_u_train = np.vstack([xx1, xx2, xx3])

    # Generate collocation points using Latin Hypercube Sampling
    X_f_train = lb + (ub - lb) * lhs(2, N_f)

    # Add known data points into collocation set
    X_f_train = np.vstack((X_f_train, X_u_train))

    # Stack all exact values for known points
    u_train = np.vstack([uu1, uu2, uu3])

    # Randomly select N_u training points from known data
    idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
    X_u_train = X_u_train[idx, :]
    u_train = u_train[idx, :]

    # Separate x and t for data points
    x_d = X_u_train[:, 0]
    t_d = X_u_train[:, 1]

    # Separate x and t for collocation points
    x_f = X_f_train[:, 0]
    t_f = X_f_train[:, 1]

    # Separate x and t for full test grid
    x_star = X_star[:, 0]
    t_star = X_star[:, 1]

    # -----------------------------------------------------
    # Initialize network parameters
    # -----------------------------------------------------
    params = init_network_params(layers, random.PRNGKey(1234))

    # Adam optimizer
    opt_init, opt_update, get_params = optimizers.adam(5e-4)
    opt_state = opt_init(params)

    # Number of iterations
    nIter = 200 + 1

    # Lists to store losses
    ld_list = []
    lf_list = []

    # Progress bar
    pbar = trange(nIter)

    # -----------------------------------------------------
    # Training loop
    # -----------------------------------------------------
    for it in pbar:
        opt_state = step(it, opt_state, t_d, x_d, u_train, t_f, x_f, lb, ub)

        # Monitor losses during training
        if it % 1 == 0:
            params = get_params(opt_state)

            l_d = loss_data(params, x_d, t_d, lb, ub, u_train)
            l_f = loss_f(params, x_f, t_f, lb, ub, nu)

            pbar.set_postfix({'Loss': l_d, 'loss_physics': l_f})

            ld_list.append(l_d)
            lf_list.append(l_f)

    # -----------------------------------------------------
    # Prediction after training
    # -----------------------------------------------------
    u_pred = predict_u(params, x_star, t_star, lb, ub)

    # Relative L2 error
    error_u = jnp.linalg.norm(u_star - u_pred, 2) / np.linalg.norm(u_star, 2)
    print('Error u: %e' % (error_u))

    # Save loss histories
    np.save("ld_list.npy", np.array(ld_list), allow_pickle=True)
    np.save("lf_list.npy", np.array(lf_list), allow_pickle=True)

    # -----------------------------------------------------
    # Interp prediction back to mesh for plotting
    # -----------------------------------------------------
    U_pred = griddata(X_star, u_pred.flatten(), (X, T), method='cubic')

    # Pointwise absolute error
    Error = np.abs(Exact - U_pred)

    # -----------------------------------------------------
    # Plotting section
    # -----------------------------------------------------
    fig, ax = newfig(1.0, 1.1)
    ax.axis('off')

    # =====================================================
    # Row 0: Heatmap of predicted solution u(t,x)
    # =====================================================
    gs0 = gridspec.GridSpec(1, 2)
    gs0.update(top=1 - 0.06, bottom=1 - 1/3, left=0.15, right=0.85, wspace=0)
    ax = plt.subplot(gs0[:, :])

    h = ax.imshow(
        U_pred.T,
        interpolation='nearest',
        cmap='rainbow',
        extent=[t.min(), t.max(), x.min(), x.max()],
        origin='lower',
        aspect='auto'
    )

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(h, cax=cax)

    # Plot training data locations
    ax.plot(
        X_u_train[:, 1], X_u_train[:, 0],
        'kx',
        label='Data (%d points)' % (u_train.shape[0]),
        markersize=4,
        clip_on=False
    )

    # Draw white vertical lines showing where slices are taken
    line = np.linspace(x.min(), x.max(), 2)[:, None]
    ax.plot(t[25] * np.ones((2, 1)), line, 'w-', linewidth=1)
    ax.plot(t[50] * np.ones((2, 1)), line, 'w-', linewidth=1)
    ax.plot(t[75] * np.ones((2, 1)), line, 'w-', linewidth=1)

    ax.set_xlabel('$t$')
    ax.set_ylabel('$x$')
    ax.legend(frameon=False, loc='best')
    ax.set_title('$u(t,x)$', fontsize=10)

    # =====================================================
    # Row 1: Compare exact vs predicted slices
    # =====================================================
    gs1 = gridspec.GridSpec(1, 3)
    gs1.update(top=1 - 1/3, bottom=0, left=0.1, right=0.9, wspace=0.5)

    # Slice at t = 0.25
    ax = plt.subplot(gs1[0, 0])
    ax.plot(x, Exact[25, :], 'b-', linewidth=2, label='Exact')
    ax.plot(x, U_pred[25, :], 'r--', linewidth=2, label='Prediction')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$u(t,x)$')
    ax.set_title('$t = 0.25$', fontsize=10)
    ax.axis('square')
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])

    # Slice at t = 0.50
    ax = plt.subplot(gs1[0, 1])
    ax.plot(x, Exact[50, :], 'b-', linewidth=2, label='Exact')
    ax.plot(x, U_pred[50, :], 'r--', linewidth=2, label='Prediction')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$u(t,x)$')
    ax.axis('square')
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_title('$t = 0.50$', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.35), ncol=5, frameon=False)

    # Slice at t = 0.75
    ax = plt.subplot(gs1[0, 2])
    ax.plot(x, Exact[75, :], 'b-', linewidth=2, label='Exact')
    ax.plot(x, U_pred[75, :], 'r--', linewidth=2, label='Prediction')
    ax.set_xlabel('$x$')
    ax.set_ylabel('$u(t,x)$')
    ax.axis('square')
    ax.set_xlim([-1.1, 1.1])
    ax.set_ylim([-1.1, 1.1])
    ax.set_title('$t = 0.75$', fontsize=10)

    # Save figure
    savefig("Burgers")