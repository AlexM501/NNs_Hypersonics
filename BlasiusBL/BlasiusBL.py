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

import jax.numpy as jnp
from jax import grad, jit, vmap, jacrev, random
from jax.nn import tanh, relu
import numpy as np
import optax
from tqdm import trange
import matplotlib.pyplot as plt
from typing import NamedTuple
from functools import partial
from pydoe import lhs
from matplotlib.lines import Line2D


#PDE to be learned is blasisus boundary layer eq. with no pressure gradient (dp/dx, dp/dy = 0)

# u_x + v_y = 0   mass continuity
# u*u_x + v*u_y = 1/Re * u_yy   momentum

# Boundary conditions  (in scaled variables)
# u(x=0, y)   = 1 #fresstream
# u(x, y=0)   = 0 #no slip
# u(x, y=inf) = 1 #freestream
# v(x, y=0)   = 0 #no pen


Re = 1000

Nx = 200
Ny = 100
split = 0.2


key = random.key(1234)  # Random key with seed 1234
key_val, key_test = random.split(key, 2)


# %%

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
    Predict the solution u(x,t) for one point.
    """
    x_con = jnp.array([x, y])     # combine x and t into one input vector
    y_pred = predict(params, x_con)
    return y_pred

# ---------------------------------------------------------
# Helper functions for gradient
# ---------------------------------------------------------

# scalar u(x, y) at a single point
def u_fn(params, x, y):
    return net_u(params, x, y)[0]

# scalar v(x, y) at a single point
def v_fn(params, x, y):
    return net_u(params, x, y)[1]

# ---------------------------------------------------------
# Calculate data loss (BCs and ICs)
# ---------------------------------------------------------


@jit
def loss_d(params, x, y, u_train):
    
    # Apply net_u to all (x,y) points using vectorization
    u_pred = vmap(net_u, (None, 0, 0))(params, x, y)

    # Mean squared error
    loss = jnp.mean((u_pred - u_train) ** 2)
    return loss

# ---------------------------------------------------------
# Physics loss: enforce eq.
# ---------------------------------------------------------

@jit
def loss_f(params, x_f, y_f):
    """
    Residual of u*u_x + v*u_y - 1/Re * u_yy   and u_x + v_y 
    """
    
    # Predict u at collocation points
    u_vec = vmap(net_u, (None, 0, 0))(params, x_f, y_f)
    u = u_vec[:,0]
    v = u_vec[:,1]
    
    #gradient functions
    
    u_xf = grad(u_fn,argnums=1)
    u_yf = grad(u_fn,argnums=2)
    
    v_yf = grad(v_fn,argnums=2)
    u_yyf = grad(u_yf, argnums=2)
    
    u_x = vmap(u_xf, in_axes=(None, 0, 0))(params, x_f, y_f)
    u_y = vmap(u_yf, in_axes=(None, 0, 0))(params, x_f, y_f)
    v_y = vmap(v_yf, in_axes=(None, 0, 0))(params, x_f, y_f)
    
    u_yy = vmap(u_yyf, in_axes=(None, 0, 0))(params, x_f, y_f)

    res1 = u.flatten() * u_x + v.flatten()*u_y - (1/Re)*(u_yy)
    res2 = u_x + v_y                                                   
                                                         
    return jnp.mean( (res1 ** 2) + (res2 **2))


# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_y(params, x, y):
    """
    Predict u(x,t) for a full set of test points.
    """
    y_pred = vmap(net_u, (None, 0, 0))(params, x, y)
    
    return y_pred

def loss_fn(params,x_d, y_d, x_f, y_f, u_d):
    return loss_d(params, x_d, y_d, u_d) + loss_f(params, x_f, y_f)      

# ---------------------------------------------------------
# One optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step(istep, opt_state, params, x_d, y_d, x_f, y_f, u_d, optimizer):
    """
    Perform one optimization step using Optax Adam.
    """

    # Gradient of total loss with respect to parameters
    g = grad(loss_fn, argnums=0)(params, x_d, y_d, x_f, y_f, u_d)


    # Compute parameter updates and new optimizer state
    updates, opt_state = optimizer.update(g, opt_state, params)

    # Apply updates to parameters
    params = optax.apply_updates(params, updates)

    return params, opt_state
    
def train(x_d, y_d, x_f, y_f, u_train, optimizer, nIter=10000, state=None):
    
    
  if state is None:
        # Fresh start
        params = init_network_params(layers, random.PRNGKey(1234))
        opt_state = optimizer.init(params)
        start_epoch = 0
        loss_data, loss_physics = [], []
  else:
        # Continue from a previous run
        params, opt_state, start_epoch, loss_data, loss_physics = state

  # Progress bar counts from where the previous run stopped
  pbar = trange(start_epoch, start_epoch + nIter)

  for it in pbar:
      params, opt_state = step(it, opt_state, params, x_d, y_d, x_f, y_f, u_train, optimizer)

      lp = loss_f(params, x_f, y_f)
      ld = loss_d(params, x_d, y_d, u_train)

      pbar.set_postfix({'Loss (physics)': lp, 'Loss (data)': ld})
      loss_physics.append(lp)
      loss_data.append(ld)

  return TrainOutput(params, opt_state, start_epoch + nIter, loss_data, loss_physics)

def post_process(out, x_star, y_star, u_star, X, Y, plotcols=True):
    
    u_pred = predict_y(out.params, x_star, y_star)
    
    print(type(u_star), u_star.shape)
    print(type(u_pred), u_pred.shape)
        
    err_u = jnp.linalg.norm(u_star[:, 0] - u_pred[:, 0]) / jnp.linalg.norm(u_star[:, 0])
    err_v = jnp.linalg.norm(u_star[:, 1] - u_pred[:, 1]) / jnp.linalg.norm(u_star[:, 1])
    
    rel_err = jnp.linalg.norm(u_star - u_pred, axis=0) / jnp.linalg.norm(u_star, axis=0)   
    
    print('Error u: %e' % (err_u))
    print('Error v: %e' % (err_v)) 
     
    epochs = range(len(out.loss_f))
    
    u_ = u_star[:, 0].reshape(X.shape)
    v_ = u_star[:, 1].reshape(X.shape)
    
    u_pred_grid = u_pred[:, 0].reshape(X.shape)
    v_pred_grid = u_pred[:, 1].reshape(X.shape)
    
    plt.figure(1)
    plt.plot(epochs, out.loss_d)
    plt.plot(epochs, out.loss_f)
    plt.title('Model performance during training') 
    plt.ylabel('MSE Loss') 
    plt.yscale('log')
    plt.xlabel('Epoch') 
    plt.legend(['Data_loss','Physics_loss',], loc='lower right') 
    plt.show()
    
    plt.figure(2)
    plt.title('Predicted u')
    cf = plt.contourf(X, Y, u_pred_grid, cmap='inferno', levels=np.linspace(0, 1, 101))
    plt.colorbar(cf, label="u")              # attach to the filled plot explicitly
    
    cs_n = plt.contour(X, Y, u_pred_grid, levels=[0.99], colors="black", linewidths=1, linestyles="--",label='Numerical δ(99)')
    cs_99 = plt.plot(X, 5 * np.sqrt(X / Re), "r-", lw=1, label="Blasius δ = 5√(x/Re)")

    legend_lines = [
        Line2D([0], [0], color="black", lw=1, linestyle="--",
               label="Numerical δ(99)"),
        Line2D([0], [0], color="red", lw=1, linestyle="-",
               label="Blasius δ = 5√(x/Re)")
    ]

    plt.legend(handles=legend_lines)
    plt.show()
    plt.ylabel('Y') 
    plt.xlabel('X') 
    
    if plotcols==True:
        
        plt.plot(X_f_train[:,0],X_f_train[:,1],"kx", lw=1)
    
    slices = np.linspace(0, 1, 5)    
        
    dx = 0.0002
    
    plt.figure(3)
    for i, x in enumerate(slices):
        
        plt.subplot(1,5,i+1)
        plt.title(f'x = {x}')
        plt.xlabel('u')
        plt.ylabel('y')
        plt.plot(u_pred_grid[ int(x/dx)], y,label="ML Pred")   #hard coded since dx is known
        plt.plot(u_[ int(x/dx)], y,label='Exact')   #hard coded since dx is known
    plt.legend(['ML Pred', 'Exact']) 
        
    
    # Save loss histories

# %%
# ---------------------------------------------------------
# Main training script
# ---------------------------------------------------------
if __name__ == "__main__":
    
    # Number of training points from data
    N_u = 200
    
    #since Nx > Ny need to artificially bias sampling towards freestream IC
    
    b_split = 0.2  #Max = Ny/N_u  Ny = 41

    # Number of collocation points for PDE residual
    N_f = 1000
    
    
    u_data = np.loadtxt("sol_u.csv", delimiter=",")
    v_data = np.loadtxt("sol_v.csv", delimiter=",")
    
    #Domain of solution is [1,0.2]
    
    x = np.linspace(0,1, u_data.shape[0])
    y = np.linspace(0,0.2, u_data.shape[1])
    
    # Create meshgrid for full domain
    X, Y = np.meshgrid(x, y, indexing='ij')   
    
    # Flatten coordinates into test points
    X_star = np.hstack((X.flatten()[:,None], Y.flatten()[:,None]))
    u_star = np.stack((u_data.flatten(), v_data.flatten()), axis=1)
    
    # -----------------------------------------------------
    # Initial condition: x=0, u = 1, v = 0
    # -----------------------------------------------------
    
    xx1 = np.hstack((X[0:1, :].T, Y[0:1, :].T))
    uu1 = np.hstack((u_data[0:1,:].T, v_data[0:1, :].T))
    
    # -----------------------------------------------------
    # Boundary Condition: y=0, u = 0, v = 0
    # -----------------------------------------------------
    
    xx2 = np.hstack((X[:, 0:1], Y[:, 0:1]))
    uu2 = np.hstack((u_data[:,0:1], v_data[:, 0:1]))
    
    idx1 = np.random.choice(xx1.shape[0], int(N_u*b_split), replace=False)
    idx2 = np.random.choice(xx2.shape[0], int(N_u*(1-b_split)), replace=False)
    
    xx1 = xx1[idx1, :]
    xx2 = xx2[idx2, :]
    
    # Stack all known points together
    X_u_train = np.vstack([xx1, xx2])
    
    uu1 = uu1[idx1, :]
    uu2 = uu2[idx2, :]
    
    # Stack all exact values for known points
    u_train = np.vstack([uu1, uu2])
    
    # Generate collocation points using Latin Hypercube Sampling
    lb = np.array([0.0, 0.0])    # lower bounds  [x_min, y_min]
    ub = np.array([1.0, 0.2])    # upper bounds  [x_max, y_max]
    
    s = lhs(2, samples=N_f)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((N_f,2), dtype='float32')
    
    p = 1  #power factor
    
    X_f_train[:,0] = s[:, 0]
    X_f_train[:,1] = (s[:, 1]**p)*0.2 

    
    # Add known data points into collocation set
    X_f_train = np.vstack((X_f_train, X_u_train))

    # Randomly select N_u training points from known data
    idx = np.random.choice(X_u_train.shape[0], N_u, replace=False)
    X_u_train = X_u_train[idx, :]
    u_train = u_train[idx, :]
    
    # Separate x and y for data points
    x_d = X_u_train[:, 0]
    y_d = X_u_train[:, 1]

    # Separate x and y for collocation points
    x_f = X_f_train[:, 0]
    y_f = X_f_train[:, 1]

    # Separate x and y for full test grid
    x_star = X_star[:, 0]
    y_star = X_star[:, 1]
    

    #initialise network shape
    layers = [2,32,32,32,32,32,32,2]
    
    adam = optax.adam(learning_rate=5e-4)

    out = train(x_d, y_d, x_f, y_f, u_train, optimizer = optax.adam(learning_rate=1e-4), 
        nIter=2000, state=None) 
    
    #Replace state to out (state=out) for continued training
    
    # %%

    post_process(out, x_star, y_star, u_star, X, Y, plotcols=True)
    