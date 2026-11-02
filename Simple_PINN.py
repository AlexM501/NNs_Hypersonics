# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 15:17:24 2026

@author: alexm
"""

import jax.numpy as jnp
from jax import grad, jit, vmap
from jax import random
from jax.nn import tanh, relu
import numpy as np
import optax
from tqdm import trange
import matplotlib.pyplot as plt
import matplotlib
from typing import NamedTuple
from functools import partial

#ODE to be learned is damped harmonic oscillator

# X" + 2zX' + X = 0 with X(T=0) = 1    and 0 < z < 1

#Capital letter stands for non-dimensional variable

Y0 = 1  #X(0) = 1
T1 = 10
zeta = 0.2
Nx = 200
split = 0.2

def ODE(T,zeta):
    
    omega_d = jnp.sqrt(1 - zeta**2)
    R = jnp.sqrt(1+ (zeta**2)/(1-zeta**2))
    phi = jnp.arctan2(zeta, omega_d)
    
    return R*jnp.exp(-zeta*T)*jnp.cos(omega_d*T - phi)

key = random.key(1234)  # Random key with seed 1234
key_val, key_test = random.split(key, 2)


# %%

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_train: list
    loss_val: list

def minmax_scaler(x):
    
    return (2*(x-jnp.min(x))) / (jnp.max(x) - jnp.min(x)) - 1, jnp.min(x), jnp.max(x)

def undo_minmax_scaler(X, lb, ub):
    
    return (X+1)*(ub-lb)/2  + lb

def norm_scaler(x):
    
    return ((x - jnp.mean(x)) / jnp.std(x)), jnp.mean(x), jnp.std(x)
    
def undo_norm_scaler(X, mean, std):   

    return X*std + mean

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
def net_u(params, x):
    """
    Predict the solution for one point.
    """ 
    return predict(params, jnp.reshape(x, (1,))).reshape(())


# ---------------------------------------------------------
# Calculate data loss
# ---------------------------------------------------------

@jit
def loss_data(params, x, y):
    """
    Compute mean squared error between prediction and known data.
    """
    
    y_pred = vmap(net_u, in_axes=(None, 0))(params,x)
    
    # Mean squared error
    loss = jnp.mean((y_pred - y) ** 2)
    return loss

@jit
    
def loss_BC(params):
    u0  = net_u(params, 0.0)                          # X = 0 is T = 0
    du0 = grad(net_u, argnums=1)(params, 0.0) * S
    return (u0 - Y0) ** 2 + du0 ** 2

# ---------------------------------------------------------
# Physics loss: enforce eq.
# ---------------------------------------------------------

S = 1.0 #/ T1 

@jit
def loss_p(params, X):
    """
    Residual of u_TT + 2*zeta*u_T + u = 0, with derivatives converted from X to T
    """
    X = X.flatten()
    u_x = grad(net_u, argnums=1)
    u_xx = grad(u_x, argnums=1)

    y    = vmap(net_u, in_axes=(None, 0))(params, X)
    y_x  = vmap(u_x,   in_axes=(None, 0))(params, X)
    y_xx = vmap(u_xx,  in_axes=(None, 0))(params, X)

    res = S**2 * y_xx + 2*zeta*S * y_x + y
    return jnp.mean(res ** 2)
# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_y(params, X):
    """
    Predict u(x,t) for a full set of test points.
    """
    y_pred = vmap(net_u, (None, 0))(params, X)
    
    return y_pred

def loss_fn(params, X, Y, weights):
    return (loss_data(params, X, Y) * weights[0]
          + loss_p(params, X)       * weights[1]
          + loss_BC(params)         * weights[2])

# ---------------------------------------------------------
# One optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step(istep, opt_state, params, x, y, optimizer, weights):
    """
    Perform one optimization step using Optax Adam.
    """

    # Gradient of total loss with respect to parameters
    g = grad(loss_fn, argnums=0)(params, x, y, weights)


    # Compute parameter updates and new optimizer state
    updates, opt_state = optimizer.update(g, opt_state, params)

    # Apply updates to parameters
    params = optax.apply_updates(params, updates)

    return params, opt_state

def post_process(out, X_test, Y_test):
    
    Y_pred = predict_y(out.params, X_test)
    
    error_u = jnp.linalg.norm(Y_test - Y_pred, 2) / np.linalg.norm(Y_test, 2)
    
    print('Error y: %e' % (error_u))
    
    epochs = range(len(out.loss_train))
    
    plt.figure(1)
    plt.plot(epochs, out.loss_train)
    plt.plot(epochs, out.loss_val)
    plt.title('Model performance during training') 
    plt.ylabel('MSE Loss') 
    plt.yscale('log')
    plt.xlabel('Epoch') 
    plt.legend(['Train_loss','Test_loss'], loc='lower right') 
    plt.show()
    
    
    # Save loss histories
    
def train(X_train, Y_train, X_test, Y_test, optimizer, nIter, weights,state=None):
    
    
  if state is None:
        # Fresh start
        params = init_network_params(layers, random.PRNGKey(1234))
        opt_state = optimizer.init(params)
        start_epoch = 0
        loss_train, loss_val = [], []
  else:
        # Continue from a previous run
        params, opt_state, start_epoch, loss_train, loss_val = state

  # Progress bar counts from where the previous run stopped
  pbar = trange(start_epoch, start_epoch + nIter)

  for it in pbar:
      params, opt_state = step(it, opt_state, params, X_train, Y_train, optimizer, weights)

      loss_tr = loss_fn(params, X_train, Y_train, weights)
      loss_te = loss_fn(params, X_test, Y_test, weights)

      pbar.set_postfix({'Loss (train)': loss_tr, 'Loss (val)': loss_te})
      loss_train.append(loss_tr)
      loss_val.append(loss_te)

  return TrainOutput(params, opt_state, start_epoch + nIter, loss_train, loss_val)

# %%
# ---------------------------------------------------------
# Main training script
# ---------------------------------------------------------
if __name__ == "__main__":
    
    x_train = jnp.linspace(0, T1, Nx).reshape(-1, 1)   #Take a sample of the function at regular intervals
    X_train = x_train
    
    X_test = jnp.sort(random.uniform(key_test,shape=(int(Nx*split),),minval=0,maxval=T1).reshape(-1, 1), axis=None)
    
    
    
    Y_train = ODE(x_train, zeta).flatten()  #Generate training data
    Y_test  = ODE(X_test, zeta).flatten()    #Correct output for test data

    layers = [1,32,32,32,1]
    

    

    out = train(X_train, Y_train, X_test, Y_test, optimizer = optax.adam(learning_rate=5e-4), 
        nIter=10000, weights = [0.0,1,1], state=None) 
    
    #weights (data, physics, BCs)
    #Replace state to out (state=out) for continued training

    post_process(out, X_test, Y_test)
    
    X_val = jnp.linspace(0.01, 10, Nx).reshape(-1, 1)
    Y_val = predict_y(out.params, X_val)
    
 
    plt.figure(2)
    plt.plot(x_train, Y_train, "-r")
    plt.plot(X_val, Y_val, "kx", markersize="1")
    plt.title('Function Accuracy') 
    plt.ylabel('Y') 
    plt.xlabel('X') 
    plt.legend(['Original Func','ML'], loc='lower left') 
    plt.show()

    
    T2 = T1 + 10
    x_ext = jnp.linspace(0, T2, Nx).reshape(-1, 1)
    
    plt.figure(3)
    plt.title("Extrapolation")
    plt.plot(x_ext, ODE(x_ext, zeta), "-r")
    plt.plot(x_ext, predict_y(out.params, x_ext), "kx", markersize="1")
    plt.title('Function Accuracy') 
    plt.ylabel('Y') 
    plt.xlabel('X') 
    plt.legend(['Original Func','ML'], loc='lower left') 
    plt.show()