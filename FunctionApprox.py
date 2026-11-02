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
from typing import NamedTuple
from functools import partial

#Function to be learned is sin(x) + e^x

zeta = 0.1

def func(x):
    
     
    omega_d = jnp.sqrt(1 - zeta**2)
    R = jnp.sqrt(1+ (zeta**2)/(1-zeta**2))
    phi = jnp.arctan2(zeta, omega_d)
     
    return R*jnp.exp(-zeta*x)*jnp.cos(omega_d*x - phi)

Nx = 200
split = 0.2

lb, ub = -2*jnp.pi, 2*jnp.pi

x_train = jnp.linspace(lb, ub, Nx).reshape(-1, 1)
y_train = func(x_train)

key = random.key(1234)  # Random key with seed 1234

key_val, key_test = random.split(key, 2)

x_test = random.uniform(key_test,shape=(int(Nx*split),),minval=lb,maxval=ub).reshape(-1, 1)
y_test = func(x_test)

X_val = jnp.linspace(-1+0.001, 1-0.001, Nx).reshape(-1, 1)

layers = [1,80,60,30,1]


# %%

class TrainOutput(NamedTuple):
    params: list
    opt_state: object
    epoch: int
    loss_train: list
    loss_val: list

def minmax_scaler(x, lb, ub):
    
    return (2*(x-lb)) / (ub - lb) - 1

def undo_minmax_scaler(X, lb, ub):
    
    return (X+1)*(ub-lb)/2  + lb

def norm_scaler(x, lb, ub):
    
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
        X : input data
        lb : lower bound of domain
        ub : upper bound of domain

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
    Predict the solution u(x,t) for one point.
    """
    x_con = x     
    y_pred = predict(params, x_con)
    return y_pred

# ---------------------------------------------------------
# Calculate data loss
# ---------------------------------------------------------

@jit
def loss_data(params, x, y):
    """
    Compute mean squared error between prediction and known data.
    """
    
    y_pred = net_u(params,x)
    
    # Mean squared error
    loss = jnp.mean((y_pred - y) ** 2)
    return loss


# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_y(params, x):
    """
    Predict u(x,t) for a full set of test points.
    """
    y_pred = vmap(net_u, (None, 0))(
        params, x)
    
    return y_pred

# ---------------------------------------------------------
# One optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step(istep, opt_state, params, x, y, optimizer):
    """
    Perform one optimization step using Optax Adam.
    """

    # Gradient of total loss with respect to parameters
    g = grad(loss_data, argnums=0)(params, x, y)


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
    
def train(X_train, Y_train, X_test, Y_test, optimizer, nIter, state=None):
    
    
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
      params, opt_state = step(it, opt_state, params, X_train, Y_train, optimizer)

      loss_tr = loss_data(params, X_train, Y_train)
      loss_te = loss_data(params, X_test, Y_test)

      pbar.set_postfix({'Loss (train)': loss_tr, 'Loss (val)': loss_te})
      loss_train.append(loss_tr)
      loss_val.append(loss_te)

  return TrainOutput(params, opt_state, start_epoch + nIter, loss_train, loss_val)

# %%
# ---------------------------------------------------------
# Main training script
# ---------------------------------------------------------
if __name__ == "__main__":
    
    X_train = minmax_scaler(x_train, lb, ub)
    X_test =  minmax_scaler(x_test, lb, ub)
    
    Y_train = minmax_scaler(y_train, -1, 1)
    Y_test =  minmax_scaler(y_test, -1, 1)


    
    out = train(X_train, Y_train, X_test, Y_test, optimizer = optax.adam(learning_rate=5e-4), nIter=1000, state=None) 
    #Replace state to out (state=out) for continued training

    post_process(out, X_test, Y_test)
    
 
    plt.figure(2)
    plt.plot(x_train, y_train, "-r")
    plt.plot(undo_minmax_scaler(X_val, lb, ub), predict_y(out.params, X_val), "kx", markersize="1")
    plt.title('Function Accuracy') 
    plt.ylabel('Y') 
    plt.xlabel('X') 
    plt.legend(['Original Func','ML'], loc='lower left') 
    plt.show()
