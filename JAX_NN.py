# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 15:15:37 2026

@author: alexm
"""

# ============================================================
# JAX: Building and Training a Neural Network From Scratch
# ============================================================
#
# This example demonstrates:
#   - Manual parameter initialization
#   - Feedforward neural network implementation
#   - Vectorization with vmap
#   - Automatic differentiation
#   - JIT compilation
#   - Functional parameter updates
#
# The network learns to approximate:
#       f(x) = x^2
#
# IMPORTANT:
#   Everything is written in pure functional style.
#   No mutation. No classes. Just functions + PyTrees.


from jax import random, vmap, value_and_grad, jit
from jax.nn import tanh
from jax import numpy as jnp


# ============================================================
# Parameter Initialization
# ============================================================

def get_random_layer_params(m, n, random_key, scale=0.01):
    """
    Initialize weights and biases for one layer.

    m → input dimension
    n → output dimension
    """
    w_key, b_key = random.split(random_key)

    # Xavier-like scaling
    weights = 1 / jnp.sqrt(m + n) * random.normal(w_key, (n, m))
    biases = jnp.zeros((n,))

    return weights, biases


def get_init_network_params(sizes, ran_key):
    """
    sizes: list of layer sizes, e.g. [1, 32, 32, 1]
    Returns:
        List of (weights, biases) tuples.
    """
    keys = random.split(ran_key, len(sizes))

    return [
        get_random_layer_params(m, n, k)
        for m, n, k in zip(sizes[:-1], sizes[1:], keys)
    ]


# ============================================================
# Forward Pass
# ============================================================

def feedforward_prediction(params, x):
    """
    Perform forward pass for a single input x.
    """

    # Hidden layers
    for w, b in params[:-1]:
        outputs = jnp.dot(w, x) + b
        x = tanh(outputs)

    # Final layer (no activation)
    w_final, b_final = params[-1]
    final_outputs = jnp.dot(w_final, x) + b_final

    return final_outputs


# Vectorize prediction across batch dimension
# in_axes=(None, 0):
#   params → not batched
#   x      → batched over axis 0
batched_prediction = vmap(feedforward_prediction, in_axes=(None, 0))


# ============================================================
# Loss Function
# ============================================================

@jit
def mse_loss(params, x, y):
    """
    Mean Squared Error loss.
    """
    preds = batched_prediction(params, x)
    diff = preds - y
    return jnp.sum(diff * diff) / preds.shape[0]    #averaged error loss


# ============================================================
# Parameter Update Step
# ============================================================

@jit
def update(params, x, y, learning_rate):
    """
    Perform one gradient descent update step.
    """

    # value_and_grad returns:
    #   (loss_value, gradients)
    loss_value, grads = value_and_grad(mse_loss)(params, x, y)

    # Functional parameter update (no mutation!)
    new_params = [
        (w - learning_rate * dw, b - learning_rate * db)
        for (w, b), (dw, db) in zip(params, grads)
    ]

    return new_params, loss_value


# ============================================================
# Training Setup
# ============================================================

def f(x):
    return x**2 + 3*x


SEED = 1234
key = random.PRNGKey(SEED)

Niter = 300000
lr = 1e-2

num_features = 1
num_target = 1
num_batches = 1000

# Network architecture: 1 → 32 → 32 → 1
layers = [1] + [32]*2 + [1]

ran_key, func_key = random.split(key)
params = get_init_network_params(layers, ran_key)


# ============================================================
# Training Data
# ============================================================

x_train = jnp.linspace(-1, 1, num_batches)
x_train = x_train.reshape((num_batches, num_features))
y_train = f(x_train)


# ============================================================
# Training Loop
# ============================================================

for it in range(Niter):
    params, loss = update(params, x_train, y_train, lr)

    # Printing every iteration is slow; better to print periodically
    if it % 1000 == 0:
        print(f"Iteration {it}, Loss = {loss}")


# ============================================================
# Evaluation
# ============================================================

import matplotlib.pyplot as plt

x_pred = jnp.linspace(-1, 1, 10000)
x_pred = x_pred.reshape((10000, num_features))

y_pred = batched_prediction(params, x_pred)
y_true = f(x_pred)
plt.plot(x_pred, y_true,"-b", label="Actual")
plt.plot(x_pred, y_pred, "--r", label="Predicted")
plt.legend()
plt.show()