# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 09:19:36 2026

@author: alexm
"""

import numpy as np
import jax.numpy as jnp
from jax import jit
import timeit

# ------------------------------------------------------------
# Define a function using elementwise operations
# ------------------------------------------------------------
# This is NOT matrix multiplication.
# For arrays, `x * x` is elementwise multiplication.
#
# Computes:
# f(x) = x + x^2 + x^3 + x^4   (elementwise powers)
def fn(x):
    return x + x*x + x*x*x + x*x*x*x


# ============================================================
# 1) NumPy Evaluation (Eager)
# ============================================================

# Create a large NumPy array on CPU
# .astype('float32') keeps memory usage lower than float64
x_np = np.random.randn(10000, 10000).astype(np.float32)

# %timeit:
# -n5: run 5 loops per "repeat"
# -r5: repeat the timing 5 times and report summary stats
#
# NumPy executes immediately (eager), so no special sync is needed.
%timeit -n5 -r5 fn(x_np)


# ============================================================
# 2) JAX Evaluation (JIT-compiled)
# ============================================================

# IMPORTANT:
# JAX has two phases when you call a jitted function:
#   (A) Trace/Compile (first call for a new shape/dtype)
#   (B) Execute (subsequent calls are fast)
#
# To fairly benchmark execution speed, it’s common to "warm up" once
# before timing, so you don't include compilation time.

# Create a new NumPy array (still on CPU) and convert it to a JAX array
x_np2 = np.random.randn(10000, 10000).astype(np.float32)
x_jax = jnp.array(x_np2)

# jit(fn) returns a compiled version of fn (XLA compilation)
jax_fn = jit(fn)

# ---- Warm-up call (compiles for this input shape/dtype) ----
# block_until_ready() is critical for timing:
# JAX dispatches work asynchronously (especially on GPU/TPU),
# so without blocking, you often measure only the dispatch overhead.
_ = jax_fn(x_jax).block_until_ready()

# Time the compiled execution:
# We keep .block_until_ready() inside timing to measure real compute time.
%timeit -n5 -r5 jax_fn(x_jax).block_until_ready()



# ============================================================
# JAX: Automatic Differentiation of a Scalar Function
# ============================================================
#
# Goal:
#   Define a scalar function:
#       f(x) = |x^3|
#   and compute its derivative using JAX automatic differentiation.
#
# JAX key idea:
#   grad(f) returns a new function that computes df/dx.
#   JAX uses reverse-mode automatic differentiation.

import jax.numpy as jnp
from jax import grad


# ------------------------------------------------------------
# Define scalar function: f(x) = |x^3|
# ------------------------------------------------------------
#
# Instead of using jnp.abs(x**3),
# we implement it manually using Python control flow.
#
# IMPORTANT:
# - This works because grad() traces operations.
# - However, pure Python control flow may break under jit().
# - For JIT-compatible code, use jnp.where() instead.

def abs_cube(x):
    r = 1.0  # accumulator

    if x < 0.0:
        # compute x^3 manually
        for i in range(3):
            r *= x
        r = -r   # enforce absolute value behavior
    else:
        for i in range(3):
            r *= x

    return r


# ------------------------------------------------------------
# Automatic Differentiation
# ------------------------------------------------------------

# grad(abs_cube) returns a new function that computes df/dx
grad_fn = grad(abs_cube)

grad2_fn = grad(grad_fn)


# ------------------------------------------------------------
# Evaluate Function and Derivative
# ------------------------------------------------------------

# For x > 0:
#   f(x) = x^3
#   f'(x) = 3x^2

print(f"x = 8.0   f(x) = {abs_cube(8.0)}   f'(x) = 3x^2 = {grad_fn(8.0)}   f''(x) = 6x = {grad2_fn(8.0)}")

# For x < 0:
#   f(x) = -x^3  (since |x^3| = -(x^3) when x<0)
#   f'(x) = -3x^2

print(f"x = -6.0  f(x) = {abs_cube(-6.0)}  f'(x) = -3x^2 = {grad_fn(-6.0)}   f''(x) = -6x = {grad2_fn(-6.0)}")



# ============================================================
# JAX: Jacobian of a Vector-Valued Function
# ============================================================
#
# Goal:
#   Define a vector-valued function:
#
#       f(v) = [ x^3 ,
#                y*z ]
#
#   where v = [x, y, z]
#
#   Then compute its Jacobian matrix using JAX.
#
# JAX provides:
#   - jacfwd  : Forward-mode Jacobian
#   - jacrev  : Reverse-mode Jacobian
#
# For small input dimension, jacfwd is usually efficient.

import jax
import jax.numpy as jnp
from jax import jacfwd


# ------------------------------------------------------------
# Define Vector-Valued Function
# ------------------------------------------------------------
#
# Input:
#   v = [x, y, z]
#
# Output:
#   [ x^3 ,
#     y*z ]
#
# So this is:
#   R^3 → R^2

def vec_fn(v):
    x = v[0]
    y = v[1]
    z = v[2]
    
    return jnp.array([
        x**3,    # First output component
        y * z    # Second output component
    ])


# ------------------------------------------------------------
# Jacobian Matrix (Analytical Expectation)
# ------------------------------------------------------------
#
# f1 = x^3
# f2 = y*z
#
# Partial derivatives:
#
# ∂f1/∂x = 3x^2
# ∂f1/∂y = 0
# ∂f1/∂z = 0
#
# ∂f2/∂x = 0
# ∂f2/∂y = z
# ∂f2/∂z = y
#
# So Jacobian J should be:
#
# [ 3x^2   0    0 ]
# [  0     z    y ]
#
# Shape: (2, 3)


# ------------------------------------------------------------
# Compute Jacobian Using Forward-Mode AD
# ------------------------------------------------------------

f = jacfwd(vec_fn)

# Example input
v = jnp.array([4., 5., 9.])

# Evaluate Jacobian
J = f(v)

print("Jacobian:\n", J)


# ============================================================
# JAX: Hessian Computation + JIT Compilation
# ============================================================
#
# Goal:
#   Compute the Hessian of a scalar-valued function
#   using JAX automatic differentiation.
#
# Function:
#   f(x) = sum(x^2)
#
# Mathematical expectation:
#   If x ∈ R^n,
#   f(x) = Σ x_i^2
#
#   Gradient:
#       ∇f(x) = 2x
#
#   Hessian:
#       H = 2I   (2 times the identity matrix)
#
# JAX provides:
#   - grad      → first derivative
#   - jacrev    → Jacobian (reverse-mode)
#   - jacfwd    → Jacobian (forward-mode)
#   - hessian   → convenience wrapper (internally nested AD)
#
# Here we manually compute Hessian via:
#   jacrev(jacrev(f))

import jax.numpy as jnp
import numpy as np
from jax import jacrev, jit


# ------------------------------------------------------------
# Define Scalar-Valued Function
# ------------------------------------------------------------
#
# Input:
#   x ∈ R^(n×1)
#
# Output:
#   scalar
#
# IMPORTANT:
# grad / Hessian require scalar output.
# jnp.sum ensures function returns a scalar.

def jax_hess(x):
    return jnp.sum(jnp.square(x))


# ------------------------------------------------------------
# Compute Hessian using nested reverse-mode AD
# ------------------------------------------------------------
#
# First jacrev:
#   computes gradient (since output is scalar)
#
# Second jacrev:
#   computes Jacobian of gradient → Hessian matrix
#
# jit():
#   compiles the entire Hessian computation using XLA
#   for efficient repeated execution

jit_jax_fn = jit(jacrev(grad(jax_hess)))


# ------------------------------------------------------------
# Create Input
# ------------------------------------------------------------

# Generate random NumPy data
x_np = np.random.rand(1000, 1)

# Convert to JAX array
x = jnp.array(x_np)

import torch
def torch_hess(x):
    return torch.sum(torch.mul(x,x))
  
x = torch.randn((1000,))
%timeit -n 10 -r 5 torch.autograd.functional.hessian(torch_hess, x, vectorize=False)
%timeit -n 100 -r 10 torch.autograd.functional.hessian(torch_hess, x, vectorize=True)


# ------------------------------------------------------------
# Benchmark Execution Time
# ------------------------------------------------------------
#
# IMPORTANT:
# JAX executes asynchronously.
# .block_until_ready() ensures actual computation
# finishes before timing stops.

%timeit jit_jax_fn(x).block_until_ready()


#============================================================
# Benchmarking: Full Jacobian @ v  vs  Direct JVP
# ============================================================
#
# Goal:
#   Compare two ways of computing:
#
#       J @ v
#
#   where:
#       J = Jacobian of f
#       v = tangent vector
#
# Method 1 (SLOW):
#   1) Compute full Jacobian using jacfwd
#   2) Multiply by vector v
#
# Method 2 (FAST):
#   Directly compute JVP using jax.jvp
#
# This demonstrates why we rarely build full Jacobians in practice.

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Define Vector-Valued Function
# ------------------------------------------------------------
#
# f : R^n → R^n
#
# f_i(x) = x_i^2
#          - x_{i+1}^3
#          - x_{i-1}^3
#
# jnp.roll shifts elements cyclically.
#
# This creates a banded/sparse Jacobian.

def f(x):
    u = x**2 - jnp.roll(x, -1)**3 - jnp.roll(x, 1)**3
    return u


# ------------------------------------------------------------
# Generate Random Inputs
# ------------------------------------------------------------

# Input dimension = 100
eval_points = jax.random.normal(jax.random.PRNGKey(100), (100,))
tangents = jax.random.normal(jax.random.PRNGKey(20), (100,))

print(f"eval_points shape = {eval_points.shape}")
print(f"f(eval_points) shape = {f(eval_points).shape}")


# ------------------------------------------------------------
# Compute Full Jacobian
# ------------------------------------------------------------

# Shape will be (100, 100)
full_jac = jax.jacfwd(f)(eval_points)

# Visualize sparsity pattern
# plt.spy shows non-zero structure of matrix
plt.figure(figsize=(6,6))
plt.spy(full_jac)
plt.title("Jacobian Sparsity Pattern")
plt.show()


# ------------------------------------------------------------
# Method 1: Slow JVP via Full Jacobian
# ------------------------------------------------------------
#
# Steps:
#   1) Compute full Jacobian
#   2) Multiply by tangent vector
#
# This wastes computation if we only need J @ v.

@jax.jit
def slow_jvp(eval_points, tangents):
    J = jax.jacfwd(f)(eval_points)   # Full 100x100 Jacobian
    jvp_slow = J @ tangents         # Matrix-vector multiplication
    return jvp_slow


# ------------------------------------------------------------
# Method 2: Fast Direct JVP
# ------------------------------------------------------------
#
# jax.jvp returns:
#   (f(x), J @ v)
#
# It computes directional derivative directly,
# without ever forming the full Jacobian.

@jax.jit
def fast_jvp(eval_points, tangents):
    _, jvp_fast = jax.jvp(f, (eval_points,), (tangents,))
    return jvp_fast


# ------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------
#
# JAX is asynchronous, but @jit ensures compilation first.
# %timeit measures execution time.
#
# Expectation:
#   fast_jvp  <<  slow_jvp

%timeit slow_jvp(eval_points, tangents)
%timeit fast_jvp(eval_points, tangents)

# ============================================================
# JAX: Vector-Jacobian Product (VJP) via Reverse-Mode AD
# ============================================================
#
# Goal:
#   Given f : R^4 → R^3,
#   compare:
#
#   1) Computing full Jacobian J using jacrev
#      and then computing v^T @ J
#
#   2) Computing VJP directly using jax.vjp
#
# Reverse-mode AD is efficient when:
#   output dimension is small
#   input dimension is large
#
# This connects directly to backpropagation in deep learning.

import jax
import jax.numpy as jnp


# ------------------------------------------------------------
# Define Vector-Valued Function f: R^4 → R^3
# ------------------------------------------------------------
#
# f(x) =
# [
#   x0^2 x1^2 x2^2 x3^3,
#   x0^4 x1^2 x2^5 x3^2,
#   x0^3 x1^2 x2^2 x3^2
# ]

def f(x):
    u = jnp.array([
        x[0]**2 * x[1]**2 * x[2]**2 * x[3]**3,
        x[0]**4 * x[1]**2 * x[2]**5 * x[3]**2,
        x[0]**3 * x[1]**2 * x[2]**2 * x[3]**2
    ])
    return u


# ------------------------------------------------------------
# Choose Evaluation Point
# ------------------------------------------------------------

eval_points = jnp.array([1.0, 1.5, 0.2, 0.7])

print(f"f_eval_original = {f(eval_points)}")


# ------------------------------------------------------------
# 1. Compute Full Jacobian using Reverse Mode (jacrev)
# ------------------------------------------------------------
#
# Since:
#   input dimension = 4
#   output dimension = 3
#
# jacrev builds Jacobian row-by-row using reverse-mode AD.
#
# Resulting shape:
#   (3, 4)

full_jac = jax.jacrev(f)(eval_points)
print(f"\nFull Jacobian:\n{full_jac}")


# ------------------------------------------------------------
# Compute VJP Using Full Jacobian
# ------------------------------------------------------------
#
# Let v ∈ R^3
# We compute:
#
#   v^T J
#
# This gives a vector in R^4.
#
# Geometrically:
#   Reverse-mode computes weighted combination of Jacobian rows.

left_mult_points = jnp.array([0.6, 0.8, 1.2])

vjp_full = left_mult_points.T @ full_jac
print(f"\nFull VJP (using full Jacobian): {vjp_full}")


# ------------------------------------------------------------
# 2 Compute VJP Without Forming Full Jacobian
# ------------------------------------------------------------
#
# jax.vjp returns:
#   f_eval, vjp_function
#
# The returned vjp_function takes a vector v (same shape as output)
# and returns:
#
#   v^T J
#
# This is exactly what backpropagation computes.

f_evaluated, vjp_fn = jax.vjp(f, eval_points)

vjp_prod = vjp_fn(left_mult_points)

print(f"\nVJP computed directly (no full Jacobian): {vjp_prod}")

# ============================================================
# JAX PyTrees: Flattening and Reconstructing Structures
# ============================================================
#
# Goal:
#   Understand how JAX:
#       1) Flattens a nested structure (PyTree)
#       2) Applies operations to the leaves
#       3) Reconstructs the original structure
#
# Core utilities:
#   tree_flatten   → Extract leaves + structure
#   tree_unflatten → Rebuild structure from leaves
#
# This is how JAX internally handles:
#   - Model parameters
#   - Gradients
#   - Optimizer states


from jax.tree_util import tree_flatten, tree_unflatten
import jax.numpy as jnp


# ------------------------------------------------------------
# Define a Simple PyTree
# ------------------------------------------------------------
#
# Structure:
#   list
#    ├── 1.0
#    └── tuple
#         ├── 8.0
#         └── 10.0
#
# Leaves:
#   1.0, 8.0, 10.0

v_structured = [1., (8., 10.)]


# ------------------------------------------------------------
# Flatten the PyTree
# ------------------------------------------------------------
#
# tree_flatten returns:
#   v_flat → list of leaves
#   v_tree → TreeDef (structure information)

v_flat, v_tree = tree_flatten(v_structured)

print(f"Flattened leaves: {v_flat}")
print(f"Tree structure: {v_tree}\n")


# ------------------------------------------------------------
# Apply Transformation to Leaves
# ------------------------------------------------------------
#
# Here we square every leaf value.
#
# We operate only on the flat list.

transformed_flat = list(map(lambda v: v ** 2., v_flat))

print(f"Transformed leaves (squared): {transformed_flat}")


# ------------------------------------------------------------
# Reconstruct Original Structure
# ------------------------------------------------------------
#
# tree_unflatten uses:
#   - TreeDef (structure blueprint)
#   - New leaves
#
# It rebuilds the original nested layout automatically.

transformed_structured = tree_unflatten(v_tree, transformed_flat)

print(f"Reconstructed structured output: {transformed_structured}\n")

# ============================================================
# JAX: Vectorization using vmap
# ============================================================
#
# Goal:
#   Understand how vmap automatically vectorizes a function
#   across a batch dimension.
#
# vmap = "vectorized map"
# It removes the need for explicit Python loops
# and enables efficient parallel computation.


import jax.numpy as jnp
from jax import vmap


# ------------------------------------------------------------
# Define Example Matrices
# ------------------------------------------------------------

# Two 2x2 matrices
a = jnp.array([[1, 10],
               [43, 8]])

b = jnp.array([[7, 8],
               [9, 10]])


# ------------------------------------------------------------
# Standard Elementwise Addition
# ------------------------------------------------------------
#
# jnp.add performs elementwise addition.
# Since both arrays are (2,2), result is also (2,2).

a1 = jnp.add(a, b)

print("Standard addition result:\n", a1)


# ------------------------------------------------------------
# Vectorized Addition using vmap
# ------------------------------------------------------------
#
# vmap(function, in_axes, out_axes)
#
# in_axes=(0,0):
#   Apply function along axis 0 (rows) of both inputs.
#
# That means:
#   jnp.add is applied row-by-row.
#
# So internally it computes:
#   add(a[0], b[0])
#   add(a[1], b[1])
#
# out_axes=0:
#   Stack outputs along axis 0.

b1 = vmap(jnp.add, in_axes=(0, 0), out_axes=0)(a, b)

print("\nVectorized addition using vmap:\n", b1)

def add(x, y):
    return x + y

xs = jnp.array([1., 2., 3.])
ys = jnp.array([10., 20., 30.])

result = jax.vmap(add)(xs, ys)

print(result)