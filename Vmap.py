# -*- coding: utf-8 -*-
"""
Created on Wed Oct 21 10:21:24 2026

@author: alexm
"""

import jax.numpy as jnp
from jax import grad, jit, vmap
from jax import random
from jax import jacrev
from jax.nn import tanh, relu
import numpy as np
import optax
from tqdm import trange
import matplotlib.pyplot as plt
from typing import NamedTuple
from functools import partial

def dot(a, b):          # works on single vectors, shape (n,)
    return jnp.dot(a, b)

batched_dot = vmap(dot, in_axes=(None, 0))   # share a, map over b

A = jnp.ones(5) * 2     # a single vector of length 5
B = jnp.ones((32, 5))   # 32 vectors of length 5
batched_dot(A, B)       # shape (32,), every entry 10.0

def fun(vec):
    
    u = jnp.sum(vec*vec, axis=0)
    v = jnp.sum(vec, axis=0)*2
    vector = [u,v]
    
    return vector

vec = np.array([1.,3.])

vecs = np.array([[1,4], [2,4], [3,9]], dtype='float32')


jacob = jacrev(fun)
jac = jacob(vec)

jac_eval = vmap(jacob, in_axes=(0))(vecs)