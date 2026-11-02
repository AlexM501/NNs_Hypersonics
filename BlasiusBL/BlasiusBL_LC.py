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
import jax
from jax import grad, jit, vmap, random, tree_util, value_and_grad
from jax.nn import tanh, relu
import numpy as np
import optax
from tqdm import trange
import matplotlib.pyplot as plt
from typing import NamedTuple
from functools import partial
from pydoe import lhs
from matplotlib.lines import Line2D
import pickle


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
key_test = random.split(key, 2)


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

def init_dynamic_weights(N_d, N_f):
    
    # Boundary loss weights (start large)
    lambda_d = jnp.ones((N_d, 1)) *100
    
    # Residual loss weights
    lambda_f = jnp.ones((2, N_f))
    
    return lambda_d, lambda_f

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
def net_s(params, x, y):
    """Predict the streamfunction Ψ(x,y) for one point (scalar)."""
    x_con = jnp.array([x, y])
    return predict(params, x_con)[0]          # shape () instead of (1,)

@jit
def predict_s(params, x, y):
    """Predict the streamfunction Ψ(x,y) for whole domain."""
    
    return vmap(net_s, (None, 0, 0))(params, x, y)
        

@jit
def u_fn(params, x, y):
    # u = dΨ/dy
    return grad(net_s, argnums=2)(params, x, y)

@jit
def v_fn(params, x, y):
    # v = -dΨ/dx
    return -grad(net_s, argnums=1)(params, x, y)

@jit
def s_fn(params, x, y):
    # return an array, not a Python list
    return jnp.stack([u_fn(params, x, y), v_fn(params, x, y)])

# ---------------------------------------------------------
# Calculate data loss (BCs and ICs)
# ---------------------------------------------------------

@jit
def loss_df(params, x, y, u_train, lambda_d):
    
    # Apply net_u to all (x,y) points using vectorization
    u_pred = vmap(s_fn, (None, 0, 0))(params, x, y)

    # Mean squared error
    loss = jnp.mean(  (lambda_d * (u_pred - u_train) )** 2 )
    return loss

# ---------------------------------------------------------
# Physics loss: enforce eq.
# ---------------------------------------------------------

@jit
def loss_ff(params, x_f, y_f, lambda_f):
    """
    Residual of u*u_x + v*u_y - 1/Re * u_yy   and u_x + v_y 
    """
    
    # Predict u at collocation points
    u_vec = vmap(s_fn, (None, 0, 0))(params, x_f, y_f)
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

    loss_mom  = jnp.mean((lambda_f[0] * res1)**2)
    loss_cont = jnp.mean((lambda_f[1] * res2)**2)                                            
                                                         
    return loss_mom + loss_cont


# ---------------------------------------------------------
# Predict u for many test points
# ---------------------------------------------------------
@jit
def predict_u(params, x, y):
    """
    Predict u(x,t) for a full set of test points.
    """
    y_pred = vmap(s_fn, (None, 0, 0))(params, x, y)
    
    return y_pred

def loss_fn(params,x_d, y_d, x_f, y_f, u_d):
    
    net_p = params['net']
    lambda_d = params['lambda_d']
    lambda_f = params['lambda_f']
    
    return loss_df(net_p, x_d, y_d, u_d, lambda_d) + loss_ff(net_p, x_f, y_f, lambda_f)

def make_optimizer(lr_net, lr_lam):
    # Label every leaf: network weights -> 'net', loss weights -> 'lam'
    def labels(params):
        return {'net': tree_util.tree_map(lambda _: 'net', params['net']),
                'lambda_d': 'lam',
                'lambda_f': 'lam'}

    return optax.multi_transform(
        {'net': optax.adam(lr_net),                                  # descent
         'lam': optax.chain(optax.adam(lr_lam), optax.scale(-1.0))}, # ascent
        labels)      


# ---------------------------------------------------------
# One optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step(opt_state, params, x_d, y_d, x_f, y_f, u_d, optimizer):
    
    """One SA-PINN step: minimise over network params, maximise over lambdas."""
    def total_loss(params):
        return loss_fn(params, x_d, y_d, x_f, y_f, u_d)

    grads = grad(total_loss)(params)   # grads has the same structure as params ("pyTree")
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state


# ---------------------------------------------------------
# Training function
# ---------------------------------------------------------

def train(x_d, y_d, x_f, y_f, u_train, optimizer, nIter=10000, state=None):
    if state is None:
        
        print("Overwrite Previous run:")
        answer = input()
        
        if answer=="True":
            key_net = random.PRNGKey(1234)
            lambda_d, lambda_f = init_dynamic_weights(x_d.shape[0], x_f.shape[0])
            params = {'net': init_network_params(layers, key_net),
                  'lambda_d': lambda_d,
                  'lambda_f': lambda_f}
            opt_state = optimizer.init(params)
            start_epoch = 0
            list_d, list_f = [], []
        else:
            
            raise Exception("Restart aborted")
        
    else:
        params, opt_state, start_epoch, list_d, list_f = state

    pbar = trange(start_epoch, start_epoch + nIter)
    for it in pbar:
        params, opt_state = step(opt_state, params, x_d, y_d, x_f, y_f, u_train, optimizer)

        lp = loss_ff(params['net'], x_f, y_f, params['lambda_f'])
        ld = loss_df(params['net'], x_d, y_d, u_train, params['lambda_d'])
        
        pbar.set_postfix({'Loss (physics)': lp, 'Loss (data)': ld})
        list_f.append(lp)
        list_d.append(ld)

    return TrainOutput(params, opt_state, start_epoch + nIter, list_d, list_f)

# ---------------------------------------------------------
# Post-processing
# ---------------------------------------------------------

def post_process(out, x_star, y_star, u_star, X, Y, plotcols, save):
    
    u_pred = predict_u(out.params['net'], x_star, y_star)
    
    s_pred = predict_s(out.params['net'], x_star, y_star)
    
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
    s_pred_grid = s_pred.reshape(X.shape)
    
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
    cf = plt.contourf(X, Y, u_pred_grid, cmap='inferno', levels=np.linspace(0, jnp.max(u_pred_grid), 101))
    plt.colorbar(cf, label="u")              
    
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
        plt.plot(X_u_train[:,0],X_u_train[:,1],"bx", lw=1)
        
        
    plt.figure(3)
    plt.title('Predicted s')
    cf = plt.contourf(X, Y, s_pred_grid, cmap='inferno', levels=np.linspace(jnp.min(s_pred_grid), jnp.max(s_pred_grid), 101))
    plt.colorbar(cf, label="u")             
        
        
        
        
    slices = np.linspace(0, 1, 5)    
        
    dx = 0.0002
    
    plt.figure(4)
    for i, x in enumerate(slices):
        
        plt.subplot(1,5,i+1)
        plt.title(f'x = {x}')
        plt.xlabel('u')
        plt.ylabel('y')
        plt.plot(u_pred_grid[ int(x/dx)], y,label="ML Pred")   #hard coded since dx is known
        plt.plot(u_[ int(x/dx)], y,label='Exact')   #hard coded since dx is known
    plt.legend(['ML Pred', 'Exact'])    
    
    if save==True:
        
        save_state('opt_LC.pkl', out)

def save_state(path, out):
    state = {
        'params': out.params,
        'opt_state': out.opt_state,
        'epoch': out.epoch,                 # whichever field holds start_epoch + nIter
        'loss_d': [float(l) for l in out.loss_d],
        'loss_f': [float(l) for l in out.loss_f],
    }
    state = tree_util.tree_map(
        lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, state)
    with open(path, 'wb') as f:    #write binary file
        pickle.dump(state, f)

def load_state(path):
    with open(path, 'rb') as f:     #read binary file
        state = pickle.load(f)
    return TrainOutput(**state) 

    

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
    
    s = lhs(2, samples=N_f)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((N_f,2), dtype='float32')
    
    X_f_train[:,0] = s[:, 0]
    X_f_train[:,1] = s[:, 1]*0.2 

    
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
    layers = [2,32,32,32,32,32,32,32,1]

    optimizer = make_optimizer(lr_net=5e-4, lr_lam=1e-3)
    
    out = train(x_d, y_d, x_f, y_f, u_train, optimizer, nIter=5000, state = None)
    
    

    # out = train(x_d, y_d, x_f, y_f, u_train, optimizer, nIter=1000, state = out)
    #^^^^use this
    
    #Replace state to out (state=out) for continued training
    
    # %%

    post_process(out, x_star, y_star, u_star, X, Y, plotcols=True, save=False)
    