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
import os
import optimistix as optx
import equinox as eqx

jax.config.update("jax_enable_x64", True)

#PDE to be learned is steady NS equation 

# u_x + v_y = 0   mass continuity

# u*u_x + v*u_y = -p_x + 1/Re * ( u_xx + u_yy)   u momentum
# u*v_x + v*v_y = -p_y + 1/Re * ( v_xx + v_yy)   v momentum

# Boundary conditions  (in scaled variables)
# Inlet  x=0.05   : blaisus profile             
# Wall   y=0   : u = 0, v = 0              #no slip, no penetration
# Top    y=0.2 : u, v from Blasius data    #freestream (v != 0 due to displacement)
# Outlet x=1   : u, v from Blasius data
# Pressure     : p(0, 0) = 0 at a single point only (gauge - p is defined up to a constant)


Re = 1000

Nx = 200
Ny = 100
cut = 0.05 #removes the first "#" of the x-domain


key = random.key(123)  # Random key with seed 1234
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
    lambda_d = jnp.ones((N_d, 1)) *10
    
    # Residual loss weights
    lambda_f = jnp.ones((3, N_f))
    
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

# scalar p(x, y) at a single point
def p_fn(params, x, y):
    return net_u(params, x, y)[2]

# ---------------------------------------------------------
# Calculate data loss (BCs and ICs)
# ---------------------------------------------------------


@jit
def loss_df(params, x, y, u_train, lambda_d):
    
    # Apply net_u to all (x,y) points using vectorization
    u_pred = vmap(net_u, (None, 0, 0))(params, x, y)[:, :2]

    # Mean squared error
    loss = jnp.mean(  (lambda_d * (u_pred - u_train) )** 2 )
    raw  = jnp.mean(  (u_pred - u_train) ** 2 )

    p_ref1 = p_fn(params, 0.05, 0.0)   #gauge: p=0 at inlet
    p_loss = p_ref1**2


    #p_out = vmap(p_fn, (None, 0, 0))(params, xx4[:, 0], xx4[:, 1]) #p=0 at outlet
    #p_loss = jnp.mean(p_out**2)

    return loss + p_loss, raw

# ---------------------------------------------------------
# Physics loss: enforce eq.
# ---------------------------------------------------------


@jit
def loss_ff(params, x_f, y_f, lambda_f):
    """
    Residual of NS equations
    """
    
    # Predict u at collocation points
    u_vec = vmap(net_u, (None, 0, 0))(params, x_f, y_f)
    u = u_vec[:,0]
    v = u_vec[:,1]
    p = u_vec[:,2]
    
    #gradient functions
    
    u_xf = grad(u_fn,argnums=1)
    u_yf = grad(u_fn,argnums=2)

    v_xf = grad(v_fn,argnums=1)
    v_yf = grad(v_fn,argnums=2)

    p_xf = grad(p_fn,argnums=1)
    p_yf = grad(p_fn,argnums=2)

    u_xxf = grad(u_xf, argnums=1)   
    u_yyf = grad(u_yf, argnums=2)

    v_xxf = grad(v_xf, argnums=1)   
    v_yyf = grad(v_yf, argnums=2)
    
    
    
    
    u_x = vmap(u_xf, in_axes=(None, 0, 0))(params, x_f, y_f)
    u_y = vmap(u_yf, in_axes=(None, 0, 0))(params, x_f, y_f)

    v_x = vmap(v_xf, in_axes=(None, 0, 0))(params, x_f, y_f)
    v_y = vmap(v_yf, in_axes=(None, 0, 0))(params, x_f, y_f)

    p_x = vmap(p_xf, in_axes=(None, 0, 0))(params, x_f, y_f)
    p_y = vmap(p_yf, in_axes=(None, 0, 0))(params, x_f, y_f)
    
    u_xx = vmap(u_xxf, in_axes=(None, 0, 0))(params, x_f, y_f)
    u_yy = vmap(u_yyf, in_axes=(None, 0, 0))(params, x_f, y_f)
    v_xx = vmap(v_xxf, in_axes=(None, 0, 0))(params, x_f, y_f)
    v_yy = vmap(v_yyf, in_axes=(None, 0, 0))(params, x_f, y_f)

    res1 = u.flatten() * u_x + v.flatten()*u_y - (1/Re)*(u_xx + u_yy) + p_x
    res2 = u.flatten() * v_x + v.flatten()*v_y - (1/Re)*(v_xx + v_yy) + p_y
    res3 = u_x + v_y  

    loss_momu  = jnp.mean((lambda_f[0] * res1)**2)
    loss_momv  = jnp.mean((lambda_f[1] * res2)**2)
    loss_cont = jnp.mean((lambda_f[2] * res3)**2)     

    raw = jnp.mean(res1 ** 2) + jnp.mean(res2 ** 2) + jnp.mean(res3 ** 2)  

    """     jax.debug.print("|λ_u|={a:.3e}  |λ_v|={b:.3e}  |λ_c|={c:.3e}",
                a=jnp.linalg.norm(lambda_f[0]),
                b=jnp.linalg.norm(lambda_f[1]),
                c=jnp.linalg.norm(lambda_f[2]))            """                    
                                                         
    return loss_momu + loss_momv + loss_cont, raw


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

def make_adam(lr_net, lr_lam, decay_steps, decay_rate):
    def labels(params):
        return {'net': tree_util.tree_map(lambda _: 'net', params['net']),
                'lambda_d': 'lam',
                'lambda_f': 'lam'}

    # lr(step) = lr_net * decay_rate ** (step / decay_steps)
    lr_sched = optax.exponential_decay(
        init_value=lr_net,
        transition_steps=decay_steps,
        decay_rate=decay_rate,
        staircase=False,      # True = drops in discrete steps every decay_steps
        end_value=1e-6,       # optional lower bound on the learning rate
    )

    return optax.multi_transform(
        {'net': optax.adam(lr_sched),                                # descent, decaying LR
         'lam': optax.chain(optax.adam(lr_lam), optax.scale(-1.0))}, # ascent, constant LR
        labels)   

def make_lbfgs(memory_size=10):
    # L-BFGS with optax's default zoom line search (strong Wolfe conditions)
    return optax.lbfgs(memory_size=memory_size)


# ---------------------------------------------------------
# One adam optimizer step
# ---------------------------------------------------------
@partial(jit, static_argnames='optimizer')
def step_adam(opt_state, params, x_d, y_d, x_f, y_f, u_d, optimizer):
    
    """One SA-PINN step: minimise over network params, maximise over lambdas."""

    def total_loss(params):
        
        ld_w, ld = loss_df(params['net'], x_d, y_d, u_d, params['lambda_d'])
        lp_w, lp = loss_ff(params['net'], x_f, y_f, params['lambda_f'])
        return ld_w + lp_w, (ld, lp)                # (value to differentiate, aux)

    (_, (ld, lp)), grads = value_and_grad(total_loss, has_aux=True)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, ld, lp

# ---------------------------------------------------------
# One lbfgs optimizer step
# ---------------------------------------------------------

@partial(jit, static_argnames='optimizer')
def step_lbfgs(opt_state, params, x_d, y_d, x_f, y_f, u_d, optimizer):

    """One L-BFGS step: minimise over network params, lambdas frozen."""

    def total_loss(net):

        ld_w, ld = loss_df(net, x_d, y_d, u_d, params['lambda_d'])
        lp_w, lp = loss_ff(net, x_f, y_f, params['lambda_f'])
        return ld_w + lp_w, (ld, lp)                # (value to differentiate, aux)

    def scalar_loss(net):                        # line search needs value only
        return total_loss(net)[0]

    (value, (ld, lp)), grads = value_and_grad(total_loss, has_aux=True)(params['net'])
    updates, opt_state = optimizer.update(
        grads, opt_state, params['net'],
        value=value, grad=grads, value_fn=scalar_loss)
    net = optax.apply_updates(params['net'], updates)
    return {**params, 'net': net}, opt_state, ld, lp


# ---------------------------------------------------------
# One self-scaled quasi-Newton step (optimistix SSBFGS / SSBroyden)
# ---------------------------------------------------------

OPTX_SOLVERS = {
    'ssbfgs':    optx.SSBFGS,     # self-scaled BFGS, Zoom line search
    'ssbroyden': optx.SSBroyden,  # self-scaled Broyden, backtracking Armijo line search
}

def make_optx(name, rtol=1e-12, atol=1e-12):
    # Dense inverse-Hessian approximation. Tolerances are tiny so the solver
    # runs for nIter steps unless it converges.
    return OPTX_SOLVERS[name](rtol=rtol, atol=atol)

def optx_loss(net, args):
    """Loss in optimistix form fn(y, args) -> (value, aux). Lambdas are frozen."""
    lambda_d, lambda_f, x_d, y_d, x_f, y_f, u_d = args
    ld_w, ld = loss_df(net, x_d, y_d, u_d, lambda_d)
    lp_w, lp = loss_ff(net, x_f, y_f, lambda_f)
    return ld_w + lp_w, (ld, lp)

def optx_args(params, x_d, y_d, x_f, y_f, u_d):
    return (params['lambda_d'], params['lambda_f'], x_d, y_d, x_f, y_f, u_d)

def init_optx(optimizer, params, x_d, y_d, x_f, y_f, u_d):
    args = optx_args(params, x_d, y_d, x_f, y_f, u_d)
    f_struct, aux_struct = jax.eval_shape(lambda: optx_loss(params['net'], args))
    return optimizer.init(optx_loss, params['net'], args, {},
                          f_struct, aux_struct, frozenset())

@eqx.filter_jit
def step_optx(opt_state, params, x_d, y_d, x_f, y_f, u_d, optimizer):

    """One SSBFGS/SSBroyden iteration: minimise over network params, lambdas frozen.

    Each call is one function evaluation / line-search trial. If the trial point
    is rejected by the line search, the returned network is unchanged.
    """
    args = optx_args(params, x_d, y_d, x_f, y_f, u_d)
    net, opt_state, _ = optimizer.step(optx_loss, params['net'], args, {},
                                       opt_state, frozenset())
    ld, lp = opt_state.aux                       # losses at the accepted point
    return {**params, 'net': net}, opt_state, ld, lp


# ---------------------------------------------------------
# Training function
# ---------------------------------------------------------

def train(x_d, y_d, x_f, y_f, u_train, optimizer, nIter=10000, state=None):
    
    use_lbfgs = optimizer[0] == 'lbfgs'
    solver_name = optimizer[0]
    use_optx = solver_name in OPTX_SOLVERS        # 'ssbfgs' or 'ssbroyden'

    if use_lbfgs:
        optimizer = make_lbfgs(memory_size=10)
        step = step_lbfgs
    elif use_optx:
        optimizer = make_optx(solver_name)
        step = step_optx
    else:
        optimizer = make_adam(lr_net=optimizer[1], lr_lam=optimizer[3], decay_steps=nIter, decay_rate= (optimizer[2]/optimizer[1]) )
        step = step_adam
    
    if state is None:
        
        print("Overwrite Previous run:")
        answer = input()
        
        if answer=="T":
            key_net = random.PRNGKey(1234)
            lambda_d, lambda_f = init_dynamic_weights(x_d.shape[0], x_f.shape[0])
            params = {'net': init_network_params(layers, key_net),
                  'lambda_d': lambda_d,
                  'lambda_f': lambda_f}
            opt_state = None 
            start_epoch = 0
            list_d, list_f = [], []
        else:
            
            raise Exception("Restart aborted")
        
    else:
        params, opt_state, start_epoch, list_d, list_f = state

    # L-BFGS / SSBFGS / SSBroyden only optimise the network; Adam optimises network + lambdas.
    # Re-initialise if there's no state yet, or if it came from another optimizer.
    if use_optx:
        fresh_state = init_optx(optimizer, params, x_d, y_d, x_f, y_f, u_train)
    else:
        fresh_state = optimizer.init(params['net'] if use_lbfgs else params)

    if tree_util.tree_structure(opt_state) != tree_util.tree_structure(fresh_state):
        opt_state = fresh_state

    epoch = start_epoch
    pbar = trange(start_epoch, start_epoch + nIter)
    for it in pbar:

        params, opt_state, ld, lp = step(opt_state, params, x_d, y_d, x_f, y_f, u_train, optimizer)
        epoch = it + 1

        list_d.append(ld)
        list_f.append(lp)

        pbar.set_postfix({'Loss (physics)': lp, 'Loss (data)': ld})

        if use_optx and bool(opt_state.terminate):
            pbar.write(f"{solver_name} converged at iteration {it}")
            break

    return TrainOutput(params, opt_state, epoch, list_d, list_f)

# ---------------------------------------------------------
# Post-processing
# ---------------------------------------------------------

def skin_cf(params, X):
    
    u_yf = grad(u_fn,argnums=2)
    
    cf = np.zeros(X[:,0].shape, dtype='float32') 
        
    cf = (2/Re)*vmap(u_yf, in_axes=(None, 0, None))(params, X[:,0], 0. )
    
    return cf

def post_process(out, x_star, y_star, u_star, X, Y, cut, plotcols, save):
    
    u_pred = predict_y(out.params['net'], x_star, y_star)
        
    err_u = jnp.linalg.norm(u_star[:, 0] - u_pred[:, 0]) / jnp.linalg.norm(u_star[:, 0])
    err_v = jnp.linalg.norm(u_star[:, 1] - u_pred[:, 1]) / jnp.linalg.norm(u_star[:, 1])
    
    #rel_err = jnp.linalg.norm(u_star - u_pred, axis=0) / jnp.linalg.norm(u_star, axis=0)   
    
    print('Error u: %e' % (err_u))
    print('Error v: %e' % (err_v)) 
    
    # err_cf = jnp.linalg.norm( skin_cf(out.params['net'], X) - 0.664/(np.sqrt(Re*X)), axis=0 
    #                          / jnp.linalg.norm( 0.664/(np.sqrt(Re*X))), axis=0    )
    
    #print('Error cf: %e' % (err_v)) 
     
    epochs = range(len(out.loss_f))
    
    u_ = u_star[:, 0].reshape(X.shape)
    v_ = u_star[:, 1].reshape(X.shape)
    
    u_pred_grid = u_pred[:, 0].reshape(X.shape)
    error_grid =   jnp.sqrt((u_star[:, 0].reshape(X.shape) - u_pred_grid)**2)
    
    
    v_pred_grid = u_pred[:, 1].reshape(X.shape)
    p_pred_grid = u_pred[:, 2].reshape(X.shape)
    
    plt.figure(1)
    plt.plot(epochs, out.loss_d)
    plt.plot(epochs, out.loss_f)
    plt.title('Model performance during training') 
    plt.ylabel('MSE Loss') 
    plt.yscale('log')
    plt.xlabel('Epoch') 
    plt.legend(['Data_loss','Physics_loss',], loc='lower left') 
    plt.show()
    
    plt.figure(2)
    plt.title('Predicted u')
    cf = plt.contourf(X, Y, u_pred_grid, cmap='inferno', levels=np.linspace(0, jnp.max(u_pred_grid), 101))
    plt.colorbar(cf, label="u")              # attach to the filled plot explicitly
    
    cs_n = plt.contour(X, Y, u_pred_grid, levels=[0.99], colors="black", linewidths=1, linestyles="--",label='ML δ(99)')
    cs_n = plt.contour(X, Y, u_, levels=[0.99], colors="blue", linewidths=1, linestyles="--",label='Numerical δ(99)')
    cs_99 = plt.plot(X, 5 * np.sqrt(X / Re), "r-", lw=1, label="Blasius δ = 5√(x/Re)")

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
        
        plt.plot(X_f_train[:,0],X_f_train[:,1],"kx", lw=1)
        plt.plot(X_u_train[:,0],X_u_train[:,1],"bx", lw=1)

    plt.ylabel('Y') 
    plt.xlabel('X') 
    plt.show()
    
    num = 11
    slices = np.linspace(cut, 1, num)    
        
    dx = 0.0002
    
    plt.figure(5)
    plt.title('Error')
    cf = plt.contourf(X, Y, error_grid, cmap='inferno', levels=np.linspace(jnp.min(error_grid), jnp.max(error_grid), 101))
    plt.colorbar(cf, label="u")              # attach to the filled plot explicitly

    plt.legend(handles=legend_lines)
    plt.show()
    plt.ylabel('Y') 
    plt.xlabel('X') 
    

    
    plt.figure(3)
    for i, x in enumerate(slices):

        plt.subplot(1, num,i+1)
        plt.title(f'x = {x}')
        plt.xlabel('u')
        if i == 0:
            plt.ylabel('y')   # label only the first (leftmost) profile
        plt.plot(u_pred_grid[ int((x-cut)/dx)], y,label="ML Pred")   #hard coded since dx is known
        plt.plot(u_[ int((x-cut)/dx)], y,label='Exact')   #hard coded since dx is known
    plt.legend(['ML Pred', 'Exact'])
    
    plt.figure(4)
    plt.title("skin friction")
    
    plt.plot(X, 0.664/(np.sqrt(Re*X)))
    plt.plot(X, skin_cf(out.params['net'], X) )
    plt.xlabel('x')
    plt.ylabel('cf')
    plt.legend(['ML Pred', 'Exact'])

    # Pressure field: for Blasius flow expect p ~ 0 away from the leading edge
    plt.figure(6)
    plt.title('Predicted p')
    p_lim = float(jnp.max(jnp.abs(p_pred_grid)))
    cf = plt.contourf(X, Y, p_pred_grid, cmap='RdBu_r', levels=np.linspace(-p_lim, p_lim, 101))
    plt.colorbar(cf, label="p")
    plt.ylabel('Y')
    plt.xlabel('X')
    plt.show()

    if save==True:
        
        save_state('opt_NS.pkl', out)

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
#Main training script
if __name__ == "__main__":
    
    # Number of training points from data
    N_u = 400
    
    #since Nx > Ny need to artificially bias sampling towards freestream IC
    
    b_split = 0.1  #Max = Ny/N_u  Ny = 41

    # Number of collocation points for PDE residual
    N_f = 1500
    
    
    # Load data relative to this script's folder, independent of the working directory
    
    data_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else r"C:\Users\alexm\JAX\BlasiusBL"

    u_data = np.loadtxt(os.path.join(data_dir, "sol_u.csv"), delimiter=",")[(int(cut*5000)):,:]
    v_data = np.loadtxt(os.path.join(data_dir, "sol_v.csv"), delimiter=",")[(int(cut*5000)):,:]

    v_data[:, -1] = v_data[:, -2]  
    
    #Domain of solution is [1,0.2]
    
    x = np.linspace(cut,1, u_data.shape[0])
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

    # -----------------------------------------------------
    # Boundary Condition: y=0.2, u, v from Blasius data
    # -----------------------------------------------------

    xx3 = np.hstack((X[:, -1:], Y[:, -1:]))
    uu3 = np.hstack((u_data[:, -1:], v_data[:, -1:]))

    # -----------------------------------------------------
    # Outlet: x=1, u, v from Blasius data
    # -----------------------------------------------------

    xx4 = np.hstack((X[-1:, :].T, Y[-1:, :].T))
    uu4 = np.hstack((u_data[-1:, :].T, v_data[-1:, :].T))

    # Inlet and outlet are short (41 points each), so cap them
    n1 = min(int(N_u*0.25), xx1.shape[0])     # inlet
    n4 = min(int(N_u*0.25), xx4.shape[0])     # outlet

    # Split the remainder between wall and top
    n_rem = N_u - n1 - n4
    n2 = int(n_rem*0.7)                       # wall
    n3 = n_rem - n2                           # top: whatever is left

    idx1 = np.random.choice(xx1.shape[0], n1, replace=False)
    idx2 = np.random.choice(xx2.shape[0], n2, replace=False)
    idx3 = np.random.choice(xx3.shape[0], n3, replace=False)
    idx4 = np.random.choice(xx4.shape[0], n4, replace=False)
    
    xx1 = xx1[idx1, :]
    xx2 = xx2[idx2, :]
    xx3 = xx3[idx3, :]
    xx4 = xx4[idx4, :]
    
    # Stack all known points together
    X_u_train = np.vstack([xx1, xx2, xx3, xx4])
    
    uu1 = uu1[idx1, :]
    uu2 = uu2[idx2, :]
    uu3 = uu3[idx3, :]
    uu4 = uu4[idx4, :]
    
    # Stack all exact values for known points
    u_train = np.vstack([uu1, uu2, uu3, uu4])
    
    # Generate collocation points using Latin Hypercube Sampling
    
    s = lhs(2, samples=N_f)           # uniform in [0,1]^2
    
    X_f_train = np.zeros((N_f,2), dtype='float32')
    
    p = 1.5
    
    X_f_train[:,0] = (s[:, 0])*(1-cut)+cut
    X_f_train[:,1] = (s[:, 1]**p)*0.2 

    
    # Add known data points into collocation set
    X_f_train = np.vstack((X_f_train, X_u_train))
    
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
    layers = [2,32,32,32,32,32,32,32,32,3]

    
    #out = train(x_d, y_d, x_f, y_f, u_train, optimizer =  ['adam', 5e-3, 5e-5, 1e-3], nIter=10000, state = None)   #start
    

    '''
    #  out = train(x_d, y_d, x_f, y_f, u_train, optimizer =  ['adam', 5e-3, 5e-6, 1e-4], nIter=10000, state = None)   #start lr, end lr, adapt lr

    #  out = train(x_d, y_d, x_f, y_f, u_train, optimizer=['ssbfgs'], nIter=1000, state=out)    #Example SSBFGS command

    #  out = train(x_d, y_d, x_f, y_f, u_train, optimizer=['ssbroyden'], nIter=1000, state=out) #Example SSBroyden command


    #  out = train(x_d, y_d, x_f, y_f, u_train, optimizer=['lbfgs'], nIter=1000, state=out)     #Example LBFGS command
    
    #Replace state to out (state=out) for continued training
    '''
    
    # %%

    
    
    
    #post_process(out, x_star, y_star, u_star, X, Y, cut, plotcols=True, save=False)
# %%
