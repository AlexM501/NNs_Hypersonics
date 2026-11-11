import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx

jax.config.update("jax_enable_x64", True)   

# ---------------------------------------------------------------- physics
GAMMA, PR, MA, RE = 1.4, 0.72, 0.1, 100.0
MU = 1.0 / RE
RHO0 = 1.0
P0 = RHO0 / (MA**2 * GAMMA)     # 71.43
T0 = P0 / RHO0                  

# ---------------------------------------------------------------- network
def init_params(key, sizes):
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        W = jax.random.normal(sub, (n_in, n_out)) / jnp.sqrt(n_in)
        params.append((W, jnp.zeros(n_out)))
    return params

def mlp(params, xy):
    h = xy
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = params[-1]
    return h @ W + b

def prim(params, xy):
    """xy -> (rho, u, v, T), written as base state * exp(Ma^2 * O(1) network output).
    Variables are scaled by (rho0, U, L), so p0 = 1/(gamma Ma^2) = 71.4.
        rho = rho0 exp(Ma^2 o0)      (exact: o0 = ln(rho/rho0)/Ma^2, any rho > 0 is representable)
        T   = T0   exp(Ma^2 o3)      (T0 Ma^2 = 1/gamma, so T - T0 ~ o3/gamma is O(1) at low Mach)
    Positivity is guaranteed at any Mach number. At low Mach this reduces to
    rho ~ rho0 (1 + Ma^2 o0), T ~ T0 (1 + Ma^2 o3), and the network outputs stay O(1).
    """
    o = mlp(params, xy)
    return jnp.array([RHO0 * jnp.exp(MA**2 * o[0]), o[1], o[2], T0 * jnp.exp(MA**2 * o[3])])


# ---------------------------------------------------------------- PDE
def fluxes(params, mu, xy):
    """Convective + viscous fluxes at one point. Shape (2, 4) = [Fx, Fy]."""
    rho, u, v, T = prim(params, xy)
    g = jax.jacfwd(prim, argnums=1)(params, xy)      # g[i, j] = d q_i / d x_j
    ux, uy = g[1, 0], g[1, 1]
    vx, vy = g[2, 0], g[2, 1]
    Tx, Ty = g[3, 0], g[3, 1]

    kappa = GAMMA * mu / ((GAMMA - 1.0) * PR)
    div = ux + vy
    txx = mu * (2.0 * ux - 2.0 / 3.0 * div)          # Stokes hypothesis
    tyy = mu * (2.0 * vy - 2.0 / 3.0 * div)
    txy = mu * (uy + vx)

    p = rho * T
    rhoE = p / (GAMMA - 1.0) + 0.5 * rho * (u**2 + v**2)

    Fx = jnp.array([rho * u,
                    rho * u * u + p - txx,
                    rho * u * v - txy,
                    (rhoE + p) * u - u * txx - v * txy - kappa * Tx])
    Fy = jnp.array([rho * v,
                    rho * u * v - txy,
                    rho * v * v + p - tyy,
                    (rhoE + p) * v - u * txy - v * tyy - kappa * Ty])
    return jnp.stack([Fx, Fy])

def residual(params, mu, xy):
    """div(F) at one point via autodiff of the flux. Shape (4,)."""
    J = jax.jacfwd(fluxes, argnums=2)(params, mu, xy)   # J[d, k, j] = dF_{d,k}/dx_j
    return J[0, :, 0] + J[1, :, 1]

# ---------------------------------------------------------------- boundary data
def wall_points(n=200):
    s = jnp.linspace(0.0, 1.0, n)
    zeros, ones = jnp.zeros_like(s), jnp.ones_like(s)
    top    = jnp.stack([s, ones], axis=1)
    bottom = jnp.stack([s, zeros], axis=1)
    left   = jnp.stack([zeros, s], axis=1)
    right  = jnp.stack([ones, s], axis=1)
    xy = jnp.concatenate([top, bottom, left, right])
    uv = jnp.zeros_like(xy)
    uv = uv.at[:n, 0].set(16.0 * s**2 * (1.0 - s) ** 2)   # regularized lid
    return xy, uv

XY_WALL, UV_WALL = wall_points()

# ---------------------------------------------------------------- sparse Trixi data (optional)
N_DATA = 100        # number of Trixi nodes used for training; 0 = pure PINN (no data)
W_DATA = 10.0       # weight of the data misfit

def load_data(n_data, seed=1):
    """Random subset of Trixi nodes for training; the remaining nodes are kept as a TEST set."""
    import os
    if n_data == 0 or not os.path.exists("trixi_ref.npz"):
        return jnp.zeros((0, 2)), jnp.zeros((0, 4)), None
    ref = np.load("trixi_ref.npz")
    xy = np.stack([ref["x"], ref["y"]], axis=1)
    q = np.stack([ref["rho"], ref["u"], ref["v"], ref["p"]], axis=1)
    idx = np.random.default_rng(seed).permutation(len(xy))
    train, test = idx[:n_data], idx[n_data:]
    return jnp.array(xy[train]), jnp.array(q[train]), (xy[test], q[test])

XY_DATA, Q_DATA, TEST = load_data(N_DATA)

# Residual weights, UNTUNED. Scales are rho0 U/L (mass), rho0 U^2/L (momentum), rho0 U^3/L (energy),
# all = 1 in these units. (The old 1/P0 energy weight was only needed for the exp() parametrization.)
RES_SCALE = jnp.array([1.0, 1.0, 1.0, 1.0])
W_BC, W_MASS = 10.0, 1.0

# ---------------------------------------------------------------- loss
def loss_fn(params, args):
    mu, xy_in, xy_wall, uv_wall, xy_data, q_data, w_data = args

    res = jax.vmap(residual, in_axes=(None, None, 0))(params, mu, xy_in)
    loss_pde = jnp.mean((res * RES_SCALE) ** 2)

    qw = jax.vmap(prim, in_axes=(None, 0))(params, xy_wall)
    loss_bc = (jnp.mean((qw[:, 1] - uv_wall[:, 0]) ** 2)
               + jnp.mean((qw[:, 2] - uv_wall[:, 1]) ** 2)
               + jnp.mean((qw[:, 3] - T0) ** 2))             # absolute: T' is O(1), T0 = 71

    rho = jax.vmap(prim, in_axes=(None, 0))(params, xy_in)[:, 0]
    loss_mass = ((jnp.mean(rho) - RHO0) / MA**2) ** 2   # fixes the density level (area = 1), in units of Ma^2

    loss = loss_pde + W_BC * loss_bc + W_MASS * loss_mass

    if xy_data.shape[0] > 0:                          # static shape, so fine under jit
        qd = jax.vmap(prim, in_axes=(None, 0))(params, xy_data)
        loss_data = (jnp.mean((qd[:, 1] - q_data[:, 1]) ** 2)                    # u
                     + jnp.mean((qd[:, 2] - q_data[:, 2]) ** 2)                  # v
                     + jnp.mean((qd[:, 0] * qd[:, 3] - q_data[:, 3]) ** 2)       # p, absolute (p' is O(1))
                     + jnp.mean(((qd[:, 0] - q_data[:, 0]) / MA**2) ** 2))       # rho, in units of Ma^2
        loss = loss + w_data * loss_data
    return loss

# ---------------------------------------------------------------- monitoring
@jax.jit
def rel_errors_arr(params, xy_t, q_t):
    q = jax.vmap(prim, in_axes=(None, 0))(params, xy_t)
    pred = jnp.stack([q[:, 0], q[:, 1], q[:, 2], q[:, 0] * q[:, 3]], axis=1)   # rho, u, v, p
    return jnp.linalg.norm(pred - q_t, axis=0) / jnp.linalg.norm(q_t, axis=0)

def err_str(params):
    """Held-out relative L2 error per field, as a string ('' if no Trixi data available)."""
    if TEST is None:
        return ""
    e = rel_errors_arr(params, jnp.array(TEST[0]), jnp.array(TEST[1]))
    return "  err[rho,u,v,p] = " + " ".join(f"{float(x):.2e}" for x in e)

# ---------------------------------------------------------------- Adam stage
def adam_stage(params, mu, n_steps, key, w_data, show_err=False, lr=1e-3, n_in=2000):
    mu = jnp.asarray(mu)
    w_data = jnp.asarray(w_data)
    opt = optax.adam(optax.exponential_decay(lr, n_steps, 0.1))
    state = opt.init(params)

    @jax.jit
    def step(params, state, key):
        xy_in = jax.random.uniform(key, (n_in, 2))               # resample every step
        loss, grads = jax.value_and_grad(loss_fn)(params, (mu, xy_in, XY_WALL, UV_WALL, XY_DATA, Q_DATA, w_data))
        updates, state = opt.update(grads, state)
        return optax.apply_updates(params, updates), state, loss

    for i in range(n_steps):
        key, sub = jax.random.split(key)
        params, state, loss = step(params, state, sub)
        if i % 1000 == 0:
            msg = err_str(params) if show_err else ""
            print(f"  mu={float(mu):.4f}  adam {i:6d}  loss {float(loss):.3e}{msg}")
    return params, key

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    key, sub = jax.random.split(key)
    # SSBroyden stores a DENSE n_params x n_params inverse Hessian: 4x50 -> ~8k params -> ~0.5 GB
    # (plus temporaries in the update). Do not widen without checking memory.
    params = init_params(sub, [2, 50, 50, 50, 50, 4])

    # continuation in viscosity, ending at the target mu = 0.01
    for mu in [0.05, 0.02, MU]:
        w = W_DATA if mu == MU else 0.0       # Trixi data are for mu = MU only
        params, key = adam_stage(params, mu, n_steps=8000, key=key, w_data=w,
                                 show_err=(mu == MU))   # Trixi is the reference for mu = MU only

    # SSBroyden polish on a FIXED point set (a line search needs a deterministic loss)
    key, sub = jax.random.split(key)
    xy_fixed = jax.random.uniform(sub, (10000, 2))
    args = (jnp.asarray(MU), xy_fixed, XY_WALL, UV_WALL, XY_DATA, Q_DATA, jnp.asarray(W_DATA))
    solver = optx.SSBroyden(rtol=1e-10, atol=1e-10)

    # optx.minimise has no per-step callback, so run it in chunks and print between chunks.
    # Each chunk restarts SSBroyden (the Hessian approximation is reset to identity), which is
    # a small cost; use fewer/longer chunks if you see a loss jump at each restart.
    N_CHUNKS, STEPS_PER_CHUNK = 20, 1000
    for c in range(N_CHUNKS):
        sol = optx.minimise(loss_fn, solver, params, args=args,
                            max_steps=STEPS_PER_CHUNK, throw=False)
        params = sol.value
        print(f"  ssbroyden chunk {c + 1:3d}/{N_CHUNKS}  steps {int(sol.stats['num_steps']):5d}"
              f"  loss {float(loss_fn(params, args)):.3e}{err_str(params)}")
        if sol.result == optx.RESULTS.successful:     # converged to rtol/atol
            print("  converged")
            break
    print("SSBroyden last result:", sol.result)

    # ------------------------------------------------------------ output
    n = 101
    xs = jnp.linspace(0.0, 1.0, n)
    X, Y = jnp.meshgrid(xs, xs, indexing="ij")
    pts = jnp.stack([X.ravel(), Y.ravel()], axis=1)
    rho, u, v, T = jax.vmap(prim, in_axes=(None, 0))(params, pts).T
    np.savez("pinn_solution.npz", x=np.array(pts[:, 0]), y=np.array(pts[:, 1]),
             rho=np.array(rho), u=np.array(u), v=np.array(v), p=np.array(rho * T))

    # final relative L2 error vs Trixi on nodes NOT used for training
    print("FINAL" + (err_str(params) or "  (no held-out Trixi data)"))
