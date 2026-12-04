"""
Steady 2D incompressible Navier-Stokes over a flat plate (PINN, JAX). Reference: Blasius.

Stretched variables: Y = sqrt(Re) y, V = sqrt(Re) v, P = sqrt(Re) p.
Domain x in [-XUP, XEND], Y in [0, YMAX]; plate on Y = 0 for x >= 0.
BCs: inflow u=1, V=0 | symmetry (x<0) V=0, u_Y=0 | plate u=V=0 | top P=0, u_Y=0 | outflow P=0.
Training: Adam (warmup + cosine LR), then SSBroyden (your optimistix fork) in chunks.
"""
# %%

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

# ---------------------------------------------------------------- settings
RE = 1.0e4
SQRE = float(np.sqrt(RE))
XUP, XEND = 0.5, 1.5          # inflow at -XUP; x in (1, XEND] is an outflow buffer
YMAX = 50.0                   # top: y = YMAX / sqrt(Re) = 0.5
YSCALE = 20.0                 # network input uses Y / YSCALE
YPLOT = 8.0
W_BC = 10.0
X_EVAL_MIN = 0.1              # compare with Blasius for 0.1 <= x <= 1, eta <= 6
USE_SQRT_FEATURES = True
X0 = 0.005

N_ADAM = 40000                # Adam steps
LR_PEAK, LR_END, WARMUP = 1e-3, 1e-5, 1000
N_IN_ADAM = 6000              # random points per Adam step
N_CHUNKS, STEPS_PER_CHUNK = 15, 2000   # SSBroyden
N_IN_FIXED = 12000            # fixed points for SSBroyden

# ---------------------------------------------------------------- Blasius reference
def blasius_table(zeta_max=20.0, n=10000):
    """RK4 for F''' + F F'' = 0, F''(0) = 1, rescaled to f''' + f f''/2 = 0."""
    def rhs(s):
        return np.array([s[1], s[2], -s[0] * s[2]])
    h = zeta_max / n
    s = np.array([0.0, 0.0, 1.0])
    S = [s]
    for _ in range(n):
        k1 = rhs(s); k2 = rhs(s + 0.5 * h * k1); k3 = rhs(s + 0.5 * h * k2); k4 = rhs(s + h * k3)
        s = s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        S.append(s)
    S = np.array(S)
    b = (2.0 * S[-1, 1]) ** -0.5
    a = 2.0 * b
    eta = np.linspace(0.0, zeta_max, n + 1) / b
    return eta, a * S[:, 0], a * b * S[:, 1], a * b**2 * S[:, 2]

ETA, F, FP, FPP = blasius_table()
assert abs(FPP[0] - 0.33206) < 1e-3

def blasius_uV(x, Y):
    x = np.asarray(x, dtype=float)
    eta = Y / np.sqrt(x)
    fp = np.interp(eta, ETA, FP, right=1.0)
    f = np.where(eta > ETA[-1], F[-1] + (eta - ETA[-1]), np.interp(eta, ETA, F))
    return fp, 0.5 * (eta * fp - f) / np.sqrt(x)

# ---------------------------------------------------------------- network
def init_params(key, sizes):
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (n_in, n_out)) / jnp.sqrt(n_in), jnp.zeros(n_out)))
    return params

def mlp(params, h):
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = params[-1]
    return h @ W + b

def features(xY):
    """(x, Y/YSCALE), plus s ~ sqrt(x) and eta_s = tanh(Y / 5s) ~ eta/5 if USE_SQRT_FEATURES."""
    x, Y = xY[0], xY[1]
    if not USE_SQRT_FEATURES:
        return jnp.array([x, Y / YSCALE])
    s = jnp.sqrt(X0 + 0.5 * (x + jnp.sqrt(x**2 + 1e-4)))     # smooth sqrt(max(x, 0))
    return jnp.array([x, Y / YSCALE, s, jnp.tanh(Y / (5.0 * s))])

def net_out(params, xY):
    """(x, Y) -> (u, V, P)"""
    return mlp(params, features(xY))

# ---------------------------------------------------------------- PDE residual
def residual(params, xY):
    J = jax.jacfwd(net_out, argnums=1)(params, xY)
    H = jax.jacfwd(jax.jacfwd(net_out, argnums=1), argnums=1)(params, xY)
    u, V, P = net_out(params, xY)
    ux, uY = J[0]
    Vx, VY = J[1]
    Px, PY = J[2]
    uxx, uYY = H[0, 0, 0], H[0, 1, 1]
    Vxx, VYY = H[1, 0, 0], H[1, 1, 1]
    r1 = ux + VY
    r2 = u * ux + V * uY + Px / SQRE - uxx / RE - uYY
    r3 = u * Vx + V * VY - Vxx / RE - VYY + SQRE * PY
    return jnp.array([r1, r2, r3])

# ---------------------------------------------------------------- points
def boundary_points(n=300):
    t = jnp.linspace(0.0, 1.0, n)
    Yc = YMAX * t**2
    one = jnp.ones_like(t)
    inflow = jnp.stack([-XUP * one, Yc], axis=1)
    outflow = jnp.stack([XEND * one, Yc], axis=1)
    top = jnp.stack([-XUP + (XEND + XUP) * t, YMAX * one], axis=1)
    sym = jnp.stack([-XUP + XUP * t[:-1], jnp.zeros(n - 1)], axis=1)
    wall = jnp.stack([XEND * t, jnp.zeros(n)], axis=1)
    return inflow, sym, wall, top, outflow

IN_, SYM, WALL, TOP, OUT = boundary_points()

def sample_interior(key, n):
    k1, k2 = jax.random.split(key)
    x = -XUP + (XEND + XUP) * jax.random.uniform(k1, (n,))
    Y = YMAX * jax.random.uniform(k2, (n,)) ** 2      # clustered toward the wall
    return jnp.stack([x, Y], axis=1)

# ---------------------------------------------------------------- loss
def loss_fn(params, xy_in):
    res = jax.vmap(residual, in_axes=(None, 0))(params, xy_in)
    loss_pde = jnp.mean(res**2)

    f = jax.vmap(net_out, in_axes=(None, 0))
    g = jax.vmap(jax.jacfwd(net_out, argnums=1), in_axes=(None, 0))
    q_in, q_sym, q_wall, q_top, q_out = (f(params, p) for p in (IN_, SYM, WALL, TOP, OUT))
    g_sym, g_top = g(params, SYM), g(params, TOP)

    loss_bc = (jnp.mean((q_in[:, 0] - 1.0) ** 2 + q_in[:, 1] ** 2)      # inflow
               + jnp.mean(q_sym[:, 1] ** 2 + g_sym[:, 0, 1] ** 2)       # symmetry
               + jnp.mean(q_wall[:, 0] ** 2 + q_wall[:, 1] ** 2)        # plate
               + jnp.mean(q_top[:, 2] ** 2 + g_top[:, 0, 1] ** 2)       # top
               + jnp.mean(q_out[:, 2] ** 2))                            # outflow
    return loss_pde + W_BC * loss_bc

# ---------------------------------------------------------------- error vs Blasius (inside the layer)
XE, ETAE = np.meshgrid(np.linspace(X_EVAL_MIN, 1.0, 50), np.linspace(0.0, 6.0, 60))
YE = ETAE * np.sqrt(XE)
EVAL_XY = jnp.array(np.stack([XE.ravel(), YE.ravel()], axis=1))
UB, VB = blasius_uV(XE.ravel(), YE.ravel())

@jax.jit
def rel_errors(params):
    q = jax.vmap(net_out, in_axes=(None, 0))(params, EVAL_XY)
    return (jnp.linalg.norm(q[:, 0] - UB) / jnp.linalg.norm(UB),
            jnp.linalg.norm(q[:, 1] - VB) / jnp.linalg.norm(VB))

def err_str(params):
    eu, eV = rel_errors(params)
    return f"  layer rel L2: u {float(eu):.2e}  V {float(eV):.2e}"

# ---------------------------------------------------------------- training
def train_adam(params, key):
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=LR_PEAK, warmup_steps=WARMUP,
        decay_steps=N_ADAM, end_value=LR_END)
    opt = optax.adam(schedule)
    state = opt.init(params)

    @jax.jit
    def step(params, state, key):
        xy_in = sample_interior(key, N_IN_ADAM)
        loss, grads = jax.value_and_grad(loss_fn)(params, xy_in)
        updates, state = opt.update(grads, state)
        return optax.apply_updates(params, updates), state, loss

    for i in range(N_ADAM):
        key, sub = jax.random.split(key)
        params, state, loss = step(params, state, sub)
        if i % 1000 == 0:
            print(f"  adam {i:6d}  lr {float(schedule(i)):.2e}  loss {float(loss):.3e}{err_str(params)}")
    return params, key

def train_ssbroyden(params, key):
    key, sub = jax.random.split(key)
    xy_fixed = sample_interior(sub, N_IN_FIXED)
    solver = optx.SSBroyden(rtol=1e-10, atol=1e-10)
    for c in range(N_CHUNKS):      # chunks only to print progress; each restarts the Hessian approx.
        sol = optx.minimise(loss_fn, solver, params, args=xy_fixed,
                            max_steps=STEPS_PER_CHUNK, throw=False)
        params = sol.value
        print(f"  ssbroyden {c + 1:3d}/{N_CHUNKS}  steps {int(sol.stats['num_steps']):5d}"
              f"  loss {float(loss_fn(params, xy_fixed)):.3e}{err_str(params)}")
        if sol.result == optx.RESULTS.successful:
            print("  converged")
            break
    return params

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    key, sub = jax.random.split(key)
    n_feat = 4 if USE_SQRT_FEATURES else 2
    params = init_params(sub, [n_feat, 50, 50, 50, 50, 3])   # SSBroyden: dense Hessian, keep small

    params, key = train_adam(params, key)
    params = train_ssbroyden(params, key)
    print("FINAL" + err_str(params))

    # ------------------------------------------------------------ evaluate and save
    xs = np.linspace(-XUP, XEND, 241)
    Ys = YMAX * np.linspace(0.0, 1.0, 301) ** 2
    X, Y = np.meshgrid(xs, Ys)
    q = np.array(jax.vmap(net_out, in_axes=(None, 0))(
        params, jnp.array(np.stack([X.ravel(), Y.ravel()], axis=1))))
    u, V, P = (q[:, k].reshape(X.shape) for k in range(3))
    plate = X > 0.0
    ub, Vb = np.full_like(u, np.nan), np.full_like(V, np.nan)
    ub[plate], Vb[plate] = blasius_uV(X[plate], Y[plate])

    xw = np.linspace(0.02, 1.0, 100)
    dudY = jax.vmap(lambda p: jax.grad(lambda z: net_out(params, z)[0])(p)[1])(
        jnp.array(np.stack([xw, np.zeros_like(xw)], axis=1)))
    cf = 2.0 * np.array(dudY) * np.sqrt(xw)                  # c_f sqrt(Re_x), Blasius 0.664

    np.savez("flatplate_solution.npz", x=X, Y=Y, u=u, V=V, P=P, u_blasius=ub, V_blasius=Vb,
             xw=xw, cf_sqrt_Rex=cf, Re=RE)
    np.savez("flatplate_params.npz", **{f"{n}{i}": np.array(a)
             for i, (W, b) in enumerate(params) for n, a in (("W", W), ("b", b))})

    # ------------------------------------------------------------ plots
    fig, axs = plt.subplots(3, 3, figsize=(16, 12))

    def show(ax, Z, title, vmin=None, vmax=None, cmap="RdBu_r"):
        m = ax.pcolormesh(X, Y, Z, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        fig.colorbar(m, ax=ax)
        ax.set(title=title, xlabel="x", ylabel="Y", ylim=(0, YPLOT))
        ax.axvline(0.0, color="k", lw=0.5)
        ax.axvline(1.0, color="gray", ls=":", lw=1.0)

    show(axs[0, 0], u, "u  PINN", 0, 1, "viridis")
    show(axs[0, 1], ub, "u  Blasius", 0, 1, "viridis")
    show(axs[0, 2], np.abs(u - ub), "|u - u_Blasius|", cmap="magma")
    show(axs[1, 0], V, "V  PINN")
    show(axs[1, 1], Vb, "V  Blasius")
    show(axs[1, 2], np.abs(V - Vb), "|V - V_Blasius|", cmap="magma")
    show(axs[2, 0], P, "P  PINN")

    ax = axs[2, 1]
    Yd = np.linspace(0.0, YMAX, 400)
    for xs_, c in zip([0.25, 0.5, 0.75, 1.0], ["C0", "C1", "C2", "C3"]):
        qd = np.array(jax.vmap(net_out, in_axes=(None, 0))(
            params, jnp.array(np.stack([np.full_like(Yd, xs_), Yd], axis=1))))
        ax.plot(Yd / np.sqrt(xs_), qd[:, 0], c + "o", ms=2, label=f"PINN x={xs_}")
    ax.plot(ETA, FP, "k-", lw=1.5, label="Blasius")
    ax.set(xlim=(0, 8), xlabel="eta", ylabel="u", title="similarity collapse")
    ax.legend(fontsize=8)

    ax = axs[2, 2]
    ax.plot(xw, cf, "r-", label="PINN")
    ax.axhline(2 * FPP[0], color="k", ls="--", label=f"Blasius {2 * FPP[0]:.3f}")
    ax.set(xlabel="x", ylabel="c_f sqrt(Re_x)", title="skin friction", ylim=(0, 1.5))
    ax.legend()

    fig.suptitle(f"Flat plate, Re = {RE:g}: PINN vs Blasius", y=0.995)
    fig.tight_layout()
    fig.savefig("flatplate_fields.png", dpi=150)
    print("wrote flatplate_fields.png, flatplate_solution.npz, flatplate_params.npz")
