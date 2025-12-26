# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.stats import norm, qmc
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
import warnings
warnings.filterwarnings("ignore")

# ————— RKHS-based function sampling


def se_kernel(X1, X2, length_scale=0.2):
    sq = cdist(X1, X2, 'sqeuclidean')
    return np.exp(-0.5 * sq / length_scale**2)


def matern_kernel(X1, X2, length_scale=0.2, nu=2.5):
    kern = Matern(length_scale=length_scale, nu=nu)
    return kern(X1, X2)


def sample_rkhs_function(dim, kernel_func, n_basis=10, length_scale=0.2, random_state=None):
    rng = np.random.default_rng(random_state)
    Xb = rng.uniform(0, 1, (n_basis, dim))
    alpha = rng.normal(0, 1, (n_basis,))

    def f(x):
        x = np.atleast_2d(x)
        K = kernel_func(x, Xb, length_scale=length_scale)
        return K @ alpha
    return f


def generate_rkhs_objective_and_constraint(dim, kernel_dist, seed=None):

    f_obj = sample_rkhs_function(dim, kernel_dist,  random_state=seed)
    f_con = sample_rkhs_function(dim, kernel_dist,  random_state=seed+1)

    print(f"Generated RKHS functions with kernel: {kernel_dist}, dim={dim}")

    x_star, f_star, c_star = find_best_feasible(
        f_obj, f_con, dim, grid_per_dim=100)
    print("Feasible minimizer found at x =", x_star)
    print("Objective value f* =", f_star, "Constraint value c* =", c_star)

    if dim == 2:
        grid_x, grid_y = np.meshgrid(
            np.linspace(0, 1, 50), np.linspace(0, 1, 50))
        grid = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        values = f_obj(grid).reshape(grid_x.shape)
        con_values = f_con(grid).reshape(grid_x.shape)

        plt.contourf(grid_x, grid_y, values, cmap='viridis')
        plt.colorbar()
        plt.title("RKHS Function in 2D")
        plt.plot(x_star[0], x_star[1], marker='*',
                 color='black', markersize=10)

        # Overlay infeasible region (constraint > 0)
        infeasible_mask = (con_values > 0).astype(float)
        plt.contourf(grid_x, grid_y, infeasible_mask, levels=[
                     0.5, 1.5], colors='none', hatches=['//'])
        plt.contour(grid_x, grid_y, con_values, levels=[
                    0], linewidth=1, colors='black', linestyles='-', label='Constraint Boundary')
        plt.show()

        plt.contourf(grid_x, grid_y, con_values, cmap='coolwarm')
        plt.colorbar()
        plt.contourf(grid_x, grid_y, infeasible_mask, levels=[
                     0.5, 1.5], colors='none', hatches=['//'])
        plt.contour(grid_x, grid_y, con_values, levels=[
                    0], linewidth=1, colors='black', linestyles='-', label='Constraint Boundary')
        plt.title("RKHS Constraint Function in 2D")
        plt.show()

    return f_obj, f_con, x_star, f_star, c_star


# ————— Surrogate GP fitting
def fit_surrogate(obs_X, obs_y, kernel):
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
    gp.fit(obs_X, obs_y)
    return gp

# ————— Expected Improvement (EI) for minimization


def expected_improvement(mu, sigma, f_best):
    z = (f_best - mu) / sigma
    return sigma * (z * norm.cdf(z) + norm.pdf(z))

# ————— Constrained EI acquisition


def cei_acquisition(x, gp_obj, gp_con, f_best):
    x = x.reshape(1, -1)
    mu_f, sigma_f = gp_obj.predict(x, return_std=True)
    mu_c, sigma_c = gp_con.predict(x, return_std=True)
    ei = expected_improvement(mu_f[0], sigma_f[0], f_best)
    # Probability constraint ≤ 0
    pf = norm.cdf((0 - mu_c[0]) / sigma_c[0])
    return ei * pf

# ————— Acquisition optimizer


def propose_next(gp_obj, gp_con, f_best, dim, n_restarts=5):
    best_x, best_val = None, -np.inf
    for _ in range(n_restarts):
        x0 = np.random.rand(dim)
        res = minimize(lambda xx: -cei_acquisition(xx, gp_obj, gp_con, f_best),
                       x0, bounds=[(0, 1)]*dim, method='L-BFGS-B')
        if not res.success:
            continue
        val = -res.fun
        if val > best_val:
            best_x, best_val = res.x, val
    return best_x


def find_best_feasible(f_obj, f_con, dim, grid_per_dim=50):
    # Create uniform grid in [0,1]^d
    lin = np.linspace(0, 1, grid_per_dim)
    mesh = np.meshgrid(*([lin] * dim))
    grid = np.vstack([m.ravel() for m in mesh]).T  # shape (N, dim)

    f_vals = f_obj(grid)
    c_vals = f_con(grid)

    feas_idx = np.where(c_vals <= 0)[0]
    if len(feas_idx) > 0:
        best_idx = feas_idx[np.argmin(f_vals[feas_idx])]
    else:
        best_idx = np.argmin(f_vals)

    x_best = grid[best_idx]
    f_best = f_vals[best_idx]
    c_best = c_vals[best_idx]
    return x_best, f_best, c_best

# ————— Main CEI loop using RKHS-generated f and c


def run_cei_rkhs(dim, kernel_dist, kernel_func,
                 n_init=20, n_iter=100, macro_rep=10, seed=0):

    f_obj, f_con, x_star, f_star, c_star = generate_rkhs_objective_and_constraint(
        dim, kernel_dist, seed)

    history_all = []
    for index in range(macro_rep):

        # initial random samples
        sampler = qmc.LatinHypercube(d=dim, seed=seed + index)
        X_obs = sampler.random(n=n_init)  # shape (n_init, dim)
        # Optionally scramble/uniformize:
        X_obs = qmc.scale(X_obs, l_bounds=np.zeros(dim), u_bounds=np.ones(dim))
        y_obs = f_obj(X_obs)
        c_obs = f_con(X_obs)

        history = []  # track best feasible objective
        for t in range(n_iter):
            gp_f = fit_surrogate(X_obs, y_obs, kernel_func)
            gp_c = fit_surrogate(X_obs, c_obs, kernel_func)
            # current best feasible
            feas_idx = np.where(c_obs <= 0)[0]
            if len(feas_idx) > 0:
                f_best = np.min(y_obs[feas_idx])
            else:
                f_best = np.min(y_obs)
                print("No feasible points found, using best observed value:", f_best)
            history.append(f_best)
            # print progress
            if (t + 1) % 10 == 0 or t == n_iter-1:
                print(
                    f"Macro Rep {index+1}, Iteration {t+1}, Best feasible objective: {f_best:.4f}")

            # propose
            x_next = propose_next(gp_f, gp_c, f_best, dim)
            y_next = f_obj(x_next)
            c_next = f_con(x_next)

            # observe
            X_obs = np.vstack([X_obs, x_next])
            y_obs = np.append(y_obs, y_next)
            c_obs = np.append(c_obs, c_next)

        print(X_obs.shape)
        history_all.append(np.array(history))

    return np.array(history_all), f_star

# %%


def plot_hist(hist, f_star, n_iter):

    import seaborn as sns
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    simple_regret = hist - f_star
    df = pd.DataFrame({
        'Iteration': np.tile(np.arange(1, hist.shape[1] + 1), hist.shape[0]),
        'Simple Regret': simple_regret.flatten(),
    })

    t = np.arange(1, n_iter+1)
    r = simple_regret.mean(axis=0)

    plt.figure(figsize=(5, 5))
    sns.lineplot(data=df, x='Iteration', y='Simple Regret')
    plt.xlabel('Iteration t')
    plt.ylabel('Simple regret')
    plt.title('simple regret vs iteration')
    plt.savefig(
        f"figure/RKSH_{kernel_name}_{dim}_{n_init}_{n_iter}_lineplot.png", dpi=300)
    plt.show()

    plt.figure(figsize=(5, 5))
    plt.loglog(t, r, 'k.-')
    plt.xlabel('Iteration t (log scale)')
    plt.ylabel('Simple regret (log scale)')
    plt.title('log(simple regret) vs log(iteration)')
    plt.grid(True, which='both', ls='--')
    plt.xticks([1, 10, 20, 50], [1, 10, 20, 50])
    plt.tight_layout()
    plt.savefig(
        f"figure/RKSH_{kernel_name}_{dim}_{n_init}_{n_iter}.png", dpi=300)
    plt.show()


# %%
n_iter = 50
n_init = 20
macro_rep = 100
dim = 2
for kernel_dist, kernel_func, kernel_name in [(se_kernel, RBF(length_scale=0.2), "SE")]:
    hist, f_star = run_cei_rkhs(dim, kernel_dist=kernel_dist, kernel_func=kernel_func,
                                n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter)

# %%
n_iter = 50
n_init = 40
macro_rep = 100
dim = 4
for kernel_dist, kernel_func, kernel_name in [(se_kernel, RBF(length_scale=0.2), "SE")]:
    hist, f_star = run_cei_rkhs(dim, kernel_dist=kernel_dist, kernel_func=kernel_func,
                                n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter)

# %%
n_iter = 50
n_init = 20
macro_rep = 100
dim = 2
for kernel_dist, kernel_func, kernel_name in [(matern_kernel, Matern(length_scale=0.2, nu=2.5), "Matern")]:
    hist, f_star = run_cei_rkhs(dim, kernel_dist=kernel_dist, kernel_func=kernel_func,
                                n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter)

# %%
n_iter = 50
n_init = 40
macro_rep = 100
dim = 4
for kernel_dist, kernel_func, kernel_name in [(matern_kernel, Matern(length_scale=0.2, nu=2.5),  "Matern")]:
    hist, f_star = run_cei_rkhs(dim, kernel_dist=kernel_dist, kernel_func=kernel_func,
                                n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter)
