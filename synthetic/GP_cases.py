# %%
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
from scipy.stats import qmc
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Sample a GP prior function


def sample_gp_function(dim, kernel, X=None, n_points=1000, random_state=None):
    rng = np.random.default_rng(random_state)
    if X is None:
        X = rng.uniform(0, 1, size=(n_points, dim))
    gp = GaussianProcessRegressor(kernel=kernel, random_state=random_state)
    y = rng.multivariate_normal(
        np.zeros(n_points), kernel(X), size=1).flatten()
    return X, y

# Generate objective and constraint samples


def generate_objective_and_constraint(dim, kernel, random_state=None):
    X, f = sample_gp_function(dim, kernel, random_state=random_state)
    _, c = sample_gp_function(dim, kernel, X, random_state=(
        None if random_state is None else random_state+1))

    print(
        f"Sampling Done for true function: {kernel}, dim={dim}, length_scale={kernel.length_scale}")

    feas_idx = np.where(c <= 0)[0]
    if len(feas_idx) > 0:
        f_star = np.min(f[feas_idx])
        x_star = X[feas_idx][np.argmin(f[feas_idx])]
        print("best feasible objective:", f_star)
        print("best feasible x:", x_star)
    else:
        f_star = np.max(f)

    if dim == 2:  # only plot in 2D
        # Create a grid
        grid_x, grid_y = np.meshgrid(
            np.linspace(0, 1, 50),
            np.linspace(0, 1, 50)
        )
        from scipy.interpolate import griddata
        # Interpolate f and c onto the grid
        f_grid = griddata(X, f, (grid_x, grid_y), method='cubic')
        c_grid = griddata(X, c, (grid_x, grid_y), method='cubic')

        plt.contourf(grid_x, grid_y, f_grid, cmap='viridis')
        plt.title("GP Sample Function in 2D")
        plt.colorbar()
        plt.plot(x_star[0], x_star[1], marker='*',
                 color='black', markersize=10)

        infeasible_mask = (c_grid > 0).astype(float)
        plt.contourf(grid_x, grid_y, infeasible_mask, levels=[
                     0.5, 1.5], colors='none', hatches=['//'])
        plt.contour(grid_x, grid_y, c_grid, levels=[
                    0], linewidth=1, colors='black', linestyles='-', label='Constraint Boundary')
        plt.show()

        plt.contourf(grid_x, grid_y, c_grid, cmap='coolwarm')
        plt.colorbar()
        plt.title("GP Sample Constraint Function in 2D")
        plt.contourf(grid_x, grid_y, infeasible_mask, levels=[
                     0.5, 1.5], colors='none', hatches=['//'])
        plt.contour(grid_x, grid_y, c_grid, levels=[
                    0], linewidth=1, colors='black', linestyles='-', label='Constraint Boundary')
        plt.show()

    return X, f, c, f_star

# Fit surrogate GP


def fit_surrogate(obs_X, obs_y, kernel):
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
    gp.fit(obs_X, obs_y)
    return gp

# Expected Improvement at x (for minimization)


def expected_improvement(mu, sigma, f_best):
    z = (f_best - mu) / sigma
    return sigma * (z * norm.cdf(z) + norm.pdf(z))

# Constrained EI acquisition


def cei_acquisition(x, gp_obj, gp_con, f_best):
    x = x.reshape(1, -1)
    mu_f, sigma_f = gp_obj.predict(x, return_std=True)
    mu_c, sigma_c = gp_con.predict(x, return_std=True)
    ei = expected_improvement(mu_f[0], sigma_f[0], f_best)
    # Probability constraint ≤ 0
    pf = norm.cdf((0 - mu_c[0]) / sigma_c[0])
    return ei * pf

# Optimize CEI over domain [0,1]^d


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


def run_cei(dim, kernel_func, n_init=5, n_iter=100, macro_rep=10, seed=0):

    # generate true synthetic function
    Xtrue, ftrue, ctrue, f_star = generate_objective_and_constraint(
        dim, kernel_func, random_state=seed)

    # wrapper true f and c via interpolation
    import sklearn.neighbors as nn
    neigh_f = nn.KNeighborsRegressor(n_neighbors=1).fit(Xtrue, ftrue)
    neigh_c = nn.KNeighborsRegressor(n_neighbors=1).fit(Xtrue, ctrue)

    history_all = []
    for index in range(macro_rep):
        # initial random samples
        sampler = qmc.LatinHypercube(d=dim, seed=seed + index)
        X_obs = sampler.random(n=n_init)  # shape (n_init, dim)
        # Optionally scramble/uniformize:
        X_obs = qmc.scale(X_obs, l_bounds=np.zeros(dim), u_bounds=np.ones(dim))
        y_obs = neigh_f.predict(X_obs)
        c_obs = neigh_c.predict(X_obs)

        # BO loop
        history = []
        for t in range(n_iter):
            # fit surrogates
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
            y_next = neigh_f.predict(x_next.reshape(1, -1))[0]
            c_next = neigh_c.predict(x_next.reshape(1, -1))[0]

            # observe
            X_obs = np.vstack([X_obs, x_next])
            y_obs = np.append(y_obs, y_next)
            c_obs = np.append(c_obs, c_next)

        print(X_obs.shape)
        history_all.append(np.array(history))
    return np.array(history_all), f_star


# %%
def plot_hist(hist, f_star, n_iter, dim, kernel_name):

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

    # plt.figure(figsize=(10, 5))
    plt.figure(figsize=(5, 5))
    sns.lineplot(data=df, x='Iteration', y='Simple Regret')
    plt.xlabel('Iteration t')
    plt.ylabel('Simple regret')
    plt.title('simple regret vs iteration')
    plt.savefig(
        f"figure/GP_{kernel_name}_{dim}_{n_init}_{n_iter}_lineplot.png", dpi=300)
    plt.show()

    plt.figure(figsize=(5, 5))
    plt.loglog(t, r, 'k.-')
    plt.xlabel('Iteration t (log scale)')
    plt.ylabel('Simple regret (log scale)', labelpad=10)
    plt.title('log(simple regret) vs log(iteration)')
    plt.grid(True, which='both', ls='--')
    plt.xticks([1, 10, 20, 50], [1, 10, 20, 50])
    plt.tight_layout()
    plt.savefig(
        f"figure/GP_{kernel_name}_{dim}_{n_init}_{n_iter}.png", dpi=300)
    plt.show()


# %%
n_iter = 50
n_init = 20
macro_rep = 100
dim = 2
for kernel_func, kernel_name in [(Matern(length_scale=0.2, nu=2.5), "Matern")]:
    hist, f_star = run_cei(dim, kernel_func=kernel_func,
                           n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter, dim, kernel_name)

# %%
n_iter = 50
n_init = 40
macro_rep = 100
dim = 4
for kernel_func, kernel_name in [(Matern(length_scale=0.2, nu=2.5), "Matern")]:
    hist, f_star = run_cei(dim, kernel_func=kernel_func,
                           n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=16)
    plot_hist(hist, f_star, n_iter, dim, kernel_name)


# %%
n_iter = 50
n_init = 20
macro_rep = 100
dim = 2
for kernel_func, kernel_name in [(RBF(length_scale=0.2), "SE")]:
    hist, f_star = run_cei(dim, kernel_func=kernel_func,
                           n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=2)
    plot_hist(hist, f_star, n_iter, dim, kernel_name)

# %%
n_iter = 50
n_init = 40
macro_rep = 100
dim = 4
for kernel_func, kernel_name in [(RBF(length_scale=0.2), "SE")]:
    hist, f_star = run_cei(dim, kernel_func=kernel_func,
                           n_init=n_init, n_iter=n_iter, macro_rep=macro_rep, seed=0)
    plot_hist(hist, f_star, n_iter, dim, kernel_name)

# %%
