"""
benchmark_mcmc.py
Runs a benchmark MCMC sampler (using emcee) for parameter estimation of the heat equation.
This script uses a Kalman filter to evaluate the likelihood of the parameters given the data.
"""

import json
from pathlib import Path
from multiprocessing import Pool
import os

import numpy as np
import scipy.stats as stats
import scipy.sparse as scsparse
from scipy.spatial.distance import cdist
import skfem as fem
import emcee
from tqdm import tqdm
import matplotlib.pyplot as plt
import corner
import scienceplots

import heat_helpers as hh

plt.style.use('science')

DEBUGGING = True
SAVING = True

script_path = Path(__file__).resolve()
project_root = script_path.parent.parent.parent
config_path = script_path.parent / "predictive_config.json"
with open(config_path, 'r') as f:
    CONFIG = json.load(f)

data_path = project_root / "data" / "heat" / "heat_equation_data.npz"
data = np.load(data_path, allow_pickle=True)

PRED_PARAMS = CONFIG['predictive_parameters']
MODEL_PARAMS = PRED_PARAMS['model_parameters']
SAMPLER_SETTINGS = PRED_PARAMS['benchmark_sampler_settings']
PRIORS_CONFIG = MODEL_PARAMS['priors']

rng = np.random.default_rng(PRED_PARAMS["random_seed"])
N_WALKERS = SAMPLER_SETTINGS['nwalkers']
N_STEPS = SAMPLER_SETTINGS['nsteps']
PARAM_KEYS = list(PRIORS_CONFIG.keys()) # ['alpha', 'gamma', 'rho', 'ell', 'sigma']

N_X_CELLS = MODEL_PARAMS['space']['n_x_cells']
X_LEFT = MODEL_PARAMS['space']['x_left']
X_RIGHT = MODEL_PARAMS['space']['x_right']
N_T_CELLS = MODEL_PARAMS['time']['n_t_cells']
T_LEFT = MODEL_PARAMS['time']['t_left']
T_RIGHT = MODEL_PARAMS['time']['t_right']

output_filename = PRED_PARAMS['output_paths']['benchmark']
output_path = project_root / "results" / output_filename
output_path.parent.mkdir(parents=True, exist_ok=True)

obs_u = data['obs_u']
obs_spatial_coordinates = data['obs_spatial_coordinates']
obs_temporal_coordinates = data['obs_temporal_coordinates']

mesh, basis, pred_spatial_coordinates, boundary_indices = hh.setup_fem_space(MODEL_PARAMS['space'])
M_mat, K_mat = hh.assemble_fem_matrices(basis)

pred_temporal_coordinates = np.linspace(T_LEFT, T_RIGHT, N_T_CELLS)
dt = pred_temporal_coordinates[1] - pred_temporal_coordinates[0]

@fem.LinearForm
def unit_load_form(v, w):
    return 1.0 * v

L_VEC_UNIT_GAMMA = unit_load_form.assemble(basis)

def create_observation_operator(pred_coords, obs_coords):
    """Creates a matrix H that maps the full state to the observed points."""
    n_x, n_y = len(pred_coords), len(obs_coords)
    H = np.zeros((n_y, n_x))
    for i, obs_coord in enumerate(obs_coords):
        idx = np.argmin(np.abs(pred_coords - obs_coord))
        H[i, idx] = 1.0
    return H

def squared_exponential_kernel(x1, x2, rho, ell):
    """Computes the squared exponential kernel matrix."""
    dist_sq = cdist(x1, x2, 'sqeuclidean')
    return (rho**2) * np.exp(-0.5 * dist_sq / (ell**2))

H_mat = create_observation_operator(pred_spatial_coordinates.flatten(), obs_spatial_coordinates.flatten())

prior_dist = {
    key: stats.norm(loc=PRIORS_CONFIG[key]['loc'], scale=PRIORS_CONFIG[key]['scale'])
    for key in PARAM_KEYS
}

def get_observation_noise_cov(sigma, n_y):
    """Calculates the observation noise covariance matrix R."""
    return (sigma**2) * np.eye(n_y)

def run_kalman_filter_log_likelihood(log_theta):
    """
    Evaluates the log-likelihood of the observations using a Kalman filter.
    `log_theta` is an array of parameters in log-space to ensure positivity.
    """
    try:
        theta = np.exp(log_theta)
        param_dict = dict(zip(PARAM_KEYS, theta))
        alpha, gamma, rho, ell, sigma = (param_dict['alpha'], param_dict['gamma'],
                                         param_dict['rho'], param_dict['ell'], param_dict['sigma'])
        
        lhs_unmodified = M_mat + dt * alpha * K_mat
        lhs_modified = hh._apply_bcs_lhs(lhs_unmodified.tolil(), boundary_indices)
        lhs_inv = scsparse.linalg.inv(lhs_modified)

        Q_matrix = hh.get_process_noise_cov(pred_spatial_coordinates, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices)
        R_matrix = get_observation_noise_cov(sigma, H_mat.shape[0])
        load_vector = gamma * L_VEC_UNIT_GAMMA

        n_x = len(pred_spatial_coordinates)
        n_t = len(pred_temporal_coordinates)
        current_mu = np.zeros(n_x)
        current_cov = np.diag(np.zeros(n_x))

        obs_time_idx = 0 
        log_likelihood_contributions = []

        for i in range(1, n_t):
            pred_mu = hh.solve_time_step(
                prev_state=current_mu,
                alpha=alpha,
                dt=dt,
                load_vector=load_vector,
                M_mat=M_mat,
                K_mat=K_mat,
                boundary_indices=boundary_indices
            )

            pred_cov = lhs_inv @ M_mat @ current_cov @ M_mat.T @ lhs_inv.T + Q_matrix

            current_mu = pred_mu
            current_cov = pred_cov

            if (obs_time_idx < len(obs_temporal_coordinates) and pred_temporal_coordinates[i] >= obs_temporal_coordinates[obs_time_idx]):
                y_obs = obs_u[obs_time_idx, :]
                innovation = y_obs - H_mat @ pred_mu
                innovation_cov = H_mat @ pred_cov @ H_mat.T + R_matrix

                ll_contribution = stats.multivariate_normal.logpdf(
                    y_obs, mean=(H_mat @ pred_mu), cov=innovation_cov
                )
                log_likelihood_contributions.append(ll_contribution)
                K_gain = pred_cov @ H_mat.T @ np.linalg.inv(innovation_cov)
                current_mu = pred_mu + K_gain @ innovation
                I = np.eye(n_x)
                current_cov = (I - K_gain @ H_mat) @ pred_cov

                obs_time_idx += 1

        log_likelihood_sum = np.sum(log_likelihood_contributions)

        if not np.isfinite(log_likelihood_sum):
            return -np.inf

        return log_likelihood_sum

    except (np.linalg.LinAlgError, ValueError):
        return -np.inf

def log_prior(log_theta):
    """Calculates the log-prior probability for a set of log-parameters."""
    return sum(prior_dist[key].logpdf(val) for key, val in zip(PARAM_KEYS, log_theta))

def log_posterior(log_theta):
    """Calculates the log-posterior probability (unnormalized)."""

    lp = log_prior(log_theta)
    if not np.isfinite(lp):
        return -np.inf
    
    ll = run_kalman_filter_log_likelihood(log_theta)
    return lp + ll

def run_kalman_forward_pass(log_theta):
    """
    Runs the Kalman filter forward for a single, fixed theta vector.
    Unlike the likelihood function, this stores and returns the full trajectory.
    """
    # unpack parameters
    theta = np.exp(log_theta)
    param_dict = dict(zip(PARAM_KEYS, theta))
    alpha, gamma, rho, ell, sigma = (param_dict.get(k) for k in PARAM_KEYS)
    
    # for fixed theta, the noise matrices are fixed, we build once outside of loop
    Q_matrix = hh.get_process_noise_cov(
        pred_spatial_coordinates, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices
    )
    R_matrix = (sigma**2) * np.eye(H_mat.shape[0])
    load_vector = gamma * L_VEC_UNIT_GAMMA

    # pre allocation of arrays
    n_x = len(pred_spatial_coordinates)
    n_t = len(pred_temporal_coordinates)
    current_mu = np.zeros(n_x)
    current_cov = np.diag(np.zeros(n_x))
    
    mean_trajectory = np.zeros((n_t, n_x))
    cov_trajectory = np.zeros((n_t, n_x, n_x))
    mean_trajectory[0, :] = current_mu
    cov_trajectory[0, :, :] = current_cov

    lhs_unmodified = M_mat + dt * alpha * K_mat
    lhs_modified = hh._apply_bcs_lhs(lhs_unmodified, boundary_indices)
    lhs_inv = scsparse.linalg.inv(lhs_modified)

    obs_time_idx = 0
    for k in range(1, n_t):
        # forward step for prediction
        pred_mu = hh.solve_time_step(current_mu, alpha, dt, load_vector, M_mat, K_mat, boundary_indices)

        pred_cov = lhs_inv @ M_mat @ current_cov @ M_mat.T @ lhs_inv.T + Q_matrix

        current_mu = pred_mu
        current_cov = pred_cov
        
        if (obs_time_idx < len(obs_temporal_coordinates) and pred_temporal_coordinates[k] >= obs_temporal_coordinates[obs_time_idx]):
            y_obs = obs_u[obs_time_idx, :]
            innovation = y_obs - H_mat @ pred_mu
            innovation_cov = H_mat @ pred_cov @ H_mat.T + R_matrix
            K_gain = pred_cov @ H_mat.T @ np.linalg.inv(innovation_cov)
            
            current_mu = pred_mu + K_gain @ innovation
            I = np.eye(n_x)
            current_cov = (I - K_gain @ H_mat) @ pred_cov
            obs_time_idx += 1
            
        mean_trajectory[k, :] = current_mu
        cov_trajectory[k, :, :] = current_cov
        
    return mean_trajectory, cov_trajectory


def main():
    """Main function to set up and run the MCMC sampler."""
    print("Initializing MCMC walkers from the prior...")

    # the below will draw initial locations until they are valid
    n_dim = len(PARAM_KEYS)
    initial_pos = np.zeros((N_WALKERS, n_dim))
    for i, key in enumerate(PARAM_KEYS):
        initial_pos[:, i] = prior_dist[key].rvs(size=N_WALKERS, random_state=rng) # set \theta^0 to draw from prior
    
    n_invalid = np.sum(~np.isfinite([log_posterior(p) for p in initial_pos]))
    while n_invalid > 0:
        print(f"Re-sampling {n_invalid} invalid initial walkers...")
        for i in range(N_WALKERS):
            if not np.isfinite(log_posterior(initial_pos[i])):
                for j, key in enumerate(PARAM_KEYS):
                    initial_pos[i, j] = prior_dist[key].rvs(random_state=rng)
        n_invalid = np.sum(~np.isfinite([log_posterior(p) for p in initial_pos]))
    print("All walkers initialized successfully.")

    # setting up parallelisation
    n_cores = os.cpu_count()
    print(f"Starting MCMC run using {n_cores} cores.")
    print(f"Running with {N_WALKERS} walkers for {N_STEPS} steps...")
    
    # running benchmark
    with Pool(processes=n_cores) as pool:
        sampler = emcee.EnsembleSampler(N_WALKERS, n_dim, log_posterior, pool=pool)
        sampler.run_mcmc(initial_pos, N_STEPS, progress=True)

    print("MCMC run complete.")

    if DEBUGGING:
        dgp_full_config = json.loads(str(data['config']))
        dgp_params = dgp_full_config['dgp_params']
        obs_params = dgp_full_config['obs_params']

        true_params_map = {
            'alpha': dgp_params.get('alpha'),
            'gamma': dgp_params.get('gamma'),
            'sigma': obs_params.get('sigma_n')
        }

        truths_log = [np.log(true_params_map.get(key)) if true_params_map.get(key) is not None else None for key in PARAM_KEYS]

        # burnin = N_STEPS // 4
        # flat_samples = sampler.get_chain(discard=burnin, flat=True)

        flat_samples = sampler.get_chain(flat=True)

        print("Calculating optimal state estimate using posterior median parameters...")
        optimal_log_theta = np.median(flat_samples, axis=0)
        optimal_mean_trajectory, optimal_cov_trajectory = run_kalman_forward_pass(optimal_log_theta)

        print(f"Plotting corner plot with {flat_samples.shape[0]} samples (after burn-in)...")
        
        corner.corner(
            flat_samples,
            labels=PARAM_KEYS,
            truths=truths_log, 
            show_titles=True
        )
        plt.suptitle("MCMC Posterior Distributions (in log-space)", fontsize=16, y=1.0)
        plt.show()

        chain = sampler.get_chain()
        n_dim = len(PARAM_KEYS)
        fig, axes = plt.subplots(n_dim, 1, figsize=(12, 2 * n_dim), sharex=True)
        for i in range(n_dim):
            ax = axes[i]
            ax.plot(chain[:, :, i], alpha=0.4)
            ax.set_ylabel(PARAM_KEYS[i])
            if truths_log[i] is not None:
                ax.axhline(truths_log[i], color='r', linestyle='--', label='True Value')
            ax.legend(loc='upper right')

        axes[-1].set_xlabel("Step Number")
        plt.tight_layout()
        plt.show()

        print("Generating final state estimate plot...")
        final_mean = optimal_mean_trajectory[-1, :]
        final_cov = optimal_cov_trajectory[-1, :, :]
        final_std_dev = np.sqrt(np.diag(final_cov))
        
        true_final_state = data['dgp_u'][-1, :]
        true_spatial_coords = data['dgp_spatial_coordinates'].flatten()

        plt.figure(figsize=(10, 6))
        plt.plot(pred_spatial_coordinates, final_mean, label='Optimal State Estimate (Mean)', color='b')
        plt.fill_between(
            pred_spatial_coordinates.flatten(),
            final_mean - 2 * final_std_dev,
            final_mean + 2 * final_std_dev,
            color='b',
            alpha=0.2,
            label='95% Confidence Interval'
        )
        plt.plot(true_spatial_coords, true_final_state, 'r--', label='True Final State (DGP)')
        plt.title('Final State Estimate (t=1.0) with Uncertainty')
        plt.xlabel('Spatial Coordinate (x)')
        plt.ylabel('State Value (u)')
        plt.legend()
        plt.grid(True, linestyle=':')
        plt.show()

    if SAVING:
        print(f"Saving samples and metadata to {output_path}...")
        np.savez_compressed(
            output_path,
            samples=sampler.get_chain(),
            log_prob=sampler.get_log_prob(),
            acceptance_fraction=sampler.acceptance_fraction,
            param_keys=PARAM_KEYS,
            optimal_mean_trajectory=optimal_mean_trajectory,
            optimal_cov_trajectory=optimal_cov_trajectory,
            predictive_config_str=json.dumps(CONFIG)
        )
        print("Save complete. Done.")

if __name__ == "__main__":
    main()