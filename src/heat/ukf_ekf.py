# src/heat/ukf_ekf.py

"""
ukf_ekf.py
Runs an NHF for parameter and state estimation of the heat equation.
It uses an Unscented Transform for the parameters (UKF-like) and an Extended
Kalman Filter (EKF) for the state dynamics at each parameter sample.
"""

import json
from pathlib import Path
import numpy as np
import scipy.stats as stats
import skfem as fem
from scipy.special import logsumexp
from tqdm import tqdm
import matplotlib.pyplot as plt
import corner

import heat_helpers as hh

DEBUGGING = True

# as before, read in what must be read in
script_path = Path(__file__).resolve()
project_root = script_path.parent.parent.parent
config_path = script_path.parent / "predictive_config.json"
with open(config_path, 'r') as f:
    CONFIG = json.load(f)

data_path = project_root / "data" / "heat" / "heat_equation_data.npz"
data = np.load(data_path, allow_pickle=True)

PRED_PARAMS = CONFIG['predictive_parameters']
MODEL_PARAMS = PRED_PARAMS['model_parameters']
SAMPLER_SETTINGS = PRED_PARAMS['ukf_ekf_sampler_settings']
PRIORS_CONFIG = MODEL_PARAMS['priors']

PARAM_KEYS = list(PRIORS_CONFIG.keys())
N_THETA = len(PARAM_KEYS)
LAMBDA_THRESH = SAMPLER_SETTINGS['lambda_threshold']

output_filename = PRED_PARAMS['output_paths']['ukf_ekf']
output_path = project_root / "results" / output_filename
output_path.parent.mkdir(parents=True, exist_ok=True)

obs_u = data['obs_u']
obs_spatial_coordinates = data['obs_spatial_coordinates']
obs_temporal_coordinates = data['obs_temporal_coordinates']

# setup fem spacetime
mesh, basis, pred_spatial_coordinates, boundary_indices = hh.setup_fem_space(MODEL_PARAMS['space'])
M_mat, K_mat = hh.assemble_fem_matrices(basis)
n_x = pred_spatial_coordinates.shape[0]

pred_temporal_coordinates = np.linspace(
    MODEL_PARAMS['time']['t_left'], MODEL_PARAMS['time']['t_right'], MODEL_PARAMS['time']['n_t_cells']
)
dt = pred_temporal_coordinates[1] - pred_temporal_coordinates[0]

@fem.LinearForm
def unit_load_form(v, w): return 1.0 * v
L_VEC_UNIT_GAMMA = unit_load_form.assemble(basis)

def create_observation_operator(pred_coords, obs_coords):
    n_pred, n_obs = len(pred_coords), len(obs_coords)
    H = np.zeros((n_obs, n_pred))
    for i, obs_coord in enumerate(obs_coords):
        idx = np.argmin(np.abs(pred_coords - obs_coord))
        H[i, idx] = 1.0
    return H
H_mat = create_observation_operator(pred_spatial_coordinates.flatten(), obs_spatial_coordinates.flatten())

def generate_sigma_points_ckf(mu, P):
    """
    Generates sigma points and weights according to the Cubature Kalman Filter (CKF) scheme.
    This is a specific instance of the Unscented Transform with alpha=1, beta=0, kappa=0.
    """
    # other schemes work, but this is nice I think, and seems to work a bit better than the unscaled unscented transform used by perez
    # we do waste a little bit of time and space because I still have the mean point, but its whatever, generality is good
    d_theta = len(mu)
    
    W_m = np.full(2 * d_theta + 1, 1.0 / (2.0 * d_theta))
    W_m[0] = 0.0 

    try:
        chol_factor = np.linalg.cholesky(d_theta * P)
    except np.linalg.LinAlgError:
        print("Warning: Covariance matrix not positive definite")

    sigma_points = np.zeros((2 * d_theta + 1, d_theta))
    sigma_points[0] = mu
    for i in range(d_theta):
        sigma_points[i + 1] = mu + chol_factor[:, i]
        sigma_points[d_theta + i + 1] = mu - chol_factor[:, i]
        
    return sigma_points, W_m

def generate_sigma_points_paper(mu, P):
    """
    Generates sigma points and weights according to the specified paper's formulas (kappa=1).
    Retained for experimental purposes.
    """
    d_theta = len(mu); kappa = 1.0
    W_m = np.full(2 * d_theta + 1, 1.0 / (2.0 * (d_theta + kappa))); W_m[0] = kappa / (d_theta + kappa)
    try:
        chol_factor = np.linalg.cholesky((d_theta + kappa) * P)
    except np.linalg.LinAlgError:
        print("Warning: Covariance matrix not positive definite. Using sqrtm as a fallback."); from scipy.linalg import sqrtm; chol_factor = sqrtm((d_theta + kappa) * P).real
    sigma_points = np.zeros((2 * d_theta + 1, d_theta)); sigma_points[0] = mu
    for i in range(d_theta):
        sigma_points[i + 1] = mu + chol_factor[:, i]; sigma_points[d_theta + i + 1] = mu - chol_factor[:, i]
    return sigma_points, W_m

def rerun_ekf_history(log_theta, y_hist_so_far, y_times_hist_so_far, mu_u_0, P_u_0):
    """
    Helper to re-run the EKF from t=0. Returns the full history AND the
    y_pred and innovation covariance from the final update step.
    """
    # initialise
    mu_u_current, P_u_current = mu_u_0, P_u_0
    mu_u_hist_local, P_u_hist_local = [mu_u_current], [P_u_current]
    
    # Initialize return values for the case of no observations
    final_y_pred, final_S = None, None

    # # Forget this
    # if len(y_hist_so_far) == 0:
    #     return mu_u_hist_local, P_u_hist_local, final_y_pred, final_S

    # current obs time pointer
    obs_time_ptr = 0
    # this function will only get called on observations, so its accurate to find the final obs time this way
    final_obs_time = y_times_hist_so_far[-1]
    # where in pred_temporal coords (index) is this final time?
    final_pred_step_idx = np.searchsorted(pred_temporal_coordinates, final_obs_time, side='left')

    # looping
    for k in range(1, final_pred_step_idx + 1):
        # 1. predict, always
        pred_mu_u, pred_P_u = hh.run_ekf_predict_step(
            mu_u_current, P_u_current, log_theta, M_mat, K_mat, L_VEC_UNIT_GAMMA, 
            pred_spatial_coordinates, dt, boundary_indices, PARAM_KEYS
        )
        mu_u_current, P_u_current = pred_mu_u, pred_P_u

        # 2. if we have an obs, update
        if (obs_time_ptr < len(y_times_hist_so_far) and pred_temporal_coordinates[k] >= y_times_hist_so_far[obs_time_ptr]):
            # get obs
            y_obs = y_hist_so_far[obs_time_ptr]
            sigma = np.exp(log_theta[PARAM_KEYS.index('sigma')])
            
            # This is the update we care about
            post_mu_u, post_P_u, y_pred, S = hh.run_ekf_update_step(
                mu_u_current, P_u_current, y_obs, H_mat, sigma
            )
            mu_u_current, P_u_current = post_mu_u, post_P_u
            
            # If this is the final observation, store its y_pred and S
            if obs_time_ptr == len(y_hist_so_far) - 1:
                final_y_pred = y_pred
                final_S = S
            
            obs_time_ptr += 1

        mu_u_hist_local.append(mu_u_current)
        P_u_hist_local.append(P_u_current)
        
    return mu_u_hist_local, P_u_hist_local, final_y_pred, final_S

    
def process_sigma_point_logic(args):
    """Processes a single sigma point's UPDATE step."""
    # unpack things
    j, theta_curr, theta_prev, pred_mu_u_j, pred_P_u_j, y_obs, obs_u_full_hist, obs_times_full_hist, obs_time_idx = args
    
    # Unpack the sigma parameter needed for the observation noise
    sigma_j = np.exp(theta_curr[PARAM_KEYS.index('sigma')])

    # if the difference is small...
    if np.linalg.norm(theta_curr - theta_prev) < LAMBDA_THRESH * np.linalg.norm(theta_prev):
        # ...perform an UPDATE based on the predicted state we already calculated
        post_mu_u, post_P_u, y_pred, S = hh.run_ekf_update_step(pred_mu_u_j, # current theta predicted mean
                                                                pred_P_u_j, # predicted cov
                                                                y_obs, # observation
                                                                H_mat, # obs operator
                                                                sigma_j) # measurement noise std. from theta
        # let the parent know that we only did a single step
        return j, y_pred, S, post_mu_u, post_P_u, (post_mu_u, post_P_u), "single_step"
    else: # if the difference is large
        # ...perform the expensive re-run of the entire history
        mu_u_hist_new, P_u_hist_new, y_pred, S = rerun_ekf_history(theta_curr, 
                                                                   obs_u_full_hist[:obs_time_idx+1], 
                                                                   obs_times_full_hist[:obs_time_idx+1],
                                                                   np.zeros(n_x), 
                                                                   np.diag(np.zeros(n_x)))
        post_mu_u, post_P_u = mu_u_hist_new[-1], P_u_hist_new[-1]
        
        # Now we can just return the values directly, no extra computation needed.
        return j, y_pred, S, post_mu_u, post_P_u, (mu_u_hist_new, P_u_hist_new), "rerun"

def main():
    print("Initializing UKF-EKF filter...")
    # initialisation step
    # create priors
    prior_means = [PRIORS_CONFIG[key]['loc'] for key in PARAM_KEYS]
    prior_vars = [PRIORS_CONFIG[key]['scale']**2 for key in PARAM_KEYS]
    mu_theta, P_theta = np.array(prior_means), np.diag(prior_vars)
    mu_u, P_u = np.zeros(n_x), np.diag(np.zeros(n_x))

    # initialise histories for saving
    mu_theta_hist, P_theta_hist = [mu_theta.copy()], [P_theta.copy()]
    mu_u_hist, P_u_hist = [mu_u.copy()], [P_u.copy()]

    # generate reference points \theta^i_1 and weights w^i_1
    generate_sigma_points = generate_sigma_points_ckf
    sigma_points_prev, W_m = generate_sigma_points(mu_theta, P_theta)
    M_sigma = len(sigma_points_prev)

    # each sigma point is getting its own (e)kf
    mu_u_histories = [[mu_u] for _ in range(M_sigma)]
    P_u_histories = [[P_u] for _ in range(M_sigma)]

    log_model_evidence = 0.0 # Initialize
    log_model_evidence_hist = [] # To store evolution
    rerun_rates = []
    rerun_times = []

    obs_time_idx = 0
    # sequential step
    # print("Starting UKF-EKF filtering...")
    # for k in tqdm(range(1, len(pred_temporal_coordinates)), desc="Time Steps"):
    print("Starting UKF-EKF filtering...")
    # Create the tqdm object so we can update it
    pbar = tqdm(range(1, len(pred_temporal_coordinates)), desc="Time Steps")
    
    # Initialize a dictionary to hold the metrics for the progress bar
    metrics = {"log_det_P": np.log(np.linalg.det(P_theta)), "rerun_rate": 0.0}

    for k in pbar:
        rerun_num = 0

        # generate new sigma points based off of whatever the theta distribution is
        # for the first timestep, this equality was already satisfied, and the points will be the same as generated earlier
        mu_theta_pred, P_theta_pred = mu_theta, P_theta
        sigma_points_curr, W_m = generate_sigma_points(mu_theta_pred, P_theta_pred)

        # now for every sigma point, if ||\theta_t - \theta_{t-1}|| < \lambda||\theta_{t-1}|| (so the new point isnt that far away), we proceed with the prediction step assuming that this small distance won't effect the history too much
        # ie. p(x_{t-1}|y_{1:t-1}, \theta_t) \simeq p(x_{t-1}|y_{1:t-1}, \theta_{t-1})
        # otherwise, we have to approximate p(x_t|y_{1:t-1}, \theta_t^i) all the way from the beginning, so starting a new (e)kf using initial state p(x_0) with \theta_t and placing that into place
        # importantly however, \theta only will change when an observation is made via the update step of the ukf
        # so, for each time step, we can start with the prediction for both the \theta and the state

        for j in range(M_sigma):
            # run (kf) predict step
            pred_mu_u, pred_P_u = hh.run_ekf_predict_step(
                mu_u_histories[j][-1], P_u_histories[j][-1], sigma_points_curr[j],
                M_mat, K_mat, L_VEC_UNIT_GAMMA, pred_spatial_coordinates, 
                dt, boundary_indices, PARAM_KEYS
            )
            # Append the predicted state to each sigma point's history.
            mu_u_histories[j].append(pred_mu_u)
            P_u_histories[j].append(pred_P_u)
        
        # Aggregate the predicted state via moment matching (using prior weights W_m)
        # This gives us p(u_k | y_{1:k-1})
        # in the off chance we have no observation, we need a predictive distribution to use for the state, and this moment matching formula is it
        # start by getting all the most recent means
        pred_mu_u_j = np.array([h[-1] for h in mu_u_histories])
        # the aggregate mean is just a weighted mean of means
        mu_u = np.sum(W_m[:, np.newaxis] * pred_mu_u_j, axis=0)
        # the covariance is going to the the weighted mean of the sum of the pred covariance and the second moment
        P_u = np.zeros((n_x, n_x))
        for j in range(M_sigma):
            pred_P_u_j = P_u_histories[j][-1]
            err = pred_mu_u_j[j] - mu_u
            P_u += W_m[j] * (pred_P_u_j + np.outer(err, err))
        P_u = (P_u + P_u.T) / 2.0
        
        # Store the predicted state for this time step.
        # If an observation occurs, this will be overwritten with the updated state.
        mu_theta_hist.append(mu_theta_pred.copy())
        P_theta_hist.append(P_theta_pred.copy())
        mu_u_hist.append(mu_u.copy())
        P_u_hist.append(P_u.copy())

        # now if we have an observation, then we must act on the history of the points        
        if (obs_time_idx < len(obs_temporal_coordinates) and pred_temporal_coordinates[k] >= obs_temporal_coordinates[obs_time_idx]):
            # find the current observation
            y_obs = obs_u[obs_time_idx]
            
            # pre allocation of various quantities            
            y_pred_j = np.zeros((M_sigma, len(y_obs)))
            S_j = np.zeros((M_sigma, len(y_obs), len(y_obs)))
            mu_u_post_j = np.zeros((M_sigma, n_x))
            P_u_post_j = np.zeros((M_sigma, n_x, n_x))
            
            # for all sigma points
            for j in range(M_sigma):
                # bundle an index, the current theta, the previous theta, the predictive state mean, the predictive state covariance,
                # the observation, all observations, the times of those observations, and the current observation we are up to
                # this information is needed for the potential rerun
                args = (j, sigma_points_curr[j], sigma_points_prev[j], 
                        mu_u_histories[j][-1], P_u_histories[j][-1], 
                        y_obs, 
                        obs_u,                 
                        obs_temporal_coordinates, 
                        obs_time_idx)
                
                # unpack what we fed into the proc
                _, res_y_pred, res_S, res_mu_u, res_P_u, history_data, mode = process_sigma_point_logic(args)
                
                # Store results for moment matching
                y_pred_j[j,:], S_j[j,:,:], mu_u_post_j[j,:], P_u_post_j[j,:,:] = res_y_pred, res_S, res_mu_u, res_P_u
                
                # Update the individual histories with the posterior from the EKF step
                if mode == "single_step":
                    mu_u_histories[j][-1] = history_data[0] # Overwrite prediction with posterior
                    P_u_histories[j][-1] = history_data[1]
                else: # "rerun"
                    rerun_num += 1
                    mu_u_histories[j] = history_data[0] # Replace entire history
                    P_u_histories[j] = history_data[1]

            if rerun_num > 0:
                rerun_rates.append(rerun_num / M_sigma)
                rerun_times.append(pred_temporal_coordinates[k])

            # step 2b, computing moments of inner and outer
            log_prior_weights = np.log(W_m + 1e-300)
            log_likelihoods = np.array([stats.multivariate_normal.logpdf(y_obs, mean=y_pred_j[i], cov=S_j[i], allow_singular=True) for i in range(M_sigma)])

            log_unnormalized_post_weights = log_prior_weights + log_likelihoods
            log_predictive_likelihood = logsumexp(log_unnormalized_post_weights)
            
            log_model_evidence += log_predictive_likelihood
            log_model_evidence_hist.append(log_model_evidence)
            # this is kinda the golden sauce. our original weights, from the UT are updated to a posterior weighting assisted by the likelihoods of the observation
            # ie. p(post) = p(ll) p(prior) / p(marginal ll)
            # \implies log(p(post)) = (log(p(ll)) + log(p(prior))) - log(p(marginal ll)) 
            log_post_weights = log_unnormalized_post_weights # log_prior_weights + log_likelihoods
            # these post weights are the normalised, true weights
            post_weights = np.exp(log_post_weights - logsumexp(log_post_weights))
            # theta mean is weighted mean
            mu_theta = np.sum(post_weights[:, np.newaxis] * sigma_points_curr, axis=0)
            # theta cov is weighted 2nd moment
            P_theta = np.zeros((N_THETA, N_THETA))
            for j in range(M_sigma):
                err = sigma_points_curr[j] - mu_theta
                P_theta += post_weights[j] * np.outer(err, err)
            P_theta = (P_theta + P_theta.T) / 2.0
            
            # this distribution integrates theta out
            mu_u = np.sum(post_weights[:, np.newaxis] * mu_u_post_j, axis=0)
            P_u = np.zeros((n_x, n_x))
            for j in range(M_sigma):
                err = mu_u_post_j[j] - mu_u
                P_u += post_weights[j] * (P_u_post_j[j] + np.outer(err, err))
            P_u = (P_u + P_u.T) / 2.0

            # Overwrite the last entry in the main history with the final UPDATED state
            mu_theta_hist[-1] = mu_theta.copy()
            P_theta_hist[-1] = P_theta.copy()
            mu_u_hist[-1] = mu_u.copy()
            P_u_hist[-1] = P_u.copy()
            
            sigma_points_prev = sigma_points_curr

            log_det_P = np.log(np.linalg.det(P_theta))
            
            # Update the metrics dictionary
            metrics["log_det_P"] = log_det_P
            metrics["rerun_rate"] = rerun_num / M_sigma
            
            # Set the postfix of the main progress bar
            pbar.set_postfix(metrics, refresh=True)

            obs_time_idx += 1

        
            
    print(f"\nUKF-EKF run complete. Saving results to {output_path}...")
    np.savez_compressed(
        output_path, 
        mu_theta_hist=np.array(mu_theta_hist), 
        P_theta_hist=np.array(P_theta_hist),
        mu_u_hist=np.array(mu_u_hist), 
        P_u_hist=np.array(P_u_hist), 
        rerun_rates = np.asarray(rerun_rates),
        rerun_times = np.asarray(rerun_times),
        log_evidence = np.asarray(log_model_evidence_hist),
        param_keys=PARAM_KEYS, 
        predictive_config_str=json.dumps(CONFIG))
    print("Save complete.")

    if DEBUGGING:
        print("Generating final diagnostic plots...")
        final_mu_theta = mu_theta_hist[-1]
        final_P_theta = P_theta_hist[-1]

        rng_plot = np.random.default_rng(PRED_PARAMS["random_seed"])
        posterior_samples = rng_plot.multivariate_normal(final_mu_theta, final_P_theta, size=5000)

        dgp_config = json.loads(str(data['config']))
        true_params_map = {
            'alpha': dgp_config['dgp_params'].get('alpha'),
            'gamma': dgp_config['dgp_params'].get('gamma'),
            'sigma': dgp_config['obs_params'].get('sigma_n')
        }
        truths_log = [np.log(true_params_map.get(k)) if true_params_map.get(k) is not None else None for k in PARAM_KEYS]

        corner.corner(
            posterior_samples,
            labels=PARAM_KEYS,
            truths=truths_log,
            show_titles=True,
            title_kwargs={"fontsize": 12}
        )
        plt.suptitle("UKF-EKF Final Parameter Posterior (in log-space)", fontsize=16, y=1.0)
        plt.show()

        final_mu_u = mu_u_hist[-1]
        final_P_u = P_u_hist[-1]
        final_std_dev_u = np.sqrt(np.diag(final_P_u))

        true_final_state = data['dgp_u'][-1, :]
        true_spatial_coords = data['dgp_spatial_coordinates'].flatten()

        plt.figure(figsize=(10, 6))
        plt.plot(pred_spatial_coordinates, final_mu_u, label='UKF-EKF State Estimate (Mean)', color='purple')
        plt.fill_between(
            pred_spatial_coordinates.flatten(),
            final_mu_u - 2 * final_std_dev_u,
            final_mu_u + 2 * final_std_dev_u,
            color='purple',
            alpha=0.2,
            label='95% Confidence Interval'
        )
        plt.plot(true_spatial_coords, true_final_state, 'r--', label='True Final State (DGP)')
        plt.title('UKF-EKF Final State Estimate (t=1.0) with Uncertainty')
        plt.xlabel('Spatial Coordinate (x)')
        plt.ylabel('State Value (u)')
        plt.legend()
        plt.grid(True, linestyle=':')
        plt.show()

        plt.plot(rerun_times, rerun_rates)
        plt.scatter(rerun_times, rerun_rates)
        plt.show()

        # plt.plot(pred_temporal_coordinates, log_model_evidence_hist)
        # plt.scatter(pred_temporal_coordinates, log_model_evidence_hist)
        # plt.show()

if __name__ == "__main__":
    main()