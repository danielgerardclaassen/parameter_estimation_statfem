"""
ukf_ekf_kdv.py
Runs a Non-linear Hybrid Filter (NHF) for parameter and state estimation of 
the KdV equation using a CKF for parameters and an EKF for the state.
"""
import json
import logging
from pathlib import Path

import numpy as np
import scipy.stats as stats
from scipy.special import logsumexp
from tqdm import tqdm

import kdv_helpers as kh 

def setup_logging(log_path):
    """Configures a logger to output to file and console."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    if logger.hasHandlers():
        logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode='w')
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

# --- 1. Configuration and Data Loading ---
print("Loading configuration and data...")

# Path Logic: Assumes structure project/src/kdv/this_script.py
script_path = Path(__file__).resolve()
project_root = script_path.parents[2] 

config_path = project_root / "src" / "kdv" / "kdv_predictive_config.json"
with open(config_path, 'r') as f: 
    CONFIG = json.load(f)

data_path = project_root / "data" / "kdv" / "kdv_cubic_data.npz"
data = np.load(data_path, allow_pickle=True)

PRED_PARAMS = CONFIG['predictive_parameters']
MODEL_PARAMS = PRED_PARAMS['model_parameters']
SAMPLER_SETTINGS = PRED_PARAMS['ukf_ekf_sampler_settings']
PRIORS_CONFIG = MODEL_PARAMS['priors']

PARAM_KEYS = list(PRIORS_CONFIG.keys())
N_THETA = len(PARAM_KEYS)
LAMBDA_THRESH = SAMPLER_SETTINGS['lambda_threshold']
INFLATION_FACTOR = SAMPLER_SETTINGS["inflation_factor"]
initial_eta = SAMPLER_SETTINGS['initial_eta']
final_eta = SAMPLER_SETTINGS['final_eta']
annealing_steps = SAMPLER_SETTINGS['annealing_steps']

output_path = project_root / "results" / "kdv" / PRED_PARAMS['output_paths']['ukf_ekf']
output_path.parent.mkdir(parents=True, exist_ok=True)

obs_u = data['obs_u']
obs_spatial_coords = data['obs_spatial_coordinates']
obs_temporal_coords = data['obs_temporal_coordinates']

# --- 2. FEM and Model Setup ---
print("Setting up FEM space and matrices...")
mesh, u_basis, v_basis, pred_spatial_coords = kh.setup_kdv_space(MODEL_PARAMS['space'])
matrices = kh.assemble_kdv_matrices(u_basis, v_basis)
n_x = pred_spatial_coords.shape[0]

pred_temporal_coords = np.linspace(MODEL_PARAMS['time']['t_start'], MODEL_PARAMS['time']['t_end'], MODEL_PARAMS['time']['n_t_cells'])
dt = pred_temporal_coords[1] - pred_temporal_coords[0]

def create_observation_operator(pred_coords, obs_coords):
    H = np.zeros((len(obs_coords), len(pred_coords)))
    for i, y in enumerate(obs_coords):
        H[i, np.argmin(np.abs(pred_coords - y))] = 1.0
    return H

H_mat = create_observation_operator(pred_spatial_coords.flatten(), obs_spatial_coords.flatten())

# --- 3. UKF / EKF Core Functions ---

def build_params_dict(log_theta, param_keys):
    params = dict(zip(param_keys, np.exp(log_theta)))
    params.update({'c': 0.0, 'nu': 0.0}) # Add fixed physical parameters
    return params

def generate_sigma_points_paper(mu, P):
    """
    Generates sigma points and weights (standard UKF with kappa=1).
    Guarantees non-negative weights.
    """
    d_theta = len(mu)
    kappa = 1.0
    lambda_ = kappa 
    
    W_m = np.full(2 * d_theta + 1, 0.5 / (d_theta + lambda_))
    W_m[0] = lambda_ / (d_theta + lambda_)
    
    try:
        chol_factor = np.linalg.cholesky((d_theta + lambda_) * P)
    except np.linalg.LinAlgError:
        print("Warning: Covariance matrix not positive definite. Using eigendecomposition fallback.")
        eigvals, eigvecs = np.linalg.eigh((d_theta + lambda_) * P)
        eigvals[eigvals < 0] = 1e-12
        chol_factor = eigvecs @ np.diag(np.sqrt(eigvals))

    sigma_points = np.zeros((2 * d_theta + 1, d_theta))
    sigma_points[0] = mu
    for i in range(d_theta):
        sigma_points[i + 1] = mu + chol_factor[:, i]
        sigma_points[d_theta + i + 1] = mu - chol_factor[:, i]
        
    return sigma_points, W_m

def rerun_ekf_history(log_theta, y_hist_so_far, y_times_hist_so_far, mu_u_0, P_u_0):
    """
    Re-runs the EKF from t=0 with robust history management.
    """
    logger = logging.getLogger()
    params = build_params_dict(log_theta, PARAM_KEYS)
    param_str = ", ".join([f"{k}={v:.3f}" for k, v in params.items() if k not in ['c', 'nu']])
    logger.info(f"--- RERUN_EKF_HISTORY CALLED with params: {param_str} ---")

    time_config = {'dt': dt}
    space_config = MODEL_PARAMS['space']
    solver_config = {'newton_tol': 1e-6, 'max_iters': 10}
    
    mu_u_curr = mu_u_0.copy()
    P_u_curr = P_u_0.copy()
    E_mat_init = kh.get_jacobian_E_mat(params, dt, mu_u_0, mu_u_0, matrices[0], matrices[1])
    jacobian_curr = E_mat_init.toarray()
    
    mu_u_hist_local = [mu_u_0.copy()]
    P_u_hist_local = [P_u_0.copy()]
    jacobian_hist_local = [jacobian_curr.copy()]

    # 1. Process all observations EXCEPT the last one.
    num_past_obs = len(y_hist_so_far) - 1
    last_processed_time = 0.0

    if num_past_obs > 0:
        past_obs_times = y_times_hist_so_far[:-1]
        final_past_obs_step_idx = np.searchsorted(pred_temporal_coords, past_obs_times[-1])
        
        obs_time_ptr = 0
        mu_u_before_pred = mu_u_0.copy()
        
        for k in range(1, final_past_obs_step_idx + 1):
            pred_mu_u, pred_P_u, jacobian_pred = kh.run_kdv_ekf_predict_step(
                mu_u_curr, P_u_curr, jacobian_curr, params,
                time_config, space_config, matrices, solver_config
            )
            assert np.all(np.isfinite(pred_mu_u)), "NaN in rerun predict (past)"
            
            mu_u_before_pred = mu_u_curr.copy()
            mu_u_curr, P_u_curr, jacobian_curr = pred_mu_u, pred_P_u, jacobian_pred

            if (obs_time_ptr < num_past_obs and pred_temporal_coords[k] >= past_obs_times[obs_time_ptr]):
                post_mu_u, post_P_u, _, _ = kh.run_kdv_ekf_update_step(
                    mu_u_curr, P_u_curr, y_hist_so_far[obs_time_ptr], H_mat, params['sigma']
                )
                assert np.all(np.isfinite(post_mu_u)), "NaN in rerun update (past)"

                mu_u_curr, P_u_curr = post_mu_u, post_P_u
                E_mat_post = kh.get_jacobian_E_mat(params, dt, mu_u_curr, mu_u_before_pred, matrices[0], matrices[1])
                jacobian_curr = E_mat_post.toarray()
                obs_time_ptr += 1

            mu_u_hist_local.append(mu_u_curr.copy())
            P_u_hist_local.append(P_u_curr.copy())
            jacobian_hist_local.append(jacobian_curr.copy())
        
        last_processed_time = pred_temporal_coords[final_past_obs_step_idx]

    # 2. Propagate from last processed state to the FINAL observation time.
    final_obs_time = y_times_hist_so_far[-1]
    start_idx = np.searchsorted(pred_temporal_coords, last_processed_time)
    end_idx = np.searchsorted(pred_temporal_coords, final_obs_time)

    mu_u_before_pred = mu_u_hist_local[-1].copy()

    for k in range(start_idx + 1, end_idx + 1):
        pred_mu_u, pred_P_u, jacobian_pred = kh.run_kdv_ekf_predict_step(
            mu_u_curr, P_u_curr, jacobian_curr, params,
            time_config, space_config, matrices, solver_config
        )
        assert np.all(np.isfinite(pred_mu_u)), "NaN in rerun predict (final)"
        
        mu_u_before_pred = mu_u_curr.copy()
        mu_u_curr, P_u_curr, jacobian_curr = pred_mu_u, pred_P_u, jacobian_pred
        mu_u_hist_local.append(mu_u_curr.copy())
        P_u_hist_local.append(P_u_curr.copy())
        jacobian_hist_local.append(jacobian_curr.copy())
        
    # 3. Perform the final, critical update.
    final_obs_time = y_times_hist_so_far[-1]
    logger.info(f"  [Rerun] Performing final update for observation at t={final_obs_time:.3f}")
    post_mu_u, post_P_u, final_y_pred, final_S = kh.run_kdv_ekf_update_step(
        mu_u_curr, P_u_curr, y_hist_so_far[-1], H_mat, params['sigma']
    )
    assert np.all(np.isfinite(post_mu_u)), "NaN in rerun update (final)"

    mu_u_hist_local[-1] = post_mu_u
    P_u_hist_local[-1] = post_P_u
    E_mat_post = kh.get_jacobian_E_mat(params, dt, post_mu_u, mu_u_before_pred, matrices[0], matrices[1])
    jacobian_hist_local[-1] = E_mat_post.toarray()
    
    logger.info(f"--- RERUN_EKF_HISTORY FINISHED SUCCESSFULLY ---")
    return mu_u_hist_local, P_u_hist_local, jacobian_hist_local, final_y_pred, final_S

def process_sigma_point_logic(args):
    """Processes a single sigma point's UPDATE step."""
    logger = logging.getLogger()
    j, theta_curr, theta_prev, mu_u_hist_j, P_u_hist_j, jacobian_hist_j, y_obs, obs_hist, obs_times_hist, obs_idx, mu_u_0, P_u_0 = args
    params_curr = build_params_dict(theta_curr, PARAM_KEYS)
    
    pred_mu_u_j = mu_u_hist_j[-1]
    pred_P_u_j = P_u_hist_j[-1]
    
    if np.linalg.norm(theta_curr - theta_prev) < LAMBDA_THRESH * np.linalg.norm(theta_prev):
        mode = "single_step"
        logger.info(f"Sigma point {j}: Taking CHEAP path.")
        post_mu_u, post_P_u, y_pred, S = kh.run_kdv_ekf_update_step(
            pred_mu_u_j, pred_P_u_j, y_obs, H_mat, params_curr['sigma']
        )
        # Re-calculate Jacobian for consistency
        mu_u_prev_j = mu_u_hist_j[-2]
        E_mat_post = kh.get_jacobian_E_mat(params_curr, dt, post_mu_u, mu_u_prev_j, matrices[0], matrices[1])
        post_jacobian = E_mat_post.toarray()
        history_data = (post_mu_u, post_P_u, post_jacobian)
    else:
        mode = "rerun"
        mu_u_hist_new, P_u_hist_new, jacobian_hist_new, y_pred, S = rerun_ekf_history(
            theta_curr, obs_hist[:obs_idx+1], obs_times_hist[:obs_idx+1], mu_u_0, P_u_0
        )
        if S is None or np.any(np.isnan(S)):
             logger.critical(f"Rerun for sigma point {j} failed and returned None/NaN S matrix.")
             S = np.full((H_mat.shape[0], H_mat.shape[0]), np.nan)
             y_pred = np.full(H_mat.shape[0], np.nan)
             mu_u_hist_new, P_u_hist_new, jacobian_hist_new = mu_u_hist_j, P_u_hist_j, jacobian_hist_j
        
        post_mu_u = mu_u_hist_new[-1]
        post_P_u = P_u_hist_new[-1]
        history_data = (mu_u_hist_new, P_u_hist_new, jacobian_hist_new)

    return j, y_pred, S, post_mu_u, post_P_u, history_data, mode

# --- 4. Main Filtering Loop ---
def main():
    log_path = output_path.with_suffix('.log')
    logger = setup_logging(log_path)
    logger.info("--- Starting New Filter Run ---")
    print("Initializing UKF-EKF filter for KdV...")
    
    prior_means = [PRIORS_CONFIG[key]['loc'] for key in PARAM_KEYS]
    prior_vars = [PRIORS_CONFIG[key]['scale']**2 for key in PARAM_KEYS]
    mu_theta, P_theta = np.array(prior_means), np.diag(prior_vars)

    def sech(x): return 1 / np.cosh(x)
    mu_u_0 = -0.3 * (sech(pred_spatial_coords.flatten() - 15.0))**2
    P_u_0 = np.eye(n_x) * 1e-2 

    mu_theta_hist, P_theta_hist = [mu_theta.copy()], [P_theta.copy()]
    mu_u_hist, P_u_hist = [mu_u_0.copy()], [P_u_0.copy()]

    sigma_points_prev, W_m = generate_sigma_points_paper(mu_theta, P_theta)
    M_sigma = len(sigma_points_prev)
    sigma_points_reference = sigma_points_prev.copy()

    mu_u_histories = [[mu_u_0.copy()] for _ in range(M_sigma)]
    P_u_histories = [[P_u_0.copy()] for _ in range(M_sigma)]

    init_params = build_params_dict(mu_theta, PARAM_KEYS)
    E_mat_init = kh.get_jacobian_E_mat(init_params, dt, mu_u_0, mu_u_0, matrices[0], matrices[1])
    init_jacobian_array = E_mat_init
    jacobian_histories = [[init_jacobian_array.copy()] for _ in range(M_sigma)]

    log_model_evidence_hist, rerun_rates, rerun_times = [], [], []
    obs_time_idx = 0
    pbar = tqdm(range(1, len(pred_temporal_coords)), desc="Time Steps")
    metrics = {"log_det_P": np.nan, "rerun_rate": 0.0}

    for k in pbar:
        mu_theta_pred, P_theta_pred = mu_theta, P_theta
        sigma_points_curr, W_m = generate_sigma_points_paper(mu_theta_pred, P_theta_pred)

        # Predict step for each sigma point
        for j in range(M_sigma):
            params_j = build_params_dict(sigma_points_curr[j], PARAM_KEYS)
            pred_mu_u, pred_P_u, jacobian_curr = kh.run_kdv_ekf_predict_step(
                mu_u_histories[j][-1], P_u_histories[j][-1], jacobian_histories[j][-1],
                params_j, {'dt': dt}, MODEL_PARAMS['space'], matrices, {'newton_tol': 1e-5, 'max_iters': 10}
            )
            
            if np.any(np.isnan(pred_mu_u)):
                logger.critical(f"NaN DETECTED on PREDICT for sigma point {j} at k={k}.")
                print(f"!!! CRITICAL FAILURE on PREDICT for sigma point {j}. State became NaN.")
                pred_mu_u = mu_u_histories[j][-1]
                pred_P_u = P_u_histories[j][-1] * 1.1 + np.eye(n_x) * 1e-6
                jacobian_curr = jacobian_histories[j][-1]

            mu_u_histories[j].append(pred_mu_u)
            P_u_histories[j].append(pred_P_u)
            jacobian_histories[j].append(jacobian_curr)

        # Aggregate predicted state
        pred_mu_u_j = np.array([h[-1] for h in mu_u_histories])
        pred_P_u_j_list = [h[-1] for h in P_u_histories]
        mu_u = np.sum(W_m[:, np.newaxis] * pred_mu_u_j, axis=0)
        err = pred_mu_u_j - mu_u
        P_u = np.sum([W_m[j] * (pred_P_u_j_list[j] + np.outer(err[j], err[j])) for j in range(M_sigma)], axis=0)

        logger.info(f"PREDICT step at k={k}, t={pred_temporal_coords[k]:.3f} complete. ||mu_u||={np.linalg.norm(mu_u):.4g}, log|P_theta|={np.linalg.slogdet(P_theta)[1]:.4f}")
        
        mu_u_hist.append(mu_u.copy()); P_u_hist.append(P_u.copy())
        mu_theta_hist.append(mu_theta.copy()); P_theta_hist.append(P_theta.copy())

        # Update step (if observation exists)
        if (obs_time_idx < len(obs_temporal_coords) and pred_temporal_coords[k] >= obs_temporal_coords[obs_time_idx]):
            y_obs = obs_u[obs_time_idx]
            y_pred_j = np.zeros((M_sigma, len(y_obs)))
            S_j = np.zeros((M_sigma, len(y_obs), len(y_obs)))
            mu_u_post_j = np.zeros((M_sigma, n_x))
            P_u_post_j = np.zeros((M_sigma, n_x, n_x))
            rerun_num = 0

            for j in range(M_sigma):
                args = (j, sigma_points_curr[j], sigma_points_reference[j],
                        mu_u_histories[j], P_u_histories[j], jacobian_histories[j], y_obs,
                        obs_u, obs_temporal_coords, obs_time_idx, mu_u_0, P_u_0)
                
                _, res_y_pred, res_S, res_mu_u, res_P_u, history_data, mode = process_sigma_point_logic(args)

                if np.any(np.isnan(res_S)):
                    logger.critical(f"NaN DETECTED in innovation cov (S) for sigma point {j} (mode: {mode}).")
                
                y_pred_j[j,:], S_j[j,:,:] = res_y_pred, res_S
                mu_u_post_j[j,:], P_u_post_j[j,:] = res_mu_u, res_P_u
                
                if mode == "single_step":
                    mu_u_histories[j][-1] = history_data[0]
                    P_u_histories[j][-1] = history_data[1]
                    jacobian_histories[j][-1] = history_data[2]
                else: # "rerun"
                    rerun_num += 1
                    mu_u_histories[j] = history_data[0]
                    P_u_histories[j] = history_data[1]
                    jacobian_histories[j] = history_data[2]
                    sigma_points_reference[j] = sigma_points_curr[j].copy()
            
            if rerun_num > 0:
                rerun_rates.append(rerun_num / M_sigma); rerun_times.append(pred_temporal_coords[k])

            P_theta_before = P_theta.copy()
            mu_theta_before = mu_theta.copy()

            # Likelihood calculations
            log_prior_weights = np.log(W_m + 1e-300)
            log_likelihoods = np.array([stats.multivariate_normal.logpdf(y_obs, mean=yp, cov=S, allow_singular=True) for yp, S in zip(y_pred_j, S_j)])

            if obs_time_idx < annealing_steps:
                progress = obs_time_idx / annealing_steps
                current_eta = initial_eta + (final_eta - initial_eta) * progress
            else:
                current_eta = final_eta
            
            logger.info(f"ANNEALING SCHEDULE: Step {obs_time_idx}, Using eta={current_eta:.4f}")

            log_likelihoods = log_likelihoods*current_eta
            log_unnormalized_post_weights = log_prior_weights + log_likelihoods
            log_predictive_likelihood = logsumexp(log_unnormalized_post_weights)
            log_model_evidence_hist.append(log_predictive_likelihood + (log_model_evidence_hist[-1] if log_model_evidence_hist else 0))

            post_weights = np.exp(log_unnormalized_post_weights - log_predictive_likelihood)
            mu_theta = np.sum(post_weights[:, np.newaxis] * sigma_points_curr, axis=0)
            err_theta = sigma_points_curr - mu_theta
            P_theta = np.sum([w * np.outer(e, e) for w, e in zip(post_weights, err_theta)], axis=0)
            P_theta = INFLATION_FACTOR * P_theta
            P_theta = (P_theta + P_theta.T) / 2.0 + np.eye(N_THETA) * 1e-9 
            
            logger.info(f"UPDATE step at k={k} complete. New log|P_theta|={np.linalg.slogdet(P_theta)[1]:.4f}")

            param_summary_str = " | ".join([f"{key}={mu_theta[i]:.2f}±{np.sqrt(P_theta[i,i]):.2f}" for i, key in enumerate(PARAM_KEYS)])
            logger.info(f"  Params: {param_summary_str}")

            mu_u = np.sum(post_weights[:, np.newaxis] * mu_u_post_j, axis=0)
            err_u = mu_u_post_j - mu_u
            P_u = np.sum([w * (P + np.outer(e, e)) for w, P, e in zip(post_weights, P_u_post_j, err_u)], axis=0)

            # Forensic Analysis (Kept to maintain identical console output/behavior)
            if obs_time_idx == 0:
                print("\n\n" + "="*80)
                print("--- FORENSIC ANALYSIS OF THE FIRST PARAMETER UPDATE ---")
                print("="*80 + "\n")
                print(f"   - Sigma Points: {sigma_points_curr}")
                print(f"1. Likelihood and Weight Check:")
                print(f"   - Log-Prior Weights: {np.round(log_prior_weights, 2)}")
                print(f"   - Log-Likelihoods: {np.round(log_likelihoods, 2)}")
                print(f"   - Final Posterior Weights: {np.round(post_weights, 4)}")
                print(f"2. Parameter State Before Update:")
                print(f"   - mu_theta (before): {np.round(mu_theta_before, 4)}")
                print(f"   - P_theta (before) diagonal (variances):\n     {np.round(np.diag(P_theta_before), 5)}")
                print(f"3. Parameter State After Update:")
                print(f"   - New mu_theta (after weighting): {np.round(mu_theta, 4)}")
                print(f"   - P_theta (after) diagonal (variances):\n     {np.round(np.diag(P_theta), 10)}")
                
                # ESS Analysis
                ess = 1.0 / np.sum(post_weights**2)
                print("\n" + "-"*80)
                print("--- EFFECTIVE SAMPLE SIZE (ESS) ANALYSIS ---")
                print(f"   - With current eta ({current_eta:.4f}), the Effective Sample Size (ESS) is: {ess:.2f} / {M_sigma}")
                print("-" * 80 + "\n")
                
                input("\n--- DIAGNOSTICS COMPLETE. Press Enter to continue ---")
            
            mu_u_hist[-1], P_u_hist[-1] = mu_u.copy(), P_u.copy()
            mu_theta_hist[-1], P_theta_hist[-1] = mu_theta.copy(), P_theta.copy()
            
            sigma_points_prev = sigma_points_curr
            obs_time_idx += 1
            
            try: metrics["log_det_P"] = np.log(np.linalg.det(P_theta))
            except np.linalg.LinAlgError: metrics["log_det_P"] = np.nan
            metrics["rerun_rate"] = rerun_num / M_sigma
            pbar.set_postfix(metrics, refresh=True)

            logger.info(f"Pruning histories: Keeping only the last state at k={k}.")
            for j in range(M_sigma):
                mu_u_histories[j] = [mu_u_histories[j][-1]]
                P_u_histories[j] = [P_u_histories[j][-1]]
                jacobian_histories[j] = [jacobian_histories[j][-1]]

    # --- 5. FINAL SMOOTHING RUN ---
    logger.info("\n--- Starting Final Smoothing Run with Converged Parameters ---")
    
    final_mu_theta = mu_theta_hist[-1]
    final_params = build_params_dict(final_mu_theta, PARAM_KEYS)
    
    param_summary_str = " | ".join([f"{key}={val:.3f}" for key, val in final_params.items() if key in PARAM_KEYS])
    logger.info(f"Using final parameters: {param_summary_str}")

    mu_u_smooth = mu_u_0.copy()
    P_u_smooth = P_u_0.copy()
    E_mat_init = kh.get_jacobian_E_mat(final_params, dt, mu_u_0, mu_u_0, matrices[0], matrices[1])
    jacobian_smooth = E_mat_init.toarray()

    mu_u_smooth_hist = [mu_u_smooth.copy()]
    obs_time_ptr_smooth = 0
    pbar_smooth = tqdm(range(1, len(pred_temporal_coords)), desc="Smoothing Run")

    for k in pbar_smooth:
        mu_u_smooth, P_u_smooth, jacobian_smooth = kh.run_kdv_ekf_predict_step(
            mu_u_smooth, P_u_smooth, jacobian_smooth,
            final_params, {'dt': dt}, MODEL_PARAMS['space'], matrices, {'newton_tol': 1e-5, 'max_iters': 10}
        )

        if (obs_time_ptr_smooth < len(obs_temporal_coords) and pred_temporal_coords[k] >= obs_temporal_coords[obs_time_ptr_smooth]):
            y_obs = obs_u[obs_time_ptr_smooth]
            mu_u_smooth, P_u_smooth, _, _ = kh.run_kdv_ekf_update_step(
                mu_u_smooth, P_u_smooth, y_obs, H_mat, final_params['sigma']
            )
            mu_u_prev_step = mu_u_smooth_hist[-1]
            E_mat_post = kh.get_jacobian_E_mat(final_params, dt, mu_u_smooth, mu_u_prev_step, matrices[0], matrices[1])
            jacobian_smooth = E_mat_post.toarray()
            obs_time_ptr_smooth += 1 
            
        mu_u_smooth_hist.append(mu_u_smooth.copy())

    logger.info("--- Final Smoothing Run Complete ---")
    final_mu_u_estimate = mu_u_smooth_hist[-1]

    # --- 5. Save and Plot Results ---
    print(f"\nUKF-EKF run complete. Saving results to {output_path}...")
    np.savez_compressed(output_path, **{
        'mu_theta_hist': np.array(mu_theta_hist), 'P_theta_hist': np.array(P_theta_hist),
        'mu_u_hist': np.array(mu_u_hist), 'P_u_hist': np.array(P_u_hist),
        'rerun_rates': np.array(rerun_rates), 'rerun_times': np.array(rerun_times),
        'log_evidence': np.array(log_model_evidence_hist),
        'mu_u_smooth_hist': np.array(mu_u_smooth_hist),
        'param_keys': PARAM_KEYS, 'predictive_config_str': json.dumps(CONFIG)
    })
    print("Save complete.")

if __name__ == "__main__":
    main()