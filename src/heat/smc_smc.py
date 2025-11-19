"""
smc_smc.py
Runs a Sequential Monte Carlo squared (SMC^2) sampler for parameter estimation of the heat equation.
"""

import json
from pathlib import Path
from multiprocessing import Pool
import os

import numpy as np
import scipy.stats as stats
from scipy.special import logsumexp
import skfem as fem
from tqdm import tqdm

import heat_helpers as hh

VERBOSE = True

# loading in and finding places to save data
script_path = Path(__file__).resolve()
project_root = script_path.parent.parent.parent
config_path = script_path.parent / "predictive_config.json"
with open(config_path, 'r') as f:
    CONFIG = json.load(f)

data_path = project_root / "data" / "heat" / "heat_equation_data.npz"
data = np.load(data_path, allow_pickle=True)

PRED_PARAMS = CONFIG['predictive_parameters']
MODEL_PARAMS = PRED_PARAMS['model_parameters']
SAMPLER_SETTINGS = PRED_PARAMS['smc_smc_sampler_settings']
PRIORS_CONFIG = MODEL_PARAMS['priors']

rng = np.random.default_rng(PRED_PARAMS["random_seed"])
N_THETA_PARTICLES = SAMPLER_SETTINGS['n_theta_particles']
N_U_PARTICLES = SAMPLER_SETTINGS['n_u_particles']
ESS_THRESHOLD = SAMPLER_SETTINGS['ess_threshold']
PARAM_KEYS = list(PRIORS_CONFIG.keys())

output_filename = PRED_PARAMS['output_paths']['smc_smc']
output_path = project_root / "results" / output_filename
output_path.parent.mkdir(parents=True, exist_ok=True)

# observations
obs_u = data['obs_u']
obs_spatial_coordinates = data['obs_spatial_coordinates']
obs_temporal_coordinates = data['obs_temporal_coordinates']

# setup FEM stuff as before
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
# print(f"DEBUG: Norm of L_VEC_UNIT_GAMMA: {np.linalg.norm(L_VEC_UNIT_GAMMA):.4g}")

def create_observation_operator(pred_coords, obs_coords):
    n_pred, n_obs = len(pred_coords), len(obs_coords)
    H = np.zeros((n_obs, n_pred))
    for i, obs_coord in enumerate(obs_coords):
        idx = np.argmin(np.abs(pred_coords - obs_coord))
        H[i, idx] = 1.0
    return H
H_mat = create_observation_operator(pred_spatial_coordinates.flatten(), obs_spatial_coordinates.flatten())

prior_dist = {
    key: stats.norm(loc=PRIORS_CONFIG[key]['loc'], scale=PRIORS_CONFIG[key]['scale'])
    for key in PARAM_KEYS
}

# systematic resampling seems quite good
def systematic_resample(weights, rng_gen):
    """Performs systematic resampling given normalized weights."""
    N = len(weights)
    positions = (np.arange(N) + rng_gen.random()) / N
    indices = np.zeros(N, 'i')
    cumulative_sum = np.cumsum(weights)
    i, j = 0, 0
    while i < N:
        if positions[i] < cumulative_sum[j]:
            indices[i] = j
            i += 1
        else:
            j += 1
    return indices


def propagate_and_weight_worker(args):
    # (m=index of particle, particle value = log of true value of particle, associated u particles (n_u, n_x), associated u weights
    # the observation this step, that fem_data bundle, and a randomly generated (given our RNG!) local seed!
    (m, log_theta_m, u_particles_m, u_weights_m, y_obs_if_any, 
     fem_data,
     local_rng_seed) = args
    
    # Unpack the bundle inside the worker
    M_mat, K_mat, H_mat, boundary_indices, L_VEC_UNIT_GAMMA = fem_data
    
    local_rng = np.random.default_rng(local_rng_seed)
    
    # our scope is now a single theta particle
    theta = np.exp(log_theta_m)
    param_dict = dict(zip(PARAM_KEYS, theta))
    alpha, gamma, rho, ell, sigma = (param_dict.get(key) for key in PARAM_KEYS)

    # OUR OBJECTIVE is to update the importance weight for this theta particle, which right now means computing
    # p(y_t | y_{1:t-1}, \theta) = 1/N_x sum(weights of u's)
    # because we use logpdf, we'll obtain log(weights of u's), and thus we have to use logsumexp
    # so PF:
        # 1. perform resampling
        # 2. sample from transition density (previous to obervation)
        # 3. set u weights to u obs likelihoods

    # 1. here be resampling arrr
    resampled_indices = systematic_resample(u_weights_m, local_rng)
    u_particles_m = u_particles_m[resampled_indices, :]

    # precomputations for fixed theta
    Q_u = hh.get_process_noise_cov(pred_spatial_coordinates, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices)
    load_vector = gamma * L_VEC_UNIT_GAMMA
    
    # just in case things are messed
    try:
        jitter = 1e-10 * np.eye(Q_u.shape[0])
        L_u = np.linalg.cholesky(Q_u + jitter)
    except np.linalg.LinAlgError:
        return m, u_particles_m, u_weights_m, -np.inf

    z = local_rng.standard_normal(size=(N_U_PARTICLES, n_x))
    process_noise = z @ L_u.T
    
    # now for all u particles for this theta,
    for i in range(N_U_PARTICLES):
        # iterate the particle forward, (dynamical model, u_{n-1} to u_n)
        u_particles_m[i, :] = hh.solve_time_step(
            u_particles_m[i, :], alpha, dt, load_vector, M_mat, K_mat, boundary_indices
        )
    u_particles_m += process_noise # add the process noise

    # now we have all our fresh new particles. some suck and some are good, we need to find out which is which
    log_incremental_likelihood = 0.0
    # if we can actually do that, because we have an observation
    if y_obs_if_any is not None:
        R_obs = (sigma**2) * np.eye(H_mat.shape[0])
        # we calculate log(w_t) via this
        log_u_weights = np.array([
            stats.multivariate_normal.logpdf(y_obs_if_any, mean=H_mat @ u, cov=R_obs, allow_singular=True)
            for u in u_particles_m
        ])
        # and if some weights are infinite, then we break
        if not np.all(np.isfinite(log_u_weights)):
            return m, u_particles_m, u_weights_m, -np.inf
        # if things look good, then here we calculate p(y_t|y_{1:t-1}, \theta)
        # log(sum(exp(log(w_t)))) - log(n_u) = log(p(y_t|y_{1:t-1})
        log_incremental_likelihood = logsumexp(log_u_weights) - np.log(N_U_PARTICLES)
        # we also gotta update u weights for the PF itself
        # this is very condensed, but basically it spits out the normalised weights
        # exp(log(w_t) - log(sum(exp(log(w_t))))) = exp(log(w_t / sum(exp(log(w_t))))) = w_t / sum(w_t) whew!
        u_weights_m = np.exp(log_u_weights - logsumexp(log_u_weights))

    return m, u_particles_m, u_weights_m, log_incremental_likelihood

def run_auxiliary_pf_worker(args):
    """
    Runs a PF for a fixed theta.
    """
    # unpack things
    (log_theta_fixed, obs_u_history, obs_temporal_coords_hist, 
     fem_data, n_u_particles, rng_seed) = args
    
    M_mat, K_mat, H_mat, boundary_indices, L_VEC_UNIT_GAMMA = fem_data
    
    local_rng = np.random.default_rng(rng_seed)
    
    # the below is fairly standard

    theta = np.exp(log_theta_fixed)
    param_dict = dict(zip(PARAM_KEYS, theta))
    alpha, gamma, rho, ell, sigma = (param_dict.get(k) for k in PARAM_KEYS)

    R_obs = (sigma**2) * np.eye(H_mat.shape[0])
    load_vector = gamma * L_VEC_UNIT_GAMMA
    Q_u = hh.get_process_noise_cov(pred_spatial_coordinates, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices)

    try:
        jitter = 1e-10 * np.eye(Q_u.shape[0])
        L_u = np.linalg.cholesky(Q_u + jitter)
    except np.linalg.LinAlgError:
        return -np.inf, None
    
    u_particles = np.zeros((n_u_particles, n_x))
    log_likelihood_estimate = 0.0

    if len(obs_temporal_coords_hist) == 0:
        return 0.0, u_particles
    
    # finding the time index we want to go up to pred wise
    obs_time_ptr = 0
    final_obs_time = obs_temporal_coords_hist[-1]
    final_pred_step_idx = np.searchsorted(pred_temporal_coordinates, final_obs_time, side='left')

    for k in range(1, final_pred_step_idx + 1):
        z = local_rng.standard_normal(size=(n_u_particles, n_x))
        process_noise = z @ L_u.T
        for i in range(n_u_particles):
            u_particles[i, :] = hh.solve_time_step(u_particles[i, :], alpha, dt, load_vector, M_mat, K_mat, boundary_indices)
        u_particles += process_noise

        if (obs_time_ptr < len(obs_temporal_coords_hist) and pred_temporal_coordinates[k] >= obs_temporal_coords_hist[obs_time_ptr]):
            
            y_obs = obs_u_history[obs_time_ptr, :]
            log_u_weights = np.array([stats.multivariate_normal.logpdf(y_obs, mean=H_mat @ u, cov=R_obs, allow_singular=True) for u in u_particles])
            
            if not np.all(np.isfinite(log_u_weights)): 
                return -np.inf, None
            
            log_likelihood_estimate += logsumexp(log_u_weights) - np.log(n_u_particles)
            
            weights = np.exp(log_u_weights - logsumexp(log_u_weights))
            resampled_indices = systematic_resample(weights, local_rng)
            u_particles = u_particles[resampled_indices, :]
            
            obs_time_ptr += 1

    return log_likelihood_estimate, u_particles

def rejuvenation_mcmc_worker(args):
    # unpack things
    (m, current_log_theta, current_log_L, current_u_particles, prop_cov, 
     obs_u_history, obs_times_history, 
     fem_data, 
     n_u_particles, rng_seed) = args
    
    local_rng = np.random.default_rng(rng_seed)
    
    # draw the proposal
    proposal_log_theta = local_rng.multivariate_normal(current_log_theta, prop_cov)
    
    # repack some things for the auxilliary pf
    pf_args = (proposal_log_theta, obs_u_history, obs_times_history, fem_data, 
               n_u_particles, local_rng.integers(1e9))
    
    # run the auxilliary pf 
    proposal_log_L, proposal_final_u = run_auxiliary_pf_worker(pf_args)

    # now, what is better than what we currently have?
    accepted = 0
    if np.isfinite(proposal_log_L):
        log_prior_prop = sum(prior_dist[key].logpdf(val) for key, val in zip(PARAM_KEYS, proposal_log_theta))
        log_prior_curr = sum(prior_dist[key].logpdf(val) for key, val in zip(PARAM_KEYS, current_log_theta))
        # build log acceptance ratio
        log_R = (proposal_log_L + log_prior_prop) - (current_log_L + log_prior_curr)
        if np.log(local_rng.random()) < log_R:
            accepted = 1
            return proposal_log_theta, proposal_final_u, proposal_log_L, accepted
    
    return current_log_theta, current_u_particles, current_log_L, accepted

def main():
    """Main function to set up and run the SMC^2 sampler."""
    
    print("Initializing SMC^2 particles...")
    
    # initialise theta particle array, and then set values to be from the prior
    theta_log_particles = np.zeros((N_THETA_PARTICLES, len(PARAM_KEYS)))
    for i, key in enumerate(PARAM_KEYS):
        theta_log_particles[:, i] = prior_dist[key].rvs(size=N_THETA_PARTICLES, random_state=rng)

    # u particles start at zero as ic is delta at zero
    u_particles = np.zeros((N_THETA_PARTICLES, N_U_PARTICLES, n_x))
    # uniform weights
    u_weights = np.full((N_THETA_PARTICLES, N_U_PARTICLES), 1.0 / N_U_PARTICLES)
    # log of those uniform weights 
    log_theta_weights = np.full(N_THETA_PARTICLES, -np.log(N_THETA_PARTICLES))
    # each theta has a tracker for the total LL
    total_log_likelihoods = np.zeros(N_THETA_PARTICLES)

    # we wanna store the history of thetas
    theta_particles_hist = [theta_log_particles.copy()]
    log_theta_weights_hist = [log_theta_weights.copy()]
    u_marginal_samples_hist = [np.zeros((N_THETA_PARTICLES, n_x))]

    # we also wanna store acceptance rates and when they occur
    acceptance_rates = []
    acceptance_rate_times = []

    log_model_evidence = 0.0 # Initialize the log model evidence
    log_model_evidence_hist = [] # To store its evolution over time
    
    print("Starting SMC^2 filtering...")
    n_cores = os.cpu_count()
    print(f"Using {n_cores} cores for parallelization.")

    # we bundle all the FEM stuff here because we have to feed everything into worker processes for parallelisation to work
    fem_data = (M_mat, K_mat, H_mat, boundary_indices, L_VEC_UNIT_GAMMA)

    obs_time_idx = 0
    current_obs_count = 0
    
    # # with all those nice cores we have,
    # with Pool(processes=n_cores) as pool:
    #     # for all points in time,
    #     for k in tqdm(range(1, len(pred_temporal_coordinates)), desc="SMC Time Steps"):
    pbar = tqdm(range(1, len(pred_temporal_coordinates)), desc="SMC Time Steps")
    with Pool(processes=n_cores) as pool:
        for k in pbar:
            # start by seeing if we have an observation.
            y_obs_this_step = None
            # if we do, (meaning, we havent reached the end, and we can see from the current time step that there is an observation either right now, or in the past that we need to use)
            if (obs_time_idx < len(obs_temporal_coordinates) and pred_temporal_coordinates[k] >= obs_temporal_coordinates[obs_time_idx]):
                # set the observation for this step to the right observation index
                y_obs_this_step = obs_u[obs_time_idx, :]

            # build the inputs for the parallelisation
            # so each worker's task is:
            # (m=index of particle, particle value = log of true value of particle, associated u particles (n_u, n_x), associated u weights
            # the observation this step, that fem_data bundle, and a randomly generated (given our RNG!) local seed!
            tasks = [
                (m, theta_log_particles[m], u_particles[m], u_weights[m], y_obs_this_step,
                 fem_data,
                 rng.integers(1e9))
                for m in range(N_THETA_PARTICLES)
            ]
            # execute the tasks with a given worker
            # results = pool.map(propagate_and_weight_worker, tasks)
            results = list(tqdm(pool.imap(propagate_and_weight_worker, tasks), 
                                total=len(tasks), 
                                desc="  Propagate/Weight", 
                                leave=False))
            
            # the update for the theta is something like \omega \gets \omega p(y_t|y_{1:t-1}, \theta)
            # so log(\omega) \gets log(\omega) + log(w_t)
            # thats why its kinda incremental
            log_incremental_likelihoods = np.zeros(N_THETA_PARTICLES)

            # unpack results, importantly this is per theta, so the index we fed into the task list and got returned out of the worker is used here to clarify which results belong to which theta res_m
            for res_m, res_u_particles, res_u_weights, res_log_lik in results:
                u_particles[res_m, :, :] = res_u_particles
                u_weights[res_m, :] = res_u_weights
                log_incremental_likelihoods[res_m] = res_log_lik

            # now if we DID have an observation
            if y_obs_this_step is not None:
                # 1. Calculate the unnormalized log-posterior weights
                log_unnormalized_post_weights = log_theta_weights + log_incremental_likelihoods
                
                # 2. The log-evidence for this step IS the normalization constant
                log_predictive_likelihood = logsumexp(log_unnormalized_post_weights)
                log_model_evidence += log_predictive_likelihood
                log_model_evidence_hist.append(log_model_evidence)
                
                # 3. The new log_theta_weights are the normalized posterior weights
                log_theta_weights = log_unnormalized_post_weights - log_predictive_likelihood

                # so in and of itself, tracking the total likelihood is separate from the weights, which get normalised and rebalanced and so on
                # this is done because of the rejuvenation step, which will build an acceptance ratio off of this, and the proposed theta
                # we dont want to have to rerun the entire pf for a current theta, so we just keep track of it
                total_log_likelihoods += log_incremental_likelihoods
                
                # increment some trackers for the observations
                obs_time_idx += 1
                current_obs_count += 1

            # if things are messed up...
            if np.all(np.isneginf(log_theta_weights)):
                tqdm.write("!!! CRITICAL WARNING: All theta particle weights collapsed to zero. Filter has failed. !!!")
                log_theta_weights.fill(-np.log(N_THETA_PARTICLES)) 

            # calculate normalised weights
            log_Z = logsumexp(log_theta_weights)
            W_normalized = np.exp(log_theta_weights - log_Z)

            # in chopin's work, he calculated ESS based off of the unnormalised weights
            ess = 1.0 / np.sum(W_normalized**2)
            
            # our threshold is typically 50%, so if the ess is half the number of total particles, we are gonna rejuvenate 
            # otherwise called the degeneracy condition
            # if ess < ESS_THRESHOLD * N_THETA_PARTICLES:
            #     tqdm.write(f"\nTime step {k} (t={pred_temporal_coordinates[k]:.2f}): ESS = {ess:.2f}. Rejuvenating...")
            postfix_dict = {
                "ESS": f"{ess:.2f}",
                "Acc Rate": f"{acceptance_rates[-1]:.2%}" if acceptance_rates else "N/A"
            }
            pbar.set_postfix(postfix_dict)

            if ess < ESS_THRESHOLD * N_THETA_PARTICLES:
                # We still use tqdm.write for infrequent, important messages.
                tqdm.write(f"Time step {k} (t={pred_temporal_coordinates[k]:.2f}): Rejuvenating (ESS < {ESS_THRESHOLD * N_THETA_PARTICLES:.1f})...")
                
                # this is the PMCMC part of SMC^2
                # our goal is to sample 
                # for a new theta. but that means also we need an associated trajectory of themselves resampled u particles
                # start by resampling. not because chopin says to, but because if we didn't things would be pretty bad (why MH step away from sucky particles? just resample so we only step away from good ones)
                resampled_indices = systematic_resample(W_normalized, rng)
                theta_log_particles = theta_log_particles[resampled_indices, :]
                u_particles = u_particles[resampled_indices, :, :]
                total_log_likelihoods = total_log_likelihoods[resampled_indices]

                # empirical weighted covariance is used for the mh proposal, which according to rosenthal for a gaussian of dimension n is optimally prop cov
                theta_cov = np.cov(theta_log_particles, rowvar=False, aweights=W_normalized)
                prop_cov = 2.38**2 / len(PARAM_KEYS) * theta_cov + 1e-6 * np.eye(len(PARAM_KEYS))

                # truncating the observation history for the aux pf
                obs_u_history_for_mcmc = obs_u[:current_obs_count, :]
                obs_times_history_for_mcmc = obs_temporal_coordinates[:current_obs_count]
                
                # setting up parallelisation, rejuvenation tasks
                rejuv_tasks = [
                    (m, theta_log_particles[m], total_log_likelihoods[m], u_particles[m],
                     prop_cov, 
                     obs_u_history_for_mcmc,    
                     obs_times_history_for_mcmc,
                     fem_data, 
                     N_U_PARTICLES, rng.integers(1e9))
                    for m in range(N_THETA_PARTICLES)
                ]
                # rejuv_results = pool.map(rejuvenation_mcmc_worker, rejuv_tasks)
                rejuv_results = list(tqdm(pool.imap(rejuvenation_mcmc_worker, rejuv_tasks),
                                          total=len(rejuv_tasks),
                                          desc="    Rejuv. MCMC",
                                          leave=False))
                
                accepted_count = 0
                for m in range(N_THETA_PARTICLES):
                    theta_log_particles[m], u_particles[m], total_log_likelihoods[m], accepted = rejuv_results[m]
                    # summing acceptances, via if 1:
                    if accepted: 
                        accepted_count += 1
                
                acceptance_rate = accepted_count / N_THETA_PARTICLES
                tqdm.write(f"  Rejuvenation complete. MCMC Acceptance Rate: {acceptance_rate:.2%}")

                acceptance_rate_times.append(pred_temporal_coordinates[k])
                acceptance_rates.append(acceptance_rate)

                # renormalise log theta weights
                log_theta_weights.fill(-np.log(N_THETA_PARTICLES))
                # renormalise u weights
                u_weights.fill(1.0 / N_U_PARTICLES)

            # 1. Resample the outer theta particles based on their weights
            outer_indices = systematic_resample(W_normalized, rng)
            
            # 2. For each chosen theta, resample one inner u particle
            marginal_u_sample = np.zeros((N_THETA_PARTICLES, n_x))
            for i in range(N_THETA_PARTICLES):
                parent_theta_idx = outer_indices[i]
                
                # Resample one state particle from the chosen parent's cloud
                inner_indices = systematic_resample(u_weights[parent_theta_idx, :], rng)
                chosen_inner_idx = inner_indices[0] # Just take the first one
                
                marginal_u_sample[i, :] = u_particles[parent_theta_idx, chosen_inner_idx, :]
            
            u_marginal_samples_hist.append(marginal_u_sample.copy())
            theta_particles_hist.append(theta_log_particles.copy())
            log_theta_weights_hist.append(log_theta_weights.copy())
            
        
    print(f"\nSMC^2 run complete. Saving results to {output_path}...")
    np.savez_compressed(
        output_path,
        theta_particles_hist=np.array(theta_particles_hist),
        log_theta_weights_hist=np.array(log_theta_weights_hist),
        u_marginal_samples_hist=np.array(u_marginal_samples_hist),
        param_keys=PARAM_KEYS,
        pred_temporal_coordinates=pred_temporal_coordinates,
        acceptance_rates = np.asarray(acceptance_rates),
        acceptance_rate_times = np.asarray(acceptance_rate_times),
        log_evidence = np.asarray(log_model_evidence_hist),
        predictive_config_str=json.dumps(CONFIG)
    )
    print("Save complete. Done.")

if __name__ == "__main__":
    main()