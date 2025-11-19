"""
smc_analysis.py
Loads the results from an SMC^2 run and generates diagnostic plots.

- Plots the evolution of the parameter marginal posteriors over time.
- Creates a final corner plot of the parameter posterior distribution.
- Plots the final estimated state with uncertainty against the ground truth.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import corner
from scipy.special import logsumexp

# --- 1. SETUP AND DATA LOADING ---

# Define the file to analyze
RESULTS_FILENAME = "smc_smc_heat.npz"

# --- Load the SMC^2 results ---
script_path = Path(__file__).resolve()
project_root = script_path.parent.parent.parent
results_path = project_root / "results" / RESULTS_FILENAME
data = np.load(results_path, allow_pickle=True)

# Unpack results data
theta_particles_hist = data['theta_particles_hist']
log_theta_weights_hist = data['log_theta_weights_hist']
param_keys = data['param_keys']
pred_temporal_coordinates = data['pred_temporal_coordinates']
acceptance_rates = data['acceptance_rates']
acceptance_rate_times = data['acceptance_rate_times']
log_evidence = data['']

# Load the original config and data for ground truth comparison
config_str = data['predictive_config_str'].item()
CONFIG = json.loads(config_str)
dgp_data_path = project_root / "data" / "heat" / "heat_equation_data.npz"
dgp_data = np.load(dgp_data_path, allow_pickle=True)
dgp_config = json.loads(str(dgp_data['config']))

# Get true parameter values
true_params_map = {
    'alpha': dgp_config['dgp_params'].get('alpha'),
    'gamma': dgp_config['dgp_params'].get('gamma'),
    'sigma': dgp_config['obs_params'].get('sigma_n')
}
truths_log = {key: np.log(val) for key, val in true_params_map.items() if val is not None}


# --- 2. HELPER FUNCTIONS ---

def weighted_quantile(values, quantiles, sample_weight=None):
    """Computes weighted quantiles."""
    values = np.array(values)
    quantiles = np.array(quantiles)
    if sample_weight is None:
        sample_weight = np.ones(len(values))
    sample_weight = np.array(sample_weight)
    
    sorter = np.argsort(values)
    values = values[sorter]
    sample_weight = sample_weight[sorter]
    
    weighted_quantiles = np.cumsum(sample_weight) - 0.5 * sample_weight
    weighted_quantiles /= np.sum(sample_weight)
    return np.interp(quantiles, weighted_quantiles, values)


# --- 3. PLOTTING FUNCTIONS ---

def plot_parameter_evolution(theta_hist, weights_hist, time_coords, param_keys, truths):
    """Plots the evolution of the parameter marginals (median and 90% CI) over time."""
    n_steps, _, n_params = theta_hist.shape
    
    fig, axes = plt.subplots(n_params, 1, figsize=(12, 2.5 * n_params), sharex=True)
    
    for i in range(n_params):
        ax = axes[i]
        key = param_keys[i]
        
        # Calculate weighted median and quantiles for each time step
        medians = []
        q05 = []
        q95 = []
        
        for t in range(n_steps):
            particles = theta_hist[t, :, i]
            log_weights = weights_hist[t, :]
            weights = np.exp(log_weights - logsumexp(log_weights))
            
            quantiles = weighted_quantile(particles, [0.05, 0.5, 0.95], sample_weight=weights)
            q05.append(quantiles[0])
            medians.append(quantiles[1])
            q95.append(quantiles[2])

        # Plot the evolution
        ax.plot(time_coords, medians, color='b', label='Posterior Median')
        ax.fill_between(time_coords, q05, q95, color='b', alpha=0.2, label='90% Credible Interval')
        
        # Plot the true value if available
        if key in truths:
            ax.axhline(truths[key], color='r', linestyle='--', label=f'True Value ({key})')
            
        ax.set_ylabel(f'log({key})')
        ax.legend()
        ax.grid(True, linestyle=':')

    axes[-1].set_xlabel('Time')
    fig.suptitle('Evolution of Parameter Posteriors over Time', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.show()

def plot_final_corner(theta_hist, weights_hist, param_keys, truths):
    """Creates a corner plot of the final parameter posterior distribution."""
    final_particles = theta_hist[-1, :, :]
    final_log_weights = weights_hist[-1, :]
    final_weights = np.exp(final_log_weights - logsumexp(final_log_weights))
    
    # Get truths in the correct order for the corner plot
    truths_list = [truths.get(key) for key in param_keys]

    corner.corner(
        final_particles,
        labels=[f'log({key})' for key in param_keys],
        weights=final_weights,
        truths=truths_list,
        show_titles=True,
        title_kwargs={"fontsize": 12},
        quantiles=[0.16, 0.5, 0.84]
    )
    plt.suptitle("SMC^2 Final Parameter Posterior", fontsize=16, y=1.0)
    plt.show()

def plot_final_state_estimate(dgp_data):
    """
    NOTE: The SMC^2 filter does not produce a single "optimal" state trajectory
    in the same way a Kalman filter does. To plot a final state, one would need
    to run a final particle filter using a representative parameter set (e.g.,
    the weighted mean of the final theta particles). This is left as a potential
    extension. For now, we will focus on the parameter distributions.
    """
    print("\n[NOTE] State trajectory plotting is not implemented for SMC^2 results.")
    print("This requires an additional post-processing step (a final PF run).")
    # A placeholder for future implementation could look like this:
    # 1. Calculate the weighted mean of final_particles to get `optimal_log_theta`.
    # 2. Run `run_auxiliary_pf_worker` with `optimal_log_theta` for the full time history.
    # 3. The returned `u_particles` represent the final state distribution.
    # 4. Calculate the mean and std dev of these particles and plot with `fill_between`.


# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    print(f"Analyzing results from: {RESULTS_FILENAME}\n")

    # Plot 1: Parameter evolution over time
    plot_parameter_evolution(
        theta_particles_hist, 
        log_theta_weights_hist, 
        pred_temporal_coordinates, 
        param_keys, 
        truths_log
    )

    # Plot 2: Final posterior corner plot
    plot_final_corner(
        theta_particles_hist,
        log_theta_weights_hist,
        param_keys,
        truths_log
    )

    # Plot 3: Note on final state estimate
    plot_final_state_estimate(dgp_data)