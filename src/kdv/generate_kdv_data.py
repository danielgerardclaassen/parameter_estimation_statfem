"""
generate_kdv_data.py
Generates the Data Generating Process (DGP) and observations for the 
Korteweg-de Vries (KdV) equation via finite elements according to input 
model and parameters.
"""

import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

# Import our newly created KdV helper module
import kdv_helpers as kh

# --- Configuration Dictionary for DGP and Observations ---

DGP_OBS_CONFIG = {
    "random_seed": 42,
    "space": {
        "n_x_cells": 120,   # High resolution for the ground truth
        "x_left": 0.0,
        "x_right": 20.0,    # Larger domain to let the soliton propagate
    },
    "time": {
        "t_start": 0.0,
        "t_end": 50.0,
        "n_t_cells": 501,   # e.g., dt = 0.1
    },
    "dgp_params": {         # True physical parameters for the simulation
        "alpha": 1.0,
        "beta": 0.01,
        "c": 0.1,
        "nu": 0.0,
    },
    "obs_params": {
        "sigma_n": 0.01,    # Observation noise standard deviation
        "n_spatial_points": 8,
        "n_temporal_points": 100
    },
    "output_path": "kdv_equation_data.npz"
}

DEBUGGING = True
SAVING = True

# --- 1. Setup ---

# Initialize random number generator for reproducibility
rng = np.random.default_rng(DGP_OBS_CONFIG["random_seed"])

# Unpack configuration for clarity
space_config = DGP_OBS_CONFIG['space']
time_config = DGP_OBS_CONFIG['time']
dgp_params = DGP_OBS_CONFIG['dgp_params']
obs_params = DGP_OBS_CONFIG['obs_params']

# Configure output path
script_path = Path(__file__).resolve()
project_root = script_path.parent  # Adjust if your project structure is different
output_path = project_root / "data" / "kdv" / DGP_OBS_CONFIG['output_path']
output_path.parent.mkdir(parents=True, exist_ok=True)

# Setup FEM space and assemble system matrices using helpers
mesh, u_basis, v_basis, dgp_spatial_coords = kh.setup_kdv_space(space_config)
matrices = kh.assemble_kdv_matrices(u_basis, v_basis)
n_x = u_basis.N

# Setup time coordinates
dgp_temporal_coords = np.linspace(time_config['t_start'], time_config['t_end'], time_config['n_t_cells'])
dt = dgp_temporal_coords[1] - dgp_temporal_coords[0]
time_config['dt'] = dt  # Add dt to config for the solver

# --- 2. Data Generation Functions ---

def build_dgp(
    initial_state: np.ndarray,
    n_t: int = time_config['n_t_cells'],
) -> np.ndarray:
    """
    Runs the deterministic KdV solver to generate the ground truth data.
    """
    print("Building Data Generating Process (DGP)...")
    
    # We only store the history of u, but need the full state for the solver
    u_hist = np.zeros((n_t, n_x))
    u_hist[0, :] = initial_state[:n_x]
    current_state = initial_state
    
    solver_config = {'newton_tol': 1e-6, 'max_iters': 15}

    for i in tqdm(range(n_t - 1)):
        next_state = kh.solve_kdv_time_step(
            state_prev=current_state,
            params=dgp_params,
            time_config=time_config,
            matrices=matrices,
            solver_config=solver_config
        )
        if np.any(np.isnan(next_state)):
            raise RuntimeError(f"DGP simulation failed at step {i}. Check parameters.")
        
        current_state = next_state
        u_hist[i + 1, :] = current_state[:n_x]
        
    return u_hist

def sample_grid_points(
    n_points: int,
    coordinates: np.ndarray,
    method: str = 'equal',
    include_endpoints: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Selects a subset of indices and coordinates from a grid. (Generic utility)
    """
    source_coords = coordinates.flatten()
    
    # Define the pool of indices to sample from
    if include_endpoints:
        selectable_indices = np.arange(len(source_coords))
    else:
        selectable_indices = np.arange(1, len(source_coords) - 1)

    if n_points > len(selectable_indices):
        raise ValueError("n_points > number of available coordinates.")

    if method == 'equal':
        # Select equally spaced points
        sampled_subset_indices = np.round(np.linspace(0, len(selectable_indices) - 1, n_points)).astype(int)
    elif method == 'random':
        # Select random points
        sampled_subset_indices = rng.choice(len(selectable_indices), n_points, replace=False)
        sampled_subset_indices.sort()
    else:
        raise ValueError("Method must be 'equal' or 'random'.")

    final_indices = selectable_indices[sampled_subset_indices]
    final_coords = source_coords[final_indices]
    
    return final_indices, final_coords

def build_obs(
    dgp_u: np.ndarray,
    x_coords: np.ndarray,
    t_coords: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Subsamples the DGP and adds noise to create observations.
    """
    print("Building observations...")
    
    obs_spatial_indices, obs_spatial_coords = sample_grid_points(
        obs_params['n_spatial_points'], x_coords, method='equal'
    )
    obs_temporal_indices, obs_temporal_coords = sample_grid_points(
        obs_params['n_temporal_points'], t_coords, method='equal'
    )

    # Use np.ix_ to perform advanced indexing on the grid
    true_obs_u = dgp_u[np.ix_(obs_temporal_indices, obs_spatial_indices)]

    # Add Gaussian noise
    noise = rng.normal(0, obs_params['sigma_n'], true_obs_u.shape)
    obs_u = true_obs_u + noise

    return obs_u, obs_spatial_coords, obs_temporal_coords


# --- 3. Main Execution ---

def main():
    """Main script execution."""
    # Define the initial condition for the KdV soliton
    def sech(x):
        return 1 / np.cosh(x)

    u_0 = -0.3 * (sech(dgp_spatial_coords.flatten() - 15.0))**2 # Start soliton at x=10
    dx = space_config['x_right'] / (n_x - 1)
    w_0 = np.gradient(np.gradient(u_0, dx), dx) # w is the second derivative
    v_0 = np.gradient(u_0, dx)                 # v is the first derivative
    
    initial_state = np.concatenate([u_0, w_0, v_0])

    # Generate the high-resolution ground truth
    dgp_u = build_dgp(initial_state)

    # Generate the noisy, sparse observations
    obs_u, obs_spatial_coords, obs_temporal_coords = build_obs(
        dgp_u, dgp_spatial_coords, dgp_temporal_coords
    )
    
    if DEBUGGING:
        plt.figure(figsize=(10, 6))
        plt.contourf( dgp_spatial_coords.flatten(), dgp_temporal_coords, dgp_u, levels=50, cmap='viridis')
        plt.colorbar(label='u(x, t)')
        # Overlay observation points
        T_obs, X_obs = np.meshgrid(obs_temporal_coords, obs_spatial_coords)
        plt.scatter(X_obs.flatten(), T_obs.flatten(),  s=10, c='red', marker='x', label='Observation Points')
        plt.ylabel('Time (t)')
        plt.xlabel('Space (x)')
        plt.title('KdV DGP with Observation Locations')
        plt.legend()
        plt.show()
    
    if SAVING:
        print(f"Saving data to {output_path}...")
        config_str = json.dumps(DGP_OBS_CONFIG, indent=4)
        np.savez_compressed(
            output_path,
            config=config_str,
            dgp_u=dgp_u,
            dgp_spatial_coordinates=dgp_spatial_coords,
            dgp_temporal_coordinates=dgp_temporal_coords,
            obs_u=obs_u,
            obs_spatial_coordinates=obs_spatial_coords,
            obs_temporal_coordinates=obs_temporal_coords
        )
        print("Save complete.")

if __name__ == "__main__":
    main()