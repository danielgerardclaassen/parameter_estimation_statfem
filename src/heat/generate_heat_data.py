"""
generate_heat_data.py
Generates dgp and observations for the heat equation via finite elements accoring to input model and parameters.
"""

import numpy as np
from pathlib import Path
import skfem as fem
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

import heat_helpers as hh

# configuration dictionary for dgp/obs

DGP_OBS_CONFIG = {
    "random_seed": 41,
    "space": {
        "n_x_cells": 64,
        "x_left": 0.0,
        "x_right": 1.0,
    },
    "time": {
        "t_left": 0.0,
        "t_right": 0.5,
        "n_t_cells": 50,
    },
    "dgp_params": {
        "alpha": 1.0,
        "beta": 8.0,
        "gamma": 1.0,
    },
    "obs_params": {
        "sigma_n": 0.005,
        "n_spatial_points": 3,
        "n_temporal_points": 48
    },
    "output_path": "heat_equation_data.npz"
}

DEBUGGING = False
SAVING = True

rng = np.random.default_rng(DGP_OBS_CONFIG["random_seed"])

x_left = DGP_OBS_CONFIG['space']['x_left']
x_right = DGP_OBS_CONFIG['space']['x_right']
n_dgp_x = DGP_OBS_CONFIG['space']['n_x_cells']

t_left = DGP_OBS_CONFIG['time']['t_left']
t_right = DGP_OBS_CONFIG['time']['t_right']
n_dgp_t = DGP_OBS_CONFIG['time']['n_t_cells']

true_alpha = DGP_OBS_CONFIG['dgp_params']['alpha']
true_beta = DGP_OBS_CONFIG['dgp_params']['beta']
true_gamma = DGP_OBS_CONFIG['dgp_params']['gamma']

true_sigma_n = DGP_OBS_CONFIG['obs_params']['sigma_n']
n_obs_x = DGP_OBS_CONFIG['obs_params']['n_spatial_points']
n_obs_t = DGP_OBS_CONFIG['obs_params']['n_temporal_points']

script_path = Path(__file__).resolve()
project_root = script_path.parent.parent.parent
output_path = project_root / "data" / "heat" / DGP_OBS_CONFIG['output_path']
output_path.parent.mkdir(parents=True, exist_ok=True)

mesh, basis, dgp_spatial_coordinates, boundary_indices = hh.setup_fem_space(DGP_OBS_CONFIG['space'])
M_matrix, K_matrix = hh.assemble_fem_matrices(basis)

dgp_temporal_coordinates = np.linspace(t_left, t_right, n_dgp_t)
dt = dgp_temporal_coordinates[1] - dgp_temporal_coordinates[0]

@fem.LinearForm
def load_form(v, w):
    f = w.beta * np.cos(np.pi * 12 * w.x[0]) + w.gamma
    return f * v

def build_dgp(n_t = n_dgp_t,
              n_x = n_dgp_x,
              alpha = true_alpha,
              beta = true_beta,
              gamma = true_gamma):
    dgp_u = np.zeros((n_t, n_x))
    for i in tqdm(range(n_t - 1)):
        load_vector = load_form.assemble(basis, beta=beta, gamma=gamma)
        dgp_u[i+1,:] = hh.solve_time_step(
            prev_state = dgp_u[i,:],
            alpha = alpha,
            dt = dt,
            load_vector = load_vector,
            M_mat = M_matrix,
            K_mat = K_matrix,
            boundary_indices = boundary_indices
        )
    return dgp_u

def sample_grid_points(n_points,
                       coordinates,
                       method,
                       include_endpoints = False,
                       endpoints = (1,-1),
                       rng = rng):
    
    source_coordinates = coordinates.flatten()
    lendpoint = endpoints[0]
    rendpoint = endpoints[-1]

    if not include_endpoints:
        modified_coordinates = source_coordinates[lendpoint:rendpoint]
        original_indices_subset = np.arange(len(source_coordinates))[lendpoint:rendpoint]
    else:
        modified_coordinates = source_coordinates
        original_indices_subset = np.arange(len(source_coordinates))

    if n_points > len(modified_coordinates):
        raise ValueError("n_points cannot be greater than the number of available coordinates.")
    
    if method == 'equal':
        ideal_indices_float = np.linspace(0, len(modified_coordinates) - 1, n_points)
        
        subset_indices = np.round(ideal_indices_float).astype(int)
        
        final_indices = original_indices_subset[subset_indices]
    elif method == 'random':
        modified_indices = np.arange(len(modified_coordinates))
        final_indices = rng.choice(modified_indices, n_points, replace=False) if include_endpoints else (rng.choice(modified_indices, n_points, replace=False) + lendpoint * np.ones(n_points)).astype(int)
        final_indices.sort()

    else:
        raise ValueError(f"Unknown method '{method}'. Choose 'equal' or 'random'.")

    final_indices = np.unique(final_indices)
    final_coords = source_coordinates[final_indices]

    return final_indices, final_coords

def build_obs(dgp_u,
              x_coordinates,
              t_coordinates,
              method_x='equal',
              method_y='equal',
              n_obs_x = n_obs_x,
              n_obs_t = n_obs_t,
              endpoints_x = (1,-1), #(16, -16) for run3
              endpoints_t = (1,-1),
              sigma = true_sigma_n,
              rng = rng):
    obs_spatial_indices, obs_spatial_coordinates = sample_grid_points(n_obs_x, x_coordinates, method=method_x, endpoints=endpoints_x)
    obs_temporal_indices, obs_temporal_coordinates = sample_grid_points(n_obs_t, t_coordinates, method=method_y, endpoints=endpoints_t)
    if DEBUGGING:
        print(f"len of  obs spatial indices: {len(obs_spatial_indices)}")
        print(f"len of obs spatial coordinates: {len(obs_spatial_coordinates)}")

        print(f"len of obs temporal indices: {len(obs_temporal_indices)}")
        print(f"len of obs temporal coordinates: {len(obs_temporal_coordinates)}")

        print(f"obs spatial: {obs_spatial_coordinates}")

    obs_u = dgp_u[np.ix_(obs_temporal_indices, obs_spatial_indices)]

    obs_u += rng.normal(0, sigma, obs_u.shape)

    return obs_u, obs_spatial_coordinates, obs_temporal_coordinates

def main():
    dgp_u = build_dgp()
    obs_u, obs_spatial_coordinates, obs_temporal_coordinates = build_obs(dgp_u, 
                                                                         dgp_spatial_coordinates, 
                                                                         dgp_temporal_coordinates)
    
    if DEBUGGING:
        to_be_plotted_indices = np.linspace(0, n_dgp_t-1, 5, dtype=np.int8)
        for index in to_be_plotted_indices:
            plt.plot(dgp_spatial_coordinates, dgp_u[index, :])
        plt.ylabel(r'$u$')
        plt.ylabel(r'$t$')
        plt.show()

        print(rf"obs temp coords: {obs_temporal_coordinates}")
        print(rf"dgp temp coords: {dgp_temporal_coordinates}")

        dgp_x, dgp_y = np.meshgrid(dgp_spatial_coordinates, dgp_temporal_coordinates)
        obs_x, obs_y = np.meshgrid(obs_spatial_coordinates, obs_temporal_coordinates)
        plt.scatter(dgp_x, dgp_y, label='dgp', s=0.5, c=dgp_u)
        plt.scatter(obs_x, obs_y, label='obs', s=3.0, c=obs_u)
        plt.colorbar()
        plt.legend()
        plt.show()
    
    if SAVING:
        print(rf"Saving to {output_path}...")
        config_str = json.dumps(DGP_OBS_CONFIG)
        np.savez_compressed(
            output_path,
            config = config_str,
            dgp_u = dgp_u,
            dgp_spatial_coordinates = dgp_spatial_coordinates,
            dgp_temporal_coordinates = dgp_temporal_coordinates,
            obs_u = obs_u,
            obs_spatial_coordinates = obs_spatial_coordinates,
            obs_temporal_coordinates = obs_temporal_coordinates
        )

if __name__ == "__main__":
    main()