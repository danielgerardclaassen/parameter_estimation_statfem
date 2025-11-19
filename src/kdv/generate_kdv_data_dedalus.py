# generate_kdv_data_dedalus.py

"""
generate_kdv_data_dedalus.py
Generates the Data Generating Process (DGP) and observations for a modified
KdV equation (with a cubic term) using the Dedalus spectral solver.
The output format is compatible with the project's npz standard.
"""

import numpy as np
import sympy
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

# Try to import dedalus, give a helpful error if not found
try:
    from dedalus import public as de
except ImportError:
    print("Dedalus not found. Please install it: pip install dedalus")
    exit()

# --- Configuration Dictionary for DGP and Observations ---

DGP_OBS_CONFIG = {
    "random_seed": 42,
    "dedalus_settings": {
        "x_start": 0.0,
        "x_end": 20.0,
        "nx_spectral": 1024, # High resolution for solver
        "t_start": 0.0,
        "t_end": 20.0,
        "nt_spectral": 801, # e.g., dt = 0.01 for solver
        "initial_condition": "-0.3 * (1 / cosh(x - 15))**2" ## <-- Initial condition is now a string here
    },
    "dgp_params": {
        "alpha": 1.0,
        "beta": 0.01,
        "epsilon": 20.0, # The cubic term coefficient
        "c": 0.0      # Linear advection, set to 0
    },
    "output_sampling": { # How to downsample the high-res Dedalus output
        "n_x_cells": 240,
        "n_t_cells": 801,
    },
    "obs_params": {
        "sigma_n": 0.01,
        "n_spatial_points": 21,
        "n_temporal_points": 801
    },
    "output_path": "kdv_cubic_data.npz"
}

DEBUGGING = True
SAVING = True

# --- Helper Functions ---

# In generate_kdv_data_dedalus.py

def build_dgp_dedalus(config):
    """Runs the Dedalus 3 solver and returns downsampled ground truth data."""
    print("Building DGP with Dedalus 3 solver...")
    
    settings = config["dedalus_settings"]
    params = config["dgp_params"]
    sampling = config["output_sampling"]
    dtype = np.float64

    # --- Dedalus 3 API Setup ---
    # 1. Coordinate, Distributor, Basis
    xcoord = de.Coordinate('x')
    dist = de.Distributor(xcoord, dtype=dtype)
    xbasis = de.RealFourier(xcoord, size=settings["nx_spectral"], bounds=(settings["x_start"], settings["x_end"]), dealias=3/2)

    # 4. Fields (the variables in our equations)
    u = dist.Field(name='u', bases=xbasis)
    
    # --- FIX IS HERE ---
    # Define all parameters and operators that will be used in the equation string
    # BEFORE creating the problem and passing `locals()` to the namespace.
    alpha = params['alpha']
    beta = params['beta']
    epsilon = params['epsilon']
    c = params['c']
    dx = lambda A: de.Differentiate(A, xcoord)
    
    # 5. Problem setup
    # Pass the current local namespace to the problem. Now Dedalus knows about 'u',
    # 'alpha', 'beta', 'epsilon', 'c', and the operator 'dx'.
    problem = de.IVP([u], namespace=locals())
    
    # 6. Add equation
    # The non-linear terms u*dx(u) and u**3*dx(u) should be on the RHS.
    problem.add_equation("dt(u) + beta*dx(dx(dx(u))) + c*dx(u) = -alpha*u*dx(u) - epsilon*(u**3)*dx(u)")
    # --- END FIX ---
    
    # The rest of the function remains the same...
    solver = problem.build_solver(de.SBDF2)
    solver.stop_iteration = settings["nt_spectral"] - 1
    dt = (settings["t_end"] - settings["t_start"]) / (settings["nt_spectral"] - 1)
    
    x = dist.local_grid(xbasis)
    x_sym = sympy.symbols("x")
    u_init_expr = sympy.sympify(settings["initial_condition"])
    f_u_init = sympy.lambdify(x_sym, u_init_expr, "numpy")
    
    u['g'] = f_u_init(x)
    
    # ... (solver loop and downsampling logic is unchanged) ...
    # Main solver loop
    u_list = [u['g', 1].copy()]
    t_list = [solver.sim_time]

    output_cadence = int(np.floor(settings["nt_spectral"] / (sampling["n_t_cells"] - 1)))

    for i in tqdm(range(settings["nt_spectral"] - 1), desc="Dedalus Steps"):
        solver.step(dt)
        if (solver.iteration % output_cadence == 0) and (len(u_list) < sampling["n_t_cells"]):
            # --- AND THE FIX IS HERE TOO ---
            u_list.append(u['g', 1].copy())
            t_list.append(solver.sim_time)
            
    # u_full_res_list = [u['g', 1].copy() for u in u_list] # If u_list contains Field objects
    t_grid_final = np.array(t_list)
    u_full_res = np.array(u_list) # High-res data shape: (nt, nx_spectral)
    x_spectral = x.flatten() # High-res grid from Dedalus

    # --- START NEW FIX: INTERPOLATION ---
    sampling = config["output_sampling"]
    
    # 1. Create the clean, desired output grid using linspace
    x_grid_final = np.linspace(settings["x_start"], settings["x_end"], sampling["n_x_cells"])
    
    # 2. Create an empty array to hold the interpolated data
    u_grid_final = np.zeros((len(t_grid_final), len(x_grid_final)))
    
    # 3. Interpolate each time step from the high-res Dedalus grid to the clean output grid
    for i in range(len(t_grid_final)):
        # np.interp needs periodic handling for the last point
        u_grid_final[i, :] = np.interp(x_grid_final, x_spectral, u_full_res[i, :], period=settings["x_end"])
    
    return u_grid_final, x_grid_final, t_grid_final

def sample_grid_points(
    n_points: int,
    coordinates: np.ndarray,
    method: str,
    rng,
    include_endpoints: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Selects a subset of indices and coordinates from a grid."""
    source_coords = coordinates.flatten()
    if include_endpoints:
        selectable_indices = np.arange(len(source_coords))
    else:
        selectable_indices = np.arange(1, len(source_coords) - 1)

    if n_points > len(selectable_indices):
        raise ValueError("n_points > number of available coordinates.")

    if method == 'equal':
        sampled_subset_indices = np.round(np.linspace(0, len(selectable_indices) - 1, n_points)).astype(int)
    elif method == 'random':
        sampled_subset_indices = rng.choice(len(selectable_indices), n_points, replace=False)
        sampled_subset_indices.sort()
    else:
        raise ValueError("Method must be 'equal' or 'random'.")

    final_indices = selectable_indices[sampled_subset_indices]
    final_coords = source_coords[final_indices]
    return final_indices, final_coords

def sample_periodic_grid(
    n_points: int,
    dgp_coords: np.ndarray,
    domain_bounds: tuple
) -> tuple[np.ndarray, np.ndarray]:
    """
    Selects n_points that are perfectly equally spaced on a periodic domain.
    """
    domain_start, domain_end = domain_bounds
    domain_length = domain_end - domain_start
    
    # 1. Calculate the ideal, perfectly spaced coordinates
    ideal_obs_coords = domain_start + np.arange(n_points) * (domain_length / n_points)
    
    # 2. For each ideal coordinate, find the index of the closest point in the dgp_coords grid
    obs_indices = np.array([np.argmin(np.abs(dgp_coords - loc)) for loc in ideal_obs_coords])
    
    # 3. Get the actual coordinates at those indices
    actual_obs_coords = dgp_coords[obs_indices]
    
    return obs_indices, actual_obs_coords

def build_obs(
    dgp_u: np.ndarray,
    x_coords: np.ndarray,
    t_coords: np.ndarray,
    obs_params: dict,
    rng,
    domain_bounds: tuple # <-- Add new argument
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsamples the DGP and adds noise to create observations."""
    print("Building observations...")

    # --- START FIX ---
    # We must allow sampling of the boundary points to match the requested number of points.
    obs_spatial_indices, obs_spatial_coords = sample_periodic_grid(
        obs_params['n_spatial_points'], x_coords, domain_bounds
    )
    obs_temporal_indices, obs_temporal_coords = sample_grid_points(
        obs_params['n_temporal_points'], t_coords, method='equal', rng=rng, include_endpoints=True
    )
    # --- END FIX ---
    true_obs_u = dgp_u[np.ix_(obs_temporal_indices, obs_spatial_indices)]
    noise = rng.normal(0, obs_params['sigma_n'], true_obs_u.shape)
    obs_u = true_obs_u + noise
    return obs_u, obs_spatial_coords, obs_temporal_coords

# --- Main Execution ---

def main():
    """Main script execution."""
    ## <-- FIX: Move all setup logic inside main() for better encapsulation.
    rng = np.random.default_rng(DGP_OBS_CONFIG["random_seed"])
    obs_params = DGP_OBS_CONFIG["obs_params"]

    script_path = Path(__file__).resolve()
    project_root = script_path.parent
    output_path = project_root / "data" / "kdv" / DGP_OBS_CONFIG['output_path']
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    ## <-- FIX: The main function now calls the dedalus builder directly.
    ## The initial condition is handled inside build_dgp_dedalus via the config string.
    dgp_u, dgp_spatial_coords, dgp_temporal_coords = build_dgp_dedalus(DGP_OBS_CONFIG)

    # Generate the noisy, sparse observations from the DGP results
    obs_u, obs_spatial_coords, obs_temporal_coords = build_obs(
        dgp_u, dgp_spatial_coords, dgp_temporal_coords, obs_params, rng,
        domain_bounds=(DGP_OBS_CONFIG["dedalus_settings"]["x_start"], DGP_OBS_CONFIG["dedalus_settings"]["x_end"])
    )
    
    if DEBUGGING:
        print("Generating debug plots...")
        plt.figure(figsize=(10, 6))
        
        ## <-- FIX: Swapped axes for contourf. X should be time, Y should be space. Z needs to be transposed.
        plt.contourf(dgp_spatial_coords.flatten(),dgp_temporal_coords, dgp_u, levels=50, cmap='viridis')
        plt.colorbar(label='u(x, t)')
        
        # Overlay observation points
        X_obs, T_obs  = np.meshgrid(obs_spatial_coords, obs_temporal_coords)
        ## <-- FIX: Swapped axes for scatter to match contour plot axes.
        plt.scatter( X_obs.flatten(), T_obs.flatten(), s=20, c='red', marker='x', label='Observation Points')
        
        plt.ylabel('Time (t)')
        plt.xlabel('Space (x)')
        plt.title('KdV DGP (Dedalus) with Observation Locations')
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