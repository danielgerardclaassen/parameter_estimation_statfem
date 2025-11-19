"""Contains shared functions for the heat equation simulation.

This module provides a centralized set of functions for setting up the
finite element method (FEM) space, assembling system matrices, solving the
time-stepping PDE, and running a full Extended Kalman Filter (EKF) step.
"""

import numpy as np
import skfem as fem
from skfem.helpers import dot, grad
import scipy.sparse as scsparse
from scipy.spatial.distance import cdist
from typing import Tuple, Dict, List

SOLVE_STEP_DEBUG_COUNTER = 0

# --- Core FEM Model Definitions ---

@fem.BilinearForm
def mass_form(u, v, w) -> float:
    """FEM bilinear form for the mass matrix M."""
    return u * v

@fem.BilinearForm
def stiffness_form(u, v, w) -> float:
    """FEM bilinear form for the stiffness matrix K."""
    return dot(grad(u), grad(v))


# --- Setup and Assembly Functions ---

def setup_fem_space(
    space_config: Dict[str, float]
) -> Tuple[fem.MeshLine, fem.Basis, np.ndarray, np.ndarray]:
    """Initializes the finite element mesh, basis, and boundary indices.

    Args:
        space_config: A dictionary with keys 'n_x_cells', 'x_left', 'x_right'.

    Returns:
        A tuple containing:
            mesh: The 1D mesh.
            basis: The P1 basis on the mesh.
            spatial_coords: The spatial coordinates of the mesh nodes.
            boundary_indices: Indices of the boundary nodes.
    """
    x_s = np.linspace(
        space_config['x_left'],
        space_config['x_right'],
        int(space_config['n_x_cells'])
    )
    mesh = fem.MeshLine(x_s)
    element = fem.ElementLineP1()
    basis = fem.Basis(mesh, element)
    spatial_coords = mesh.p.T

    is_boundary = ((spatial_coords == space_config['x_left']) |
                   (spatial_coords == space_config['x_right']))
    boundary_indices = np.where(is_boundary)[0]
    
    return mesh, basis, spatial_coords, boundary_indices

def assemble_fem_matrices(
    basis: fem.Basis
) -> Tuple[scsparse.csc_matrix, scsparse.csc_matrix]:
    """Assembles the time-invariant mass (M) and stiffness (K) matrices.

    Args:
        basis: The FEM basis for assembly.

    Returns:
        A tuple containing the mass and stiffness matrices.
    """
    M_mat = mass_form.assemble(basis)
    K_mat = stiffness_form.assemble(basis)
    return M_mat, K_mat


# --- System Solver and Boundary Conditions ---

def _apply_bcs_lhs(
    lhs_matrix: scsparse.csc_matrix,
    boundary_indices: np.ndarray
) -> scsparse.csc_matrix:
    """Applies Dirichlet zero boundary conditions to a square LHS matrix."""
    A = lhs_matrix.copy().tolil()
    A[boundary_indices, :] = 0.
    A[:, boundary_indices] = 0.
    A[boundary_indices, boundary_indices] = 1.
    return A.tocsc()

def _apply_bcs_rhs(
    rhs_vector: np.ndarray,
    boundary_indices: np.ndarray
) -> np.ndarray:
    """Applies Dirichlet zero boundary conditions to a RHS vector."""
    b = rhs_vector.copy()
    b[boundary_indices] = 0.
    return b

def solve_time_step(
    prev_state: np.ndarray,
    alpha: float,
    dt: float,
    load_vector: np.ndarray,
    M_mat: scsparse.csc_matrix,
    K_mat: scsparse.csc_matrix,
    boundary_indices: np.ndarray
) -> np.ndarray:
    """Solves for the next state u_{n+1} using the implicit Euler method.

    The discretized PDE is:
        (M + dt*alpha*K) u_{n+1} = M*u_n + dt*L

    Args:
        prev_state: The state vector at time n, u_n.
        alpha: The diffusion parameter.
        dt: The time step size.
        load_vector: The forcing term vector, L.
        M_mat: The mass matrix.
        K_mat: The stiffness matrix.
        boundary_indices: Indices of boundary nodes where BCs are applied.

    Returns:
        The state vector at time n+1, u_{n+1}.
    """
    # --- NEW DIAGNOSTIC BLOCK ---
    # global SOLVE_STEP_DEBUG_COUNTER
    # if SOLVE_STEP_DEBUG_COUNTER < 1:
    #     print("\n" + "-"*50)
    #     print("DEBUGGING INSIDE `solve_time_step` (First Call)")
    #     print(f"    prev_state norm: {np.linalg.norm(prev_state):.4g}")
    #     print(f"    alpha: {alpha:.4f}, dt: {dt:.4f}")
    #     print(f"    load_vector norm: {np.linalg.norm(load_vector):.4g}")
    #     print(f"    load_vector (first 5 vals): {load_vector[:5]}")
    #     SOLVE_STEP_DEBUG_COUNTER += 1
    # # --- END DIAGNOSTIC BLOCK ---

    lhs_unmodified = M_mat + dt * alpha * K_mat
    lhs_modified = _apply_bcs_lhs(lhs_unmodified, boundary_indices)
    
    rhs_unmodified = M_mat @ prev_state + dt * load_vector
    rhs_modified = _apply_bcs_rhs(rhs_unmodified, boundary_indices)

    # # --- NEW DIAGNOSTIC BLOCK 2 ---
    # if SOLVE_STEP_DEBUG_COUNTER < 2:
    #     print(f"    rhs_unmodified norm: {np.linalg.norm(rhs_unmodified):.4g}")
    #     print(f"    rhs_modified norm: {np.linalg.norm(rhs_modified):.4g}")
    #     print("-"*50 + "\n")
    #     SOLVE_STEP_DEBUG_COUNTER += 1
    # # --- END DIAGNOSTIC BLOCK 2 ---
    
    return scsparse.linalg.spsolve(lhs_modified, rhs_modified)


# --- Noise Model Functions ---

def squared_exponential_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    rho: float,
    ell: float
) -> np.ndarray:
    """Computes the squared exponential kernel matrix between two sets of points.

    Args:
        x1: First set of points (shape N1 x D).
        x2: Second set of points (shape N2 x D).
        rho: The kernel amplitude (standard deviation).
        ell: The kernel lengthscale.

    Returns:
        The covariance matrix of shape (N1, N2).
    """
    x1_2d = np.atleast_2d(x1)
    x2_2d = np.atleast_2d(x2)
    dist_sq = cdist(x1_2d, x2_2d, 'sqeuclidean')
    return (rho**2) * np.exp(-0.5 * dist_sq / (ell**2))

def get_process_noise_cov(
    pred_spatial_coords: np.ndarray,
    M_mat: scsparse.csc_matrix,
    K_mat: scsparse.csc_matrix,
    dt: float,
    alpha: float,
    rho: float,
    ell: float,
    boundary_indices: np.ndarray
) -> np.ndarray:
    """Calculates the process noise covariance matrix Q.

    This model assumes a Gaussian Process prior on the forcing term, which
    translates to a structured process noise on the state variable `u`.
    The formula is: Q = dt * A^-1 @ M @ K_force @ M.T @ A^-T
    where A = M + dt*alpha*K and K_force is the GP covariance.

    Args:
        pred_spatial_coords: Spatial coordinates of the model nodes.
        M_mat: Mass matrix.
        K_mat: Stiffness matrix.
        dt: Time step.
        alpha: Diffusion parameter.
        rho: GP amplitude parameter for forcing term.
        ell: GP lengthscale parameter for forcing term.
        boundary_indices: Indices of boundary nodes.

    Returns:
        The process noise covariance matrix Q as a dense NumPy array.
    """
    # Build the inverse of the state transition matrix (A^-1)
    lhs_unmodified = M_mat + dt * alpha * K_mat
    lhs_modified = _apply_bcs_lhs(lhs_unmodified, boundary_indices)
    lhs_inv = scsparse.linalg.inv(lhs_modified)

    # Build the covariance matrix of the underlying GP forcing term
    kernel_matrix = squared_exponential_kernel(
        pred_spatial_coords, pred_spatial_coords, rho, ell
    )
    
    # Form the full process noise covariance Q
    Q_proc = dt * lhs_inv @ M_mat @ kernel_matrix @ M_mat.T @ lhs_inv.T
    
    # Return as a dense array and ensure symmetry for stability
    # Q_dense = Q_proc.toarray()
    # return (Q_dense + Q_dense.T) / 2.0
    return Q_proc


# --- Filtering Functions ---

def run_ekf_predict_step(
    prev_mu_u: np.ndarray,
    prev_P_u: np.ndarray,
    log_theta: np.ndarray,
    M_mat: scsparse.csc_matrix,
    K_mat: scsparse.csc_matrix,
    L_VEC_UNIT_GAMMA: np.ndarray,
    pred_spatial_coords: np.ndarray,
    dt: float,
    boundary_indices: np.ndarray,
    param_keys: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Performs one EKF Predict step for the state `u`."""
    theta = np.exp(log_theta)
    param_dict = dict(zip(param_keys, theta))
    alpha, gamma, rho, ell, _ = (param_dict.get(k) for k in param_keys)

    Q_u = get_process_noise_cov(
        pred_spatial_coords, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices
    )
    load_vector = gamma * L_VEC_UNIT_GAMMA

    pred_mu_u = solve_time_step(
        prev_mu_u, alpha, dt, load_vector, M_mat, K_mat, boundary_indices
    )
    
    lhs_unmodified = M_mat + dt * alpha * K_mat
    lhs_modified = _apply_bcs_lhs(lhs_unmodified, boundary_indices)
    lhs_inv = scsparse.linalg.inv(lhs_modified)
    pred_P_u = lhs_inv @ M_mat @ prev_P_u @ M_mat.T @ lhs_inv.T + Q_u
    # pred_P_u = (pred_P_u + pred_P_u.T) / 2.0

    return pred_mu_u, pred_P_u

def run_ekf_update_step(
    pred_mu_u: np.ndarray,
    pred_P_u: np.ndarray,
    y_obs: np.ndarray,
    H_mat: np.ndarray,
    sigma: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Performs one EKF Update step for the state `u`.

    Args:
        pred_mu_u: The predicted mean of the state.
        pred_P_u: The predicted covariance of the state.
        y_obs: The observation data for the update.
        H_mat: The observation operator matrix.
        sigma: The observation noise standard deviation.

    Returns:
        A tuple containing:
            post_mu_u: The posterior (updated) mean of the state.
            post_P_u: The posterior (updated) covariance of the state.
            y_pred: The predicted observation (H @ pred_mu_u).
            innovation_cov: The innovation covariance (S_k).
    """
    R_obs = (sigma**2) * np.eye(H_mat.shape[0])

    y_pred = H_mat @ pred_mu_u
    innovation = y_obs - y_pred
    innovation_cov = H_mat @ pred_P_u @ H_mat.T + R_obs
    # innovation_cov = (innovation_cov + innovation_cov.T) / 2.0

    K_gain = pred_P_u @ H_mat.T @ np.linalg.inv(innovation_cov)
    
    post_mu_u = pred_mu_u + K_gain @ innovation
    
    I = np.eye(len(post_mu_u))
    post_P_u = (I - K_gain @ H_mat) @ pred_P_u
    # post_P_u = (post_P_u + post_P_u.T) / 2.0

    return post_mu_u, post_P_u, y_pred, innovation_cov

def run_ekf_step(
    prev_mu_u: np.ndarray,
    prev_P_u: np.ndarray,
    log_theta: np.ndarray,
    y_obs: np.ndarray,
    M_mat: scsparse.csc_matrix,
    K_mat: scsparse.csc_matrix,
    H_mat: np.ndarray,
    L_VEC_UNIT_GAMMA: np.ndarray,
    pred_spatial_coords: np.ndarray,
    dt: float,
    boundary_indices: np.ndarray,
    param_keys: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Performs one full Predict-Update cycle of an EKF for the state `u`.

    Args:
        prev_mu_u: Mean of the state at the previous time step.
        prev_P_u: Covariance of the state at the previous time step.
        log_theta: Vector of the log-parameters for this step.
        y_obs: The observation data for the update.
        M_mat, K_mat: Mass and stiffness matrices.
        H_mat: Observation operator matrix.
        L_VEC_UNIT_GAMMA: Pre-assembled unit load vector for gamma.
        pred_spatial_coords: Spatial coordinates of the model nodes.
        dt: Time step.
        boundary_indices: Indices of boundary nodes.
        param_keys: List of parameter names in order.

    Returns:
        A tuple containing:
            post_mu_u: The posterior mean of the state.
            post_P_u: The posterior covariance of the state.
            y_pred: The predicted observation (H @ pred_mu_u).
            innovation_cov: The innovation covariance (S_k).
    """
    # 1. Unpack parameters and compute parameter-dependent matrices
    theta = np.exp(log_theta)
    param_dict = dict(zip(param_keys, theta))
    alpha, gamma, rho, ell, sigma = (param_dict.get(k) for k in param_keys)

    Q_u = get_process_noise_cov(
        pred_spatial_coords, M_mat, K_mat, dt, alpha, rho, ell, boundary_indices
    )
    R_obs = (sigma**2) * np.eye(H_mat.shape[0])
    load_vector = gamma * L_VEC_UNIT_GAMMA

    # 2. EKF PREDICT STEP
    pred_mu_u = solve_time_step(
        prev_mu_u, alpha, dt, load_vector, M_mat, K_mat, boundary_indices
    )
    
    lhs_unmodified = M_mat + dt * alpha * K_mat
    lhs_modified = _apply_bcs_lhs(lhs_unmodified, boundary_indices)
    lhs_inv = scsparse.linalg.inv(lhs_modified)
    pred_P_u = lhs_inv @ M_mat @ prev_P_u @ M_mat.T @ lhs_inv.T + Q_u
    # pred_P_u = (pred_P_u + pred_P_u.T) / 2.0  # Ensure symmetry

    # 3. EKF UPDATE STEP
    y_pred = H_mat @ pred_mu_u
    innovation = y_obs - y_pred
    innovation_cov = H_mat @ pred_P_u @ H_mat.T + R_obs
    # innovation_cov = (innovation_cov + innovation_cov.T) / 2.0  # Ensure symmetry

    # Kalman gain calculation
    K_gain = pred_P_u @ H_mat.T @ np.linalg.inv(innovation_cov)
    
    # Update mean and covariance
    post_mu_u = pred_mu_u + K_gain @ innovation
    I = np.eye(len(post_mu_u))
    post_P_u = (I - K_gain @ H_mat) @ pred_P_u
    # Joseph form for covariance update for better numerical stability
    # post_P_u = (I - K_gain @ H_mat) @ pred_P_u @ (I - K_gain @ H_mat).T + K_gain @ R_obs @ K_gain.T
    # post_P_u = (post_P_u + post_P_u.T) / 2.0 # Ensure symmetry

    return post_mu_u, post_P_u, y_pred, innovation_cov