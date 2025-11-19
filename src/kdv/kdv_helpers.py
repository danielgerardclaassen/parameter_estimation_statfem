"""
kdv_helpers.py

Contains shared functions for the Korteweg-de Vries (KdV) simulation and
Extended Kalman Filter (EKF) implementation.

This module provides functions for:
- Setting up the Finite Element Method (FEM) space.
- Assembling system matrices for a mixed P1/P0Nodal formulation.
- Solving the nonlinear PDE time-step using a Newton-Raphson method.
- Running the Predict and Update steps of an Extended Kalman Filter.
"""
from typing import Tuple, Dict

import numpy as np
import skfem as fem
from skfem.element import ElementH1
from skfem.helpers import grad
from skfem.refdom import RefLine
import scipy.sparse as scsparse
from scipy.sparse.linalg import splu
from scipy.spatial.distance import cdist
import logging
logger = logging.getLogger(__name__) # Use the module's name

# --- 1. Custom Finite Element Definition ---

class ElementLineP0Nodal(ElementH1):
    """A modified P0 element with nodal DOFs for mixed formulations."""
    nodal_dofs = 1
    doflocs = np.array([[0.], [1.]])
    maxdeg = 0
    dofnames = ['u']
    refdom = RefLine

    def lbasis(self, X, i):
        if i == 0:
            phi = 1. + 0. * X[0]
            dphi = 0. * X
        elif i == 1:
            phi = 0. * X[0]
            dphi = 0. * X
        else:
            self._index_error()
        return phi, dphi

# --- 2. Core FEM Model Definitions ---

@fem.BilinearForm
def mass_form(u, v, w) -> float:
    """FEM bilinear form for the mass matrix M."""
    return u * v

@fem.BilinearForm
def mixed_form(u, v, w) -> float:
    """FEM bilinear form for the mixed derivative matrix K."""
    return grad(u)[0] * v

# --- 3. Setup and Assembly Functions ---

def setup_kdv_space(
    space_config: Dict
) -> Tuple[fem.MeshLine, fem.Basis, fem.Basis, np.ndarray]:
    """Initializes the FEM mesh and bases for the KdV system."""
    x_s = np.linspace(
        space_config['x_left'],
        space_config['x_right'],
        int(space_config['n_x_cells'])
    )
    mesh = fem.MeshLine(x_s)
    u_element = fem.ElementLineP1()
    u_basis = fem.Basis(mesh, u_element)
    v_element = ElementLineP0Nodal()
    v_basis = fem.Basis(mesh, v_element)
    spatial_coords = mesh.p.T
    return mesh, u_basis, v_basis, spatial_coords

def assemble_kdv_matrices(
    u_basis: fem.Basis, v_basis: fem.Basis
) -> Tuple[scsparse.csr_matrix, scsparse.csr_matrix]:
    """Assembles time-invariant matrices with periodic boundary conditions."""
    mass_mat_np = mass_form.assemble(u_basis, v_basis).toarray()
    mass_mat_np[-1, -1] = mass_mat_np[-1, 0] = mass_mat_np[0, 0]
    
    mixed_mat_np = mixed_form.assemble(u_basis, v_basis).toarray()
    mixed_mat_np[-1, -1] = mixed_mat_np[0, 0]
    mixed_mat_np[-1, 0] = mixed_mat_np[0, 1]

    mass_mat_s = scsparse.csr_matrix(mass_mat_np)
    mixed_mat_s = scsparse.csr_matrix(mixed_mat_np)
    
    return mass_mat_s, mixed_mat_s

# --- 4. Newton Solver for the PDE ---

def _kdv_residual(
    params: Dict, dt: float, state_curr: np.ndarray, state_prev: np.ndarray,
    M: scsparse.csr_matrix, K: scsparse.csr_matrix
) -> np.ndarray:
    """Computes the residual vector F(U_curr) for the Newton solver."""
    u, w, v = np.split(state_curr, 3)
    u_prev, _, _ = np.split(state_prev, 3)
    
    c1 = u - u_prev
    c2 = u + u_prev
    c3 = w + np.zeros_like(w) # w_prev is not used in this formulation
    c4 = v + np.zeros_like(v) # v_prev is not used in this formulation

    F1 = (M @ c1 +
          (dt * params['nu']) * (M @ (c2 / 2)) +
          (dt * params['alpha']) * (K @ (c2**2 / 4)) / 2 +
          (dt * params['beta']) * (K @ (c3 / 2)) +
          (dt * params['c']) * (K @ (c2 / 2)))
    F2 = M @ (c3 / 2) - K @ (c4 / 2)
    F3 = M @ (c4 / 2) - K @ (c2 / 2)
    
    return np.concatenate((F1, F2, F3))

def _kdv_jacobian(
    params: Dict, dt: float, u_curr: np.ndarray, u_prev: np.ndarray,
    M: scsparse.csr_matrix, K: scsparse.csr_matrix
) -> scsparse.csr_matrix:
    """Computes the Jacobian matrix J = dF/dU_curr for the Newton solver."""
    n_x = M.shape[0]
    u_avg = (u_curr + u_prev) / 2
    
    J11_linear = M + (dt * params['nu'] / 2) * M + (dt * params['c'] / 2) * K
    nonlinear_term = K.multiply(u_avg)
    J11 = J11_linear + (dt * params['alpha'] / 2) * nonlinear_term
    
    J12 = (dt * params['beta'] / 2) * K
    J22 = 0.5 * M
    J23 = -0.5 * K
    J31 = -0.5 * K
    J33 = 0.5 * M
    
    Z = scsparse.csr_matrix((n_x, n_x))
    
    return scsparse.bmat([
        [J11, J12, Z],
        [Z,   J22, J23],
        [J31, Z,   J33]
    ], format='csr')

def solve_kdv_time_step(
    state_prev: np.ndarray, params: Dict, time_config: Dict,
    matrices: Tuple[scsparse.csr_matrix, scsparse.csr_matrix], solver_config: Dict
) -> np.ndarray:
    """Solves for the next state U_{n+1} using a Newton-Raphson solver."""
    M, K = matrices
    dt = time_config['dt']
    state_guess = state_prev.copy()
    
    for _ in range(solver_config['max_iters']):
        u_guess, u_prev = state_guess[:M.shape[0]], state_prev[:M.shape[0]]
        
        f_curr = _kdv_residual(params, dt, state_guess, state_prev, M, K)
        j_curr = _kdv_jacobian(params, dt, u_guess, u_prev, M, K)
        
        try:
            shift = scsparse.linalg.spsolve(j_curr.tocsc(), -f_curr)
        except (RuntimeError, np.linalg.LinAlgError):
            print("ERROR in solver: Linear solver failed.")
            return np.full_like(state_guess, np.nan)
        
        if np.any(np.isnan(shift)):
            print("ERROR in solver: Newton step resulted in NaN.")
            return np.full_like(state_guess, np.nan)

        state_guess += shift
        if np.linalg.norm(shift) < solver_config['newton_tol']:
            return state_guess
            
    # If the loop finishes without converging
    print("Warning: Newton solver did not converge within max iterations.")
    return state_guess

# --- 5. EKF Implementation Functions ---

def squared_exponential_kernel(
    x1: np.ndarray, x2: np.ndarray, rho: float, ell: float
) -> np.ndarray:
    """Computes the squared exponential kernel matrix."""
    dist_sq = cdist(np.atleast_2d(x1).T, np.atleast_2d(x2).T, 'sqeuclidean')
    return (rho**2) * np.exp(-0.5 * dist_sq / (ell**2))

def _stabilized_solve(A, B, nugget=1e-9):
    """Robustly solves A @ x = B for x, where A may be ill-conditioned."""
    n = A.shape[0]
    A_reg = A + nugget * scsparse.identity(n, format='csc')
    try:
        return splu(A_reg).solve(B)
    except (RuntimeError, np.linalg.LinAlgError):
        # Fallback to a more robust but slower least-squares solver
        return np.linalg.lstsq(A_reg.toarray(), B, rcond=None)[0]

def get_jacobian_E_mat(
    params: Dict, dt: float, u_curr: np.ndarray, u_prev: np.ndarray,
    M: scsparse.csr_matrix, K: scsparse.csr_matrix
) -> scsparse.csc_matrix:
    """Calculates the J11 block of the Newton Jacobian, used in the EKF."""
    u_avg = (u_curr + u_prev) / 2
    E = (M + (dt * params['nu'] / 2) * M + (dt * params['c'] / 2) * K +
         (dt * params['alpha'] / 2) * K.multiply(u_avg))
    return E.tocsc()

def _get_propagator_c1(
    u_curr: np.ndarray, u_prev: np.ndarray, params: Dict, dt: float,
    M: scsparse.csr_matrix, K: scsparse.csr_matrix
) -> np.ndarray:
    """Calculates the blockwise propagator c1 = (J_{n+1}^{-1})_{1,1}."""
    n_x = M.shape[0]
    E_mat = get_jacobian_E_mat(params, dt, u_curr, u_prev, M, K)
    F_mat = (dt * params['beta'] / 2) * K
    J_mat, Kj_mat, L_mat, N_mat = 0.5 * M, -0.5 * K, -0.5 * K, 0.5 * M
    I_nx = np.eye(n_x)

    # Solve systems using the stabilized solver
    E_inv = _stabilized_solve(E_mat, I_nx)
    E_inv_F = E_inv @ F_mat.toarray()
    J_inv_Kj = _stabilized_solve(J_mat.tocsc(), Kj_mat.toarray())
    L_E_inv = L_mat @ E_inv
    L_E_inv_F = L_mat @ E_inv_F
    
    # Form the inner term to be inverted
    INNER_dense = (L_E_inv_F @ J_inv_Kj) + N_mat.toarray()
    X = _stabilized_solve(scsparse.csc_matrix(INNER_dense), L_E_inv)

    term2 = (E_inv_F @ J_inv_Kj) @ X
    c1 = E_inv - term2
    return c1

def run_kdv_ekf_predict_step(
    prev_mu_u: np.ndarray, prev_P_u: np.ndarray, jacobian_prev: np.ndarray,
    params: Dict, time_config: Dict, space_config: Dict,
    matrices: Tuple[scsparse.csr_matrix, scsparse.csr_matrix], solver_config: Dict
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Performs one EKF Predict step."""
    M, K = matrices
    dt = time_config['dt']
    n_x = M.shape[0]
    
    # 1. Propagate the mean using the deterministic solver
    dx = (space_config['x_right'] - space_config['x_left']) / (n_x - 1)
    v_prev = np.gradient(prev_mu_u, dx)
    w_prev = np.gradient(v_prev, dx)
    state_prev = np.concatenate([prev_mu_u, w_prev, v_prev])
    
    state_pred = solve_kdv_time_step(state_prev, params, time_config, matrices, solver_config)
    
    if np.any(np.isnan(state_pred)):
        logger.warning("Solver returned NaN during mean propagation.")
        nan_array = np.full_like(prev_mu_u, np.nan)
        return nan_array, nan_array, nan_array
    
    pred_mu_u = state_pred[:n_x]

    # 2. Propagate the covariance using the two-step formula
    Z1_mat = jacobian_prev @ prev_P_u @ jacobian_prev.T
    c1 = _get_propagator_c1(pred_mu_u, prev_mu_u, params, dt, M, K)
    cov_1 = c1 @ Z1_mat @ c1.T

    # 3. Add process noise
    coords = np.linspace(space_config['x_left'], space_config['x_right'], n_x)
    K_force = squared_exponential_kernel(coords, coords, params['rho'], params['ell'])
    cov_2 = dt * (c1 @ M.toarray() @ K_force @ M.toarray().T @ c1.T)
    
    pred_P_u = cov_1 + cov_2
    
    # 4. Get the current Jacobian to pass to the next step
    jacobian_curr = get_jacobian_E_mat(params, dt, pred_mu_u, prev_mu_u, M, K).toarray()
    if not np.all(np.isfinite(pred_P_u)):
            logger.critical("NaN detected in final predicted covariance (pred_P_u).")
            logger.critical(f"  Norm of cov_1: {np.linalg.norm(cov_1):.4g}")
            logger.critical(f"  Norm of cov_2: {np.linalg.norm(cov_2):.4g}")
    # 5. Regularize and return
    pred_P_u = (pred_P_u + pred_P_u.T) / 2.0 + np.eye(n_x) * 1e-12
    return pred_mu_u, pred_P_u, jacobian_curr

def run_kdv_ekf_update_step(
    pred_mu_u: np.ndarray, pred_P_u: np.ndarray, y_obs: np.ndarray,
    H_mat: np.ndarray, sigma_obs: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Performs one EKF Update step."""
    R_obs = (sigma_obs**2) * np.eye(H_mat.shape[0])

    y_pred = H_mat @ pred_mu_u
    innovation = y_obs - y_pred
    innovation_cov = H_mat @ pred_P_u @ H_mat.T + R_obs
    innovation_cov = (innovation_cov + innovation_cov.T) / 2.0

    # Use robust pseudo-inverse for Kalman gain calculation
    K_gain = pred_P_u @ H_mat.T @ np.linalg.pinv(innovation_cov)
    
    post_mu_u = pred_mu_u + K_gain @ innovation
    
    I = np.eye(len(post_mu_u))
    post_P_u = (I - K_gain @ H_mat) @ pred_P_u
    post_P_u = (post_P_u + post_P_u.T) / 2.0

    return post_mu_u, post_P_u, y_pred, innovation_cov