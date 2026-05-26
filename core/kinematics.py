"""
Kinematics calculations for the 3-axis nested rotational motion platform.

This module computes angular velocities, angular accelerations, and orientation
matrices for each axis in the nested rotation system.

The system uses nested rotations where:
- Axis 1 (outer): rotates about fixed global Z-axis
- Axis 2 (middle): rotates about Axis 1's Y-axis  
- Axis 3 (inner): rotates about Axis 2's X-axis
"""

import numpy as np
from typing import Dict, Tuple
from dataclasses import dataclass

from .transformations import (
    rotation_matrix, compose_rotations,
    skew_symmetric_matrix
)


@dataclass
class KinematicState:
    """Container for kinematic state at a single time instant."""
    time: float
    
    # Individual axis angles, velocities, accelerations
    theta1: float = 0.0  # Outer axis (Z-rotation)
    theta2: float = 0.0  # Middle axis (Y-rotation)
    theta3: float = 0.0  # Inner axis (X-rotation)
    
    omega1: float = 0.0  # Angular velocity axis 1
    omega2: float = 0.0  # Angular velocity axis 2  
    omega3: float = 0.0  # Angular velocity axis 3
    
    alpha1: float = 0.0  # Angular acceleration axis 1
    alpha2: float = 0.0  # Angular acceleration axis 2
    alpha3: float = 0.0  # Angular acceleration axis 3
    
    # Rotation matrices (computed)
    R1: np.ndarray = None  # Global to Axis 1
    R2: np.ndarray = None  # Global to Axis 2  
    R3: np.ndarray = None  # Global to Axis 3
    R_payload: np.ndarray = None  # Global to payload
    
    # Angular velocity vectors in global frame
    omega1_global: np.ndarray = None
    omega2_global: np.ndarray = None
    omega3_global: np.ndarray = None
    omega_total_global: np.ndarray = None
    
    # Angular acceleration vectors in global frame
    alpha1_global: np.ndarray = None
    alpha2_global: np.ndarray = None
    alpha3_global: np.ndarray = None
    alpha_total_global: np.ndarray = None


def compute_rotation_matrices(
    theta1: float,
    theta2: float, 
    theta3: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute rotation matrices for nested 3-axis system.
    
    Rotation sequence: Z(θ₁) → Y(θ₂) → X(θ₃)
    
    Args:
        theta1: Rotation about global Z-axis (rad)
        theta2: Rotation about intermediate Y-axis (rad)  
        theta3: Rotation about final X-axis (rad)
        
    Returns:
        Tuple of (R1, R2, R3, R_payload) rotation matrices
        Each matrix transforms from global to the respective frame
    """
    # Individual rotation matrices
    R1 = rotation_matrix('z', theta1)  # Global to axis 1
    R2_rel = rotation_matrix('y', theta2)  # Axis 1 to axis 2 (relative)
    R3_rel = rotation_matrix('x', theta3)  # Axis 2 to axis 3 (relative)
    
    # Cumulative rotation matrices (global to each frame)
    R2 = R2_rel @ R1  # Global to axis 2
    R3 = R3_rel @ R2  # Global to axis 3
    R_payload = R3  # Payload frame same as axis 3
    
    return R1, R2, R3, R_payload


def compute_angular_velocities(
    omega1: float,
    omega2: float,
    omega3: float,
    R1: np.ndarray,
    R2: np.ndarray,
    R3: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute angular velocity vectors in global frame.
    
    Each axis contributes angular velocity about its local rotation axis.
    Total angular velocity is the vector sum of all contributions.
    
    Args:
        omega1: Angular velocity of axis 1 (rad/s)
        omega2: Angular velocity of axis 2 (rad/s)
        omega3: Angular velocity of axis 3 (rad/s)
        R1: Rotation matrix global to axis 1
        R2: Rotation matrix global to axis 2
        R3: Rotation matrix global to axis 3
        
    Returns:
        Tuple of (omega1_global, omega2_global, omega3_global, omega_total_global)
    """
    # Axis directions in global frame
    z_global = np.array([0, 0, 1])  # Axis 1 rotates about global Z
    y_axis1 = R1.T @ np.array([0, 1, 0])  # Axis 2 rotates about axis 1's Y
    x_axis2 = R2.T @ np.array([1, 0, 0])  # Axis 3 rotates about axis 2's X
    
    # Angular velocity contributions in global frame
    omega1_global = omega1 * z_global
    omega2_global = omega2 * y_axis1  
    omega3_global = omega3 * x_axis2
    
    # Total angular velocity
    omega_total_global = omega1_global + omega2_global + omega3_global
    
    return omega1_global, omega2_global, omega3_global, omega_total_global


def compute_angular_accelerations(
    alpha1: float,
    alpha2: float,
    alpha3: float,
    omega1: float,
    omega2: float,
    omega3: float,
    R1: np.ndarray,
    R2: np.ndarray,
    R3: np.ndarray,
    omega1_global: np.ndarray,
    omega2_global: np.ndarray,
    omega3_global: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute angular acceleration vectors in global frame.
    
    Includes both direct angular acceleration and coupling terms from
    rotation of the axis directions themselves.
    
    Args:
        alpha1, alpha2, alpha3: Angular accelerations of each axis (rad/s²)
        omega1, omega2, omega3: Angular velocities of each axis (rad/s)
        R1, R2, R3: Rotation matrices
        omega1_global, omega2_global, omega3_global: Angular velocity vectors
        
    Returns:
        Tuple of (alpha1_global, alpha2_global, alpha3_global, alpha_total_global)
    """
    # Axis directions in global frame
    z_global = np.array([0, 0, 1])
    y_axis1 = R1.T @ np.array([0, 1, 0])
    x_axis2 = R2.T @ np.array([1, 0, 0])
    
    # Direct angular acceleration contributions
    alpha1_direct = alpha1 * z_global
    alpha2_direct = alpha2 * y_axis1
    alpha3_direct = alpha3 * x_axis2
    
    # Coupling terms from rotating axis directions
    # d/dt(y_axis1) = omega1_global × y_axis1
    # d/dt(x_axis2) = (omega1_global + omega2_global) × x_axis2
    
    alpha2_coupling = omega2 * np.cross(omega1_global, y_axis1)
    alpha3_coupling = omega3 * np.cross(omega1_global + omega2_global, x_axis2)
    
    # Total contributions
    alpha1_global = alpha1_direct
    alpha2_global = alpha2_direct + alpha2_coupling
    alpha3_global = alpha3_direct + alpha3_coupling
    
    # Total angular acceleration
    alpha_total_global = alpha1_global + alpha2_global + alpha3_global
    
    return alpha1_global, alpha2_global, alpha3_global, alpha_total_global


def compute_kinematics_at_time(
    time: float,
    theta1: float,
    theta2: float,
    theta3: float,
    omega1: float,
    omega2: float,
    omega3: float,
    alpha1: float,
    alpha2: float,
    alpha3: float
) -> KinematicState:
    """
    Compute complete kinematic state at a given time instant.
    
    Args:
        time: Time instant
        theta1, theta2, theta3: Joint angles (rad)
        omega1, omega2, omega3: Joint angular velocities (rad/s)
        alpha1, alpha2, alpha3: Joint angular accelerations (rad/s²)
        
    Returns:
        Complete KinematicState object
    """
    # Compute rotation matrices
    R1, R2, R3, R_payload = compute_rotation_matrices(theta1, theta2, theta3)
    
    # Compute angular velocities
    omega1_global, omega2_global, omega3_global, omega_total_global = \
        compute_angular_velocities(omega1, omega2, omega3, R1, R2, R3)
    
    # Compute angular accelerations
    alpha1_global, alpha2_global, alpha3_global, alpha_total_global = \
        compute_angular_accelerations(
            alpha1, alpha2, alpha3, omega1, omega2, omega3,
            R1, R2, R3, omega1_global, omega2_global, omega3_global
        )
    
    return KinematicState(
        time=time,
        theta1=theta1, theta2=theta2, theta3=theta3,
        omega1=omega1, omega2=omega2, omega3=omega3,
        alpha1=alpha1, alpha2=alpha2, alpha3=alpha3,
        R1=R1, R2=R2, R3=R3, R_payload=R_payload,
        omega1_global=omega1_global,
        omega2_global=omega2_global,
        omega3_global=omega3_global,
        omega_total_global=omega_total_global,
        alpha1_global=alpha1_global,
        alpha2_global=alpha2_global,
        alpha3_global=alpha3_global,
        alpha_total_global=alpha_total_global
    )


def compute_kinematics_time_series(
    time_vector: np.ndarray,
    theta_series: Dict[str, np.ndarray],
    omega_series: Dict[str, np.ndarray],
    alpha_series: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Compute kinematics for entire time series.
    
    Args:
        time_vector: Time points
        theta_series: Dict with 'axis1', 'axis2', 'axis3' angle arrays
        omega_series: Dict with 'axis1', 'axis2', 'axis3' velocity arrays
        alpha_series: Dict with 'axis1', 'axis2', 'axis3' acceleration arrays
        
    Returns:
        Dictionary containing time series of all kinematic quantities
    """
    n_times = len(time_vector)
    
    # Initialize output arrays
    results = {
        'time': time_vector,
        'rotation_matrices': {
            'R1': np.zeros((n_times, 3, 3)),
            'R2': np.zeros((n_times, 3, 3)),
            'R3': np.zeros((n_times, 3, 3)),
            'R_payload': np.zeros((n_times, 3, 3))
        },
        'angular_velocities': {
            'omega1_global': np.zeros((n_times, 3)),
            'omega2_global': np.zeros((n_times, 3)),
            'omega3_global': np.zeros((n_times, 3)),
            'omega_total_global': np.zeros((n_times, 3))
        },
        'angular_accelerations': {
            'alpha1_global': np.zeros((n_times, 3)),
            'alpha2_global': np.zeros((n_times, 3)),
            'alpha3_global': np.zeros((n_times, 3)),
            'alpha_total_global': np.zeros((n_times, 3))
        }
    }
    
    # Compute kinematics at each time step
    for i, t in enumerate(time_vector):
        state = compute_kinematics_at_time(
            time=t,
            theta1=theta_series['axis1'][i],
            theta2=theta_series['axis2'][i],
            theta3=theta_series['axis3'][i],
            omega1=omega_series['axis1'][i],
            omega2=omega_series['axis2'][i],
            omega3=omega_series['axis3'][i],
            alpha1=alpha_series['axis1'][i],
            alpha2=alpha_series['axis2'][i],
            alpha3=alpha_series['axis3'][i]
        )
        
        # Store results
        results['rotation_matrices']['R1'][i] = state.R1
        results['rotation_matrices']['R2'][i] = state.R2
        results['rotation_matrices']['R3'][i] = state.R3
        results['rotation_matrices']['R_payload'][i] = state.R_payload
        
        results['angular_velocities']['omega1_global'][i] = state.omega1_global
        results['angular_velocities']['omega2_global'][i] = state.omega2_global
        results['angular_velocities']['omega3_global'][i] = state.omega3_global
        results['angular_velocities']['omega_total_global'][i] = state.omega_total_global
        
        results['angular_accelerations']['alpha1_global'][i] = state.alpha1_global
        results['angular_accelerations']['alpha2_global'][i] = state.alpha2_global
        results['angular_accelerations']['alpha3_global'][i] = state.alpha3_global
        results['angular_accelerations']['alpha_total_global'][i] = state.alpha_total_global
    
    return results


def compute_frame_positions(
    axis_offsets: Dict[str, np.ndarray],
    rotation_matrices: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """
    Compute positions of frame origins in global coordinates.
    
    Args:
        axis_offsets: Dict with offset vectors between frames
        rotation_matrices: Dict with rotation matrices for each frame
        
    Returns:
        Dict with global positions of each frame origin
    """
    n_times = rotation_matrices['R1'].shape[0]
    
    positions = {
        'axis1_origin': np.zeros((n_times, 3)),  # At global origin
        'axis2_origin': np.zeros((n_times, 3)),
        'axis3_origin': np.zeros((n_times, 3)),
        'payload_origin': np.zeros((n_times, 3))
    }
    
    # Axis 1 is at global origin (reference)
    # positions['axis1_origin'] remains zero
    
    for i in range(n_times):
        R1 = rotation_matrices['R1'][i]
        R2 = rotation_matrices['R2'][i]
        R3 = rotation_matrices['R3'][i]
        
        # Axis 2 origin relative to axis 1
        positions['axis2_origin'][i] = R1.T @ axis_offsets['a1_to_a2']
        
        # Axis 3 origin relative to global
        positions['axis3_origin'][i] = (
            positions['axis2_origin'][i] + 
            R2.T @ axis_offsets['a2_to_a3']
        )
        
        # Payload origin relative to global
        positions['payload_origin'][i] = (
            positions['axis3_origin'][i] + 
            R3.T @ axis_offsets['a3_to_payload']
        )
    
    return positions


def validate_kinematics(results: Dict[str, np.ndarray], tolerance: float = 1e-10) -> None:
    """
    Validate kinematic results for consistency.
    
    Args:
        results: Kinematic results dictionary
        tolerance: Numerical tolerance for checks
        
    Raises:
        ValueError: If validation fails
    """
    rotation_matrices = results['rotation_matrices']
    
    # Check rotation matrix properties
    for frame_name, R_series in rotation_matrices.items():
        for i, R in enumerate(R_series):
            # Check orthogonality
            should_be_identity = R @ R.T
            if not np.allclose(should_be_identity, np.eye(3), atol=tolerance):
                raise ValueError(
                    f"Rotation matrix {frame_name} at time {i} is not orthogonal"
                )
            
            # Check determinant
            det = np.linalg.det(R)
            if not np.isclose(det, 1.0, atol=tolerance):
                raise ValueError(
                    f"Rotation matrix {frame_name} at time {i} has determinant {det}, "
                    f"should be 1.0"
                )


def extract_euler_angles_time_series(
    rotation_matrices: np.ndarray,
    sequence: str = 'xyz'
) -> np.ndarray:
    """
    Extract Euler angles from rotation matrix time series.
    
    Args:
        rotation_matrices: Array of shape (n_times, 3, 3)
        sequence: Euler angle sequence
        
    Returns:
        Array of shape (n_times, 3) with Euler angles
    """
    from .transformations import rotation_matrix_to_euler
    
    n_times = rotation_matrices.shape[0]
    euler_angles = np.zeros((n_times, 3))
    
    for i in range(n_times):
        euler_angles[i] = rotation_matrix_to_euler(rotation_matrices[i], sequence)
    
    return euler_angles