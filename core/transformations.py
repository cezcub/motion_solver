"""
3D coordinate transformations and rotation matrices.

This module provides functions for creating rotation matrices, transforming vectors,
and composing rotations for the 3-axis motion platform simulation.

All angles are in radians. Rotation matrices follow the right-hand rule convention.
"""

import numpy as np
from typing import Union, Tuple
from enum import Enum


class RotationAxis(Enum):
    """Enumeration for rotation axes."""
    X = 'x'
    Y = 'y'
    Z = 'z'


def rotation_matrix_x(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation about X-axis.
    
    Args:
        angle: Rotation angle in radians
        
    Returns:
        3x3 rotation matrix
    """
    c = np.cos(angle)
    s = np.sin(angle)
    
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c,   -s],
        [0.0, s,   c]
    ])


def rotation_matrix_y(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation about Y-axis.
    
    Args:
        angle: Rotation angle in radians
        
    Returns:
        3x3 rotation matrix
    """
    c = np.cos(angle)
    s = np.sin(angle)
    
    return np.array([
        [c,   0.0, s],
        [0.0, 1.0, 0.0],
        [-s,  0.0, c]
    ])


def rotation_matrix_z(angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation about Z-axis.
    
    Args:
        angle: Rotation angle in radians
        
    Returns:
        3x3 rotation matrix
    """
    c = np.cos(angle)
    s = np.sin(angle)
    
    return np.array([
        [c,   -s,  0.0],
        [s,   c,   0.0],
        [0.0, 0.0, 1.0]
    ])


def rotation_matrix(axis: Union[str, RotationAxis], angle: float) -> np.ndarray:
    """
    Create rotation matrix for rotation about specified axis.
    
    Args:
        axis: Rotation axis ('x', 'y', 'z' or RotationAxis enum)
        angle: Rotation angle in radians
        
    Returns:
        3x3 rotation matrix
        
    Raises:
        ValueError: If axis is not recognized
    """
    if isinstance(axis, RotationAxis):
        axis = axis.value
    
    axis = axis.lower()
    
    if axis == 'x':
        return rotation_matrix_x(angle)
    elif axis == 'y':
        return rotation_matrix_y(angle)
    elif axis == 'z':
        return rotation_matrix_z(angle)
    else:
        raise ValueError(f"Unknown rotation axis: {axis}")


def rotation_matrix_from_euler(
    angles: np.ndarray,
    sequence: str = 'xyz'
) -> np.ndarray:
    """
    Create rotation matrix from Euler angles.
    
    Args:
        angles: Array of three Euler angles in radians [angle1, angle2, angle3]
        sequence: Rotation sequence (e.g., 'xyz', 'zyx', 'zyz')
        
    Returns:
        3x3 rotation matrix for the complete rotation
        
    Raises:
        ValueError: If sequence is not supported or angles array is wrong size
    """
    if len(angles) != 3:
        raise ValueError("Euler angles must be a 3-element array")
    
    sequence = sequence.lower()
    if len(sequence) != 3 or not all(ax in 'xyz' for ax in sequence):
        raise ValueError("Sequence must be 3 characters from 'xyz'")
    
    # Create individual rotation matrices
    R_total = np.eye(3)
    
    for i, (ax, ang) in enumerate(zip(sequence, angles)):
        R = rotation_matrix(ax, ang)
        R_total = R @ R_total  # Post-multiply for intrinsic rotations
    
    return R_total


def rotation_matrix_from_axis_angle(
    axis: np.ndarray,
    angle: float
) -> np.ndarray:
    """
    Create rotation matrix from axis-angle representation (Rodrigues' formula).
    
    Args:
        axis: Unit vector representing rotation axis [3x1]
        angle: Rotation angle in radians
        
    Returns:
        3x3 rotation matrix
        
    Raises:
        ValueError: If axis is not a 3-element vector
    """
    axis = np.array(axis).flatten()
    if len(axis) != 3:
        raise ValueError("Axis must be a 3-element vector")
    
    # Normalize axis
    axis_norm = np.linalg.norm(axis)
    if axis_norm < 1e-12:
        return np.eye(3)  # No rotation for zero axis
    
    axis = axis / axis_norm
    
    # Rodrigues' formula: R = I + sin(θ)[k]× + (1-cos(θ))[k]×²
    c = np.cos(angle)
    s = np.sin(angle)
    
    # Skew-symmetric matrix [k]×
    K = skew_symmetric_matrix(axis)
    
    R = np.eye(3) + s * K + (1 - c) * (K @ K)
    
    return R


def skew_symmetric_matrix(vector: np.ndarray) -> np.ndarray:
    """
    Create skew-symmetric matrix from vector for cross product operation.
    
    For vector v = [x, y, z], creates matrix such that [v]× * u = v × u
    
    Args:
        vector: 3-element vector [x, y, z]
        
    Returns:
        3x3 skew-symmetric matrix
        
    Raises:
        ValueError: If vector is not 3-element
    """
    v = np.array(vector).flatten()
    if len(v) != 3:
        raise ValueError("Vector must have 3 elements")
    
    return np.array([
        [0,     -v[2],  v[1]],
        [v[2],   0,    -v[0]],
        [-v[1],  v[0],  0   ]
    ])


def transform_vector(R: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """
    Transform vector using rotation matrix.
    
    Args:
        R: 3x3 rotation matrix
        vector: Vector to transform (3x1 or Nx3)
        
    Returns:
        Transformed vector(s)
        
    Raises:
        ValueError: If dimensions are incompatible
    """
    vector = np.array(vector)
    
    if R.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")
    
    if vector.ndim == 1:
        if len(vector) != 3:
            raise ValueError("Vector must have 3 elements")
        return R @ vector
    elif vector.ndim == 2:
        if vector.shape[1] != 3:
            raise ValueError("Vector array must have shape (N, 3)")
        return (R @ vector.T).T
    else:
        raise ValueError("Vector must be 1D or 2D array")


def compose_rotations(*rotations: np.ndarray) -> np.ndarray:
    """
    Compose multiple rotation matrices.
    
    The rotations are applied in the order given: R_total = R_n @ ... @ R_2 @ R_1
    
    Args:
        *rotations: Variable number of 3x3 rotation matrices
        
    Returns:
        Composed 3x3 rotation matrix
        
    Raises:
        ValueError: If any matrix is not 3x3
    """
    if not rotations:
        return np.eye(3)
    
    R_total = np.eye(3)
    
    for R in rotations:
        R = np.array(R)
        if R.shape != (3, 3):
            raise ValueError("All rotation matrices must be 3x3")
        R_total = R @ R_total
    
    return R_total


def rotation_matrix_to_euler(
    R: np.ndarray,
    sequence: str = 'xyz'
) -> np.ndarray:
    """
    Extract Euler angles from rotation matrix.
    
    Args:
        R: 3x3 rotation matrix
        sequence: Rotation sequence (e.g., 'xyz', 'zyx')
        
    Returns:
        Array of three Euler angles in radians
        
    Raises:
        ValueError: If matrix is not 3x3 or sequence not supported
    """
    if R.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")
    
    sequence = sequence.lower()
    
    if sequence == 'xyz':
        # Extract XYZ Euler angles
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
            
        return np.array([x, y, z])
    
    elif sequence == 'zyx':
        # Extract ZYX Euler angles (Tait-Bryan angles)
        sy = np.sqrt(R[0, 0]**2 + R[1, 0]**2)
        
        singular = sy < 1e-6
        
        if not singular:
            x = np.arctan2(R[2, 1], R[2, 2])
            y = np.arctan2(-R[2, 0], sy)
            z = np.arctan2(R[1, 0], R[0, 0])
        else:
            x = np.arctan2(-R[1, 2], R[1, 1])
            y = np.arctan2(-R[2, 0], sy)
            z = 0
            
        return np.array([z, y, x])  # Return in ZYX order
    
    else:
        raise ValueError(f"Sequence '{sequence}' not implemented")


def rotation_matrix_to_axis_angle(R: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Extract axis-angle representation from rotation matrix.
    
    Args:
        R: 3x3 rotation matrix
        
    Returns:
        Tuple of (axis, angle) where axis is unit vector and angle in radians
        
    Raises:
        ValueError: If matrix is not 3x3
    """
    if R.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")
    
    # Calculate rotation angle
    trace = np.trace(R)
    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
    
    if np.abs(angle) < 1e-12:
        # No rotation
        return np.array([0, 0, 1]), 0.0
    
    if np.abs(angle - np.pi) < 1e-12:
        # 180 degree rotation - special case
        # Find largest diagonal element
        diag = np.diag(R)
        max_idx = np.argmax(diag)
        
        axis = np.zeros(3)
        axis[max_idx] = np.sqrt((diag[max_idx] + 1) / 2)
        
        # Fill other elements
        for i in range(3):
            if i != max_idx:
                axis[i] = R[max_idx, i] / (2 * axis[max_idx])
        
        return axis, angle
    
    # General case
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ]) / (2 * np.sin(angle))
    
    return axis, angle


def is_rotation_matrix(R: np.ndarray, tolerance: float = 1e-6) -> bool:
    """
    Check if matrix is a valid rotation matrix.
    
    A valid rotation matrix must be:
    1. 3x3
    2. Orthogonal: R.T @ R = I
    3. Proper: det(R) = 1
    
    Args:
        R: Matrix to check
        tolerance: Numerical tolerance for checks
        
    Returns:
        True if valid rotation matrix
    """
    if R.shape != (3, 3):
        return False
    
    # Check orthogonality: R.T @ R should be identity
    should_be_identity = R.T @ R
    if not np.allclose(should_be_identity, np.eye(3), atol=tolerance):
        return False
    
    # Check determinant is 1 (proper rotation, not reflection)
    det = np.linalg.det(R)
    if not np.isclose(det, 1.0, atol=tolerance):
        return False
    
    return True


def angular_velocity_to_rotation_matrix_derivative(
    R: np.ndarray,
    omega: np.ndarray
) -> np.ndarray:
    """
    Calculate time derivative of rotation matrix from angular velocity.
    
    dR/dt = [ω]× * R = Ω * R
    
    Args:
        R: Current 3x3 rotation matrix
        omega: Angular velocity vector [ωx, ωy, ωz] in body frame
        
    Returns:
        Time derivative of rotation matrix dR/dt
        
    Raises:
        ValueError: If dimensions are incorrect
    """
    if R.shape != (3, 3):
        raise ValueError("R must be 3x3 rotation matrix")
    
    omega = np.array(omega).flatten()
    if len(omega) != 3:
        raise ValueError("omega must be 3-element vector")
    
    Omega = skew_symmetric_matrix(omega)
    return Omega @ R


def transform_inertia_tensor(
    I_local: np.ndarray,
    R: np.ndarray
) -> np.ndarray:
    """
    Transform inertia tensor from local to global frame.
    
    I_global = R * I_local * R.T
    
    Args:
        I_local: 3x3 inertia tensor in local frame
        R: 3x3 rotation matrix from local to global
        
    Returns:
        3x3 inertia tensor in global frame
        
    Raises:
        ValueError: If matrices are not 3x3
    """
    if I_local.shape != (3, 3):
        raise ValueError("Inertia tensor must be 3x3")
    if R.shape != (3, 3):
        raise ValueError("Rotation matrix must be 3x3")
    
    return R @ I_local @ R.T