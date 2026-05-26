"""
Motion profile generation and management for the 3-axis motion platform.

This module provides functions to create and manipulate motion profiles
including position, velocity, and acceleration time series for each axis.

All angles are in radians, angular velocities in rad/s, and angular accelerations in rad/s².
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import warnings


@dataclass
class AxisMotion:
    """Motion data for a single axis."""
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    theta: np.ndarray = field(default_factory=lambda: np.array([]))  # rad
    omega: np.ndarray = field(default_factory=lambda: np.array([]))  # rad/s
    alpha: np.ndarray = field(default_factory=lambda: np.array([]))  # rad/s²
    
    def __post_init__(self):
        """Validate arrays have consistent lengths."""
        arrays = [self.time, self.theta, self.omega, self.alpha]
        lengths = [len(arr) for arr in arrays if len(arr) > 0]
        if len(set(lengths)) > 1:
            raise ValueError("All motion arrays must have the same length")


@dataclass
class MotionProfile:
    """Complete motion profile for all three axes."""
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    axis1: AxisMotion = field(default_factory=AxisMotion)
    axis2: AxisMotion = field(default_factory=AxisMotion)
    axis3: AxisMotion = field(default_factory=AxisMotion)
    
    def __post_init__(self):
        """Validate time arrays are consistent."""
        if len(self.time) > 0:
            for axis in [self.axis1, self.axis2, self.axis3]:
                if len(axis.time) > 0 and not np.allclose(self.time, axis.time):
                    warnings.warn("Time arrays for axes are not consistent")
    
    def to_dict(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Convert to dictionary format for backward compatibility."""
        return {
            "time": self.time,
            "theta": {
                "axis1": self.axis1.theta,
                "axis2": self.axis2.theta,
                "axis3": self.axis3.theta
            },
            "omega": {
                "axis1": self.axis1.omega,
                "axis2": self.axis2.omega,
                "axis3": self.axis3.omega
            },
            "alpha": {
                "axis1": self.axis1.alpha,
                "axis2": self.axis2.alpha,
                "axis3": self.axis3.alpha
            }
        }


def generate_sinusoidal_motion(
    amplitude: float,
    frequency: float,
    time_vector: np.ndarray,
    phase: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sinusoidal motion profile.
    
    Args:
        amplitude: Motion amplitude in radians
        frequency: Frequency in Hz
        time_vector: Time points in seconds
        phase: Phase offset in radians
        
    Returns:
        Tuple of (theta, omega, alpha) arrays
    """
    omega_freq = 2 * np.pi * frequency
    
    theta = amplitude * np.sin(omega_freq * time_vector + phase)
    omega = amplitude * omega_freq * np.cos(omega_freq * time_vector + phase)
    alpha = -amplitude * (omega_freq ** 2) * np.sin(omega_freq * time_vector + phase)
    
    return theta, omega, alpha


def generate_trapezoidal_motion(
    total_angle: float,
    max_velocity: float,
    acceleration: float,
    time_vector: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate trapezoidal motion profile.
    
    Args:
        total_angle: Total rotation angle in radians
        max_velocity: Maximum angular velocity in rad/s
        acceleration: Angular acceleration in rad/s²
        time_vector: Time points in seconds
        
    Returns:
        Tuple of (theta, omega, alpha) arrays
    """
    # Calculate motion phases
    t_accel = max_velocity / acceleration
    theta_accel = 0.5 * acceleration * t_accel**2
    
    if 2 * theta_accel >= abs(total_angle):
        # Triangular profile (no constant velocity phase)
        t_total = 2 * np.sqrt(abs(total_angle) / acceleration)
        t_accel = t_total / 2
        max_velocity = acceleration * t_accel
        theta_accel = abs(total_angle) / 2
        t_const = 0
        theta_const = 0
    else:
        # Trapezoidal profile
        theta_const = abs(total_angle) - 2 * theta_accel
        t_const = theta_const / max_velocity
    
    t_total = 2 * t_accel + t_const
    
    # Initialize arrays
    theta = np.zeros_like(time_vector)
    omega = np.zeros_like(time_vector)
    alpha = np.zeros_like(time_vector)
    
    sign = np.sign(total_angle) if total_angle != 0 else 1
    
    for i, t in enumerate(time_vector):
        if t < 0:
            # Before motion starts
            theta[i] = 0
            omega[i] = 0
            alpha[i] = 0
        elif t <= t_accel:
            # Acceleration phase
            theta[i] = sign * 0.5 * acceleration * t**2
            omega[i] = sign * acceleration * t
            alpha[i] = sign * acceleration
        elif t <= t_accel + t_const:
            # Constant velocity phase
            t_phase = t - t_accel
            theta[i] = sign * (theta_accel + max_velocity * t_phase)
            omega[i] = sign * max_velocity
            alpha[i] = 0
        elif t <= t_total:
            # Deceleration phase
            t_phase = t - t_accel - t_const
            theta[i] = sign * (theta_accel + theta_const + 
                             max_velocity * t_phase - 0.5 * acceleration * t_phase**2)
            omega[i] = sign * (max_velocity - acceleration * t_phase)
            alpha[i] = -sign * acceleration
        else:
            # After motion ends
            theta[i] = sign * total_angle
            omega[i] = 0
            alpha[i] = 0
    
    return theta, omega, alpha


def generate_polynomial_motion(
    waypoints: List[Tuple[float, float]],
    time_vector: np.ndarray,
    boundary_conditions: Optional[Dict[str, float]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate polynomial motion profile through waypoints.
    
    Args:
        waypoints: List of (time, angle) pairs
        time_vector: Time points for evaluation
        boundary_conditions: Optional dict with 'omega_start', 'omega_end', 
                           'alpha_start', 'alpha_end'
    
    Returns:
        Tuple of (theta, omega, alpha) arrays
    """
    if len(waypoints) < 2:
        raise ValueError("At least 2 waypoints required")
    
    waypoints = sorted(waypoints, key=lambda x: x[0])  # Sort by time
    
    # Extract time and position
    t_wp = np.array([wp[0] for wp in waypoints])
    theta_wp = np.array([wp[1] for wp in waypoints])
    
    # Set boundary conditions
    bc = boundary_conditions or {}
    omega_start = bc.get('omega_start', 0.0)
    omega_end = bc.get('omega_end', 0.0)
    alpha_start = bc.get('alpha_start', 0.0)
    alpha_end = bc.get('alpha_end', 0.0)
    
    # Fit polynomial (quintic for 2 waypoints with velocity/acceleration constraints)
    n_wp = len(waypoints)
    
    if n_wp == 2:
        # Quintic polynomial for two waypoints with boundary conditions
        dt = t_wp[1] - t_wp[0]
        A = np.array([
            [1, 0, 0, 0, 0, 0],  # theta(0)
            [1, dt, dt**2, dt**3, dt**4, dt**5],  # theta(T)
            [0, 1, 0, 0, 0, 0],  # omega(0)
            [0, 1, 2*dt, 3*dt**2, 4*dt**3, 5*dt**4],  # omega(T)
            [0, 0, 2, 0, 0, 0],  # alpha(0)
            [0, 0, 2, 6*dt, 12*dt**2, 20*dt**3]  # alpha(T)
        ])
        
        b = np.array([
            theta_wp[0],
            theta_wp[1],
            omega_start,
            omega_end,
            alpha_start,
            alpha_end
        ])
        
        coeffs = np.linalg.solve(A, b)
        
        # Evaluate polynomial
        t_norm = time_vector - t_wp[0]
        theta = np.polyval(coeffs[::-1], t_norm)
        
        # Calculate derivatives
        omega_coeffs = coeffs[1:] * np.arange(1, 6)
        alpha_coeffs = coeffs[2:] * np.arange(2, 6) * np.arange(1, 5)
        
        omega = np.polyval(omega_coeffs[::-1], t_norm)
        alpha = np.polyval(alpha_coeffs[::-1], t_norm)
        
        # Set values outside time range
        mask_before = time_vector < t_wp[0]
        mask_after = time_vector > t_wp[1]
        
        theta[mask_before] = theta_wp[0]
        theta[mask_after] = theta_wp[1]
        omega[mask_before] = omega[mask_after] = 0
        alpha[mask_before] = alpha[mask_after] = 0
        
    else:
        # Cubic spline for multiple waypoints
        from scipy.interpolate import CubicSpline
        
        # Create boundary conditions for spline
        bc_type = ((1, omega_start), (1, omega_end))  # First derivative conditions
        
        cs = CubicSpline(t_wp, theta_wp, bc_type=bc_type)
        
        theta = cs(time_vector)
        omega = cs(time_vector, 1)  # First derivative
        alpha = cs(time_vector, 2)  # Second derivative
        
        # Set values outside range
        mask_before = time_vector < t_wp[0]
        mask_after = time_vector > t_wp[-1]
        
        theta[mask_before] = theta_wp[0]
        theta[mask_after] = theta_wp[-1]
        omega[mask_before] = omega[mask_after] = 0
        alpha[mask_before] = alpha[mask_after] = 0
    
    return theta, omega, alpha


def create_combined_motion_profile(
    time_vector: np.ndarray,
    axis1_params: Dict,
    axis2_params: Dict,
    axis3_params: Dict
) -> MotionProfile:
    """
    Create combined motion profile for all three axes.
    
    Args:
        time_vector: Time points for the profile
        axis1_params: Parameters for axis 1 motion
        axis2_params: Parameters for axis 2 motion  
        axis3_params: Parameters for axis 3 motion
        
    Each axis_params dict should contain:
        - type: 'sinusoidal', 'trapezoidal', or 'polynomial'
        - Additional parameters depending on type
        
    Returns:
        MotionProfile object with complete motion data
    """
    def generate_axis_motion(params: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        motion_type = params['type'].lower()
        
        if motion_type == 'sinusoidal':
            return generate_sinusoidal_motion(
                amplitude=params['amplitude'],
                frequency=params['frequency'],
                time_vector=time_vector,
                phase=params.get('phase', 0.0)
            )
        elif motion_type == 'trapezoidal':
            return generate_trapezoidal_motion(
                total_angle=params['total_angle'],
                max_velocity=params['max_velocity'],
                acceleration=params['acceleration'],
                time_vector=time_vector
            )
        elif motion_type == 'polynomial':
            return generate_polynomial_motion(
                waypoints=params['waypoints'],
                time_vector=time_vector,
                boundary_conditions=params.get('boundary_conditions')
            )
        else:
            raise ValueError(f"Unknown motion type: {motion_type}")
    
    # Generate motion for each axis
    theta1, omega1, alpha1 = generate_axis_motion(axis1_params)
    theta2, omega2, alpha2 = generate_axis_motion(axis2_params)
    theta3, omega3, alpha3 = generate_axis_motion(axis3_params)
    
    # Create AxisMotion objects
    axis1_motion = AxisMotion(time=time_vector, theta=theta1, omega=omega1, alpha=alpha1)
    axis2_motion = AxisMotion(time=time_vector, theta=theta2, omega=omega2, alpha=alpha2)
    axis3_motion = AxisMotion(time=time_vector, theta=theta3, omega=omega3, alpha=alpha3)
    
    return MotionProfile(
        time=time_vector,
        axis1=axis1_motion,
        axis2=axis2_motion,
        axis3=axis3_motion
    )


def validate_motion_profile(
    profile: MotionProfile,
    limits: Dict[str, float]
) -> None:
    """
    Validate motion profile against system limits.
    
    Args:
        profile: Motion profile to validate
        limits: Dict with 'omega_max', 'alpha_max', 'theta_max' limits
        
    Raises:
        ValueError: If profile exceeds limits
    """
    for i, axis in enumerate([profile.axis1, profile.axis2, profile.axis3], 1):
        # Check angular velocity limits
        max_omega = np.max(np.abs(axis.omega))
        if max_omega > limits['omega_max']:
            raise ValueError(
                f"Axis {i} exceeds maximum angular velocity: "
                f"{max_omega:.3f} > {limits['omega_max']:.3f} rad/s"
            )
        
        # Check angular acceleration limits
        max_alpha = np.max(np.abs(axis.alpha))
        if max_alpha > limits['alpha_max']:
            raise ValueError(
                f"Axis {i} exceeds maximum angular acceleration: "
                f"{max_alpha:.3f} > {limits['alpha_max']:.3f} rad/s²"
            )
        
        # Check angle limits
        max_theta = np.max(np.abs(axis.theta))
        if max_theta > limits['theta_max']:
            raise ValueError(
                f"Axis {i} exceeds maximum angle: "
                f"{max_theta:.3f} > {limits['theta_max']:.3f} rad"
            )


def get_default_motion_profile(dt: float = 0.001, t_end: float = 10.0) -> MotionProfile:
    """
    Generate a default motion profile for testing.
    
    Args:
        dt: Time step in seconds
        t_end: End time in seconds
        
    Returns:
        Default MotionProfile with sinusoidal motion on all axes
    """
    time_vector = np.arange(0, t_end + dt, dt)
    
    # Default sinusoidal motion for all axes with different frequencies
    axis_params = [
        {
            'type': 'sinusoidal',
            'amplitude': 0.5,  # rad
            'frequency': 0.1,  # Hz
            'phase': 0.0
        },
        {
            'type': 'sinusoidal',
            'amplitude': 0.3,
            'frequency': 0.15,
            'phase': np.pi/4
        },
        {
            'type': 'sinusoidal',
            'amplitude': 0.4,
            'frequency': 0.08,
            'phase': np.pi/2
        }
    ]
    
    return create_combined_motion_profile(
        time_vector=time_vector,
        axis1_params=axis_params[0],
        axis2_params=axis_params[1],
        axis3_params=axis_params[2]
    )