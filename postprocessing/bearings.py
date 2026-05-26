"""
Bearing analysis and sizing for the motion platform joints.

This module processes joint loads to compute bearing-specific parameters:
- Radial and axial load components
- Combined load calculation
- Equivalent dynamic load P for bearing life calculation  
- Rotational speeds and load factors
- Bearing life estimates
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import warnings

from .loads import LoadComponents, LoadStatistics


@dataclass
class BearingLoads:
    """Container for bearing load analysis."""
    
    # Load components
    radial_load: np.ndarray = field(default_factory=lambda: np.array([]))     # Fr [N]
    axial_load: np.ndarray = field(default_factory=lambda: np.array([]))      # Fa [N]
    combined_load: np.ndarray = field(default_factory=lambda: np.array([]))   # Combined [N]
    
    # Equivalent dynamic load
    equivalent_load_P: np.ndarray = field(default_factory=lambda: np.array([]))  # P [N]
    
    # Load factors
    radial_factor: float = 1.0    # X factor for radial loads
    axial_factor: float = 1.0     # Y factor for axial loads
    
    # Rotational parameters
    rotational_speed: np.ndarray = field(default_factory=lambda: np.array([]))  # [rpm]
    
    # Peak values
    peak_radial: float = 0.0
    peak_axial: float = 0.0
    peak_combined: float = 0.0
    peak_equivalent: float = 0.0
    
    # RMS values for fatigue analysis
    rms_radial: float = 0.0
    rms_axial: float = 0.0
    rms_equivalent: float = 0.0

    # Life and sizing (populated when load ratings are available)
    dynamic_load: float = 0.0       # dynamic load = rms_equivalent [N]
    static_load: float = 0.0        # static load  = peak_combined  [N]
    life_hours: float = float('inf')  # L10 bearing life [hrs]
    recommended_size: str = "unknown"  # e.g. '30 mm bore'


@dataclass
class BearingProperties:
    """Bearing properties for analysis."""
    
    # Basic properties
    bore_diameter: float = 0.0        # [mm]
    outer_diameter: float = 0.0       # [mm]
    width: float = 0.0                # [mm]
    
    # Load ratings
    dynamic_load_rating: float = 0.0  # C [N] - for life calculation
    static_load_rating: float = 0.0   # C0 [N] - for static capacity
    
    # Bearing factors
    bearing_type: str = "ball"        # "ball", "roller", "angular_contact"
    contact_angle: float = 0.0        # [degrees] for angular contact bearings
    
    # Load factors (ISO 281)
    X: float = 1.0                    # Radial load factor
    Y: float = 0.0                    # Axial load factor
    e: float = 0.0                    # Limit factor Fa/Fr


def compute_bearing_loads(
    loads: LoadComponents,
    bearing_axis: np.ndarray = np.array([0, 0, 1]),
    joint_angles: Optional[np.ndarray] = None,
    angular_velocity_rad_s: Optional[np.ndarray] = None) -> BearingLoads:
    """
    Compute bearing loads from joint load components.
    
    Args:
        loads: LoadComponents object from load analysis
        bearing_axis: Bearing axis direction in global frame
        joint_angles: Optional joint angles for speed calculation (deprecated path)
        angular_velocity_rad_s: Angular velocity time series [rad/s] — preferred over joint_angles
        
    Returns:
        BearingLoads object with bearing-specific loads
    """
    bearing_axis = np.array(bearing_axis)
    bearing_axis = bearing_axis / np.linalg.norm(bearing_axis)
    
    n_times = len(loads.F_magnitude)
    
    # For bearings, radial load is typically the load perpendicular to the bearing axis
    # Axial load is the load parallel to the bearing axis
    radial_load = loads.F_radial      # Already computed in LoadComponents
    axial_load = np.abs(loads.F_axial)  # Take absolute value for bearing analysis
    
    # Combined load (vector sum)
    combined_load = np.sqrt(radial_load**2 + axial_load**2)
    
    # Equivalent dynamic load P (simplified - would use bearing-specific factors)
    # P = X * Fr + Y * Fa for ball bearings
    # For now, use simplified approach
    equivalent_load_P = np.maximum(radial_load, combined_load)
    
    # Rotational speed [rpm]
    rotational_speed = np.zeros(n_times)
    if angular_velocity_rad_s is not None:
        # Preferred path: direct angular velocity provided
        rotational_speed = np.abs(angular_velocity_rad_s) * 60 / (2 * np.pi)
    elif joint_angles is not None and joint_angles.shape[1] >= 1:
        # Legacy path: differentiate joint angles (requires correct dt from caller)
        if n_times > 1:
            dt = 1.0  # Would need actual time step
            angular_velocity = np.gradient(joint_angles[:, 0]) / dt  # [rad/s]
            rotational_speed = np.abs(angular_velocity) * 60 / (2 * np.pi)  # [rpm]
    
    # Compute peak values
    peak_radial = np.max(radial_load)
    peak_axial = np.max(axial_load)
    peak_combined = np.max(combined_load)
    peak_equivalent = np.max(equivalent_load_P)
    
    # RMS values
    rms_radial = np.sqrt(np.mean(radial_load**2))
    rms_axial = np.sqrt(np.mean(axial_load**2))
    rms_equivalent = np.sqrt(np.mean(equivalent_load_P**2))
    
    bearing_loads = BearingLoads(
        radial_load=radial_load,
        axial_load=axial_load,
        combined_load=combined_load,
        equivalent_load_P=equivalent_load_P,
        rotational_speed=rotational_speed,
        peak_radial=peak_radial,
        peak_axial=peak_axial,
        peak_combined=peak_combined,
        peak_equivalent=peak_equivalent,
        rms_radial=rms_radial,
        rms_axial=rms_axial,
        rms_equivalent=rms_equivalent,
        dynamic_load=float(rms_equivalent),
        static_load=float(peak_combined),
    )

    # Estimate L10 life using a default dynamic load rating if no bearing is
    # specified (assume a 30 mm bore deep-groove ball bearing, C = 19500 N).
    default_C = 19500.0
    life = estimate_bearing_life_L10(
        equivalent_load_P=equivalent_load_P,
        rotational_speed=rotational_speed,
        dynamic_load_rating=default_C,
        bearing_type='ball',
    )
    bearing_loads.life_hours = float(life['L10_hours'])

    # Pick the smallest standard bearing that meets the load requirements.
    sizing = select_bearing_size(bearing_loads)
    recs = sizing.get('recommendations', [])
    if recs:
        bearing_loads.recommended_size = f"{recs[0]['bore_diameter']} mm bore"
    else:
        bearing_loads.recommended_size = "none found — loads exceed standard range"

    return bearing_loads


def compute_equivalent_dynamic_load(
    radial_load: np.ndarray,
    axial_load: np.ndarray,
    bearing_props: BearingProperties) -> np.ndarray:
    """
    Compute equivalent dynamic load according to ISO 281 standard.
    
    P = X * Fr + Y * Fa  (when Fa/Fr > e)
    P = Fr              (when Fa/Fr ≤ e)
    
    Args:
        radial_load: Radial load time series [N]
        axial_load: Axial load time series [N]  
        bearing_props: BearingProperties with factors X, Y, e
        
    Returns:
        Equivalent dynamic load P time series [N]
    """
    radial_load = np.array(radial_load)
    axial_load = np.array(axial_load)
    
    # Avoid division by zero
    radial_load_safe = np.where(radial_load < 1e-6, 1e-6, radial_load)
    
    # Compute Fa/Fr ratio
    load_ratio = axial_load / radial_load_safe
    
    # Apply ISO 281 formula
    P = np.where(
        load_ratio > bearing_props.e,
        bearing_props.X * radial_load + bearing_props.Y * axial_load,
        radial_load
    )
    
    return P


def estimate_bearing_life_L10(
    equivalent_load_P: np.ndarray,
    rotational_speed: np.ndarray,
    dynamic_load_rating: float,
    bearing_type: str = "ball") -> Dict[str, float]:
    """
    Estimate L10 bearing life according to ISO 281.
    
    L10 = (C/P)^p * 10^6 revolutions
    where p = 3 for ball bearings, p = 10/3 for roller bearings
    
    Args:
        equivalent_load_P: Equivalent dynamic load [N]
        rotational_speed: Rotational speed [rpm]
        dynamic_load_rating: Dynamic load rating C [N]
        bearing_type: "ball" or "roller"
        
    Returns:
        Dictionary with life estimates in different units
    """
    if dynamic_load_rating <= 0:
        warnings.warn("Dynamic load rating must be positive for life calculation")
        return {'L10_revolutions': 0, 'L10_hours': 0, 'L10_years': 0}
    
    # Life exponent
    p = 3.0 if bearing_type.lower() == "ball" else 10.0/3.0
    
    # Use RMS equivalent load for fatigue life
    P_rms = np.sqrt(np.mean(equivalent_load_P**2))
    
    if P_rms <= 0:
        return {'L10_revolutions': np.inf, 'L10_hours': np.inf, 'L10_years': np.inf}
    
    # L10 life in million revolutions
    L10_revolutions = (dynamic_load_rating / P_rms)**p
    
    # Convert to operating hours
    mean_speed = np.mean(rotational_speed[rotational_speed > 0])
    if mean_speed > 0:
        L10_hours = L10_revolutions * 1e6 / (mean_speed * 60)
        L10_years = L10_hours / (24 * 365)
    else:
        L10_hours = np.inf
        L10_years = np.inf
    
    return {
        'L10_revolutions': L10_revolutions * 1e6,  # Total revolutions
        'L10_hours': L10_hours,
        'L10_years': L10_years
    }


def select_bearing_size(
    peak_loads: BearingLoads,
    safety_factor: float = 2.0,
    required_life_hours: float = 20000) -> Dict[str, Any]:
    """
    Select bearing size based on load requirements.
    
    Args:
        peak_loads: BearingLoads with peak load values
        safety_factor: Safety factor for load capacity
        required_life_hours: Required L10 life in hours
        
    Returns:
        Dictionary with bearing sizing recommendations
    """
    # Required static load capacity (with safety factor)
    required_C0 = peak_loads.peak_combined * safety_factor
    
    # Required dynamic load capacity for life requirement
    # Simplified calculation - would need more detailed analysis
    required_C = peak_loads.rms_equivalent * safety_factor * 2  # Simplified
    
    # Typical bearing size recommendations (simplified lookup)
    bearing_recommendations = []
    
    # Standard bearing sizes (bore diameter in mm, dynamic load rating in N)
    standard_bearings = [
        {'bore': 10, 'C': 5070, 'C0': 2120},
        {'bore': 15, 'C': 7800, 'C0': 3550},
        {'bore': 20, 'C': 12800, 'C0': 6550},
        {'bore': 25, 'C': 14000, 'C0': 7800},
        {'bore': 30, 'C': 19500, 'C0': 11200},
        {'bore': 35, 'C': 25500, 'C0': 15300},
        {'bore': 40, 'C': 30700, 'C0': 19000},
        {'bore': 45, 'C': 35100, 'C0': 22400},
        {'bore': 50, 'C': 43600, 'C0': 28000},
        {'bore': 55, 'C': 52000, 'C0': 34000},
        {'bore': 60, 'C': 55300, 'C0': 37100},
        {'bore': 70, 'C': 70200, 'C0': 50000},
        {'bore': 80, 'C': 83300, 'C0': 63000},
        {'bore': 90, 'C': 96500, 'C0': 73500},
        {'bore': 100, 'C': 108000, 'C0': 86500}
    ]
    
    # Find suitable bearings
    for bearing in standard_bearings:
        if bearing['C'] >= required_C and bearing['C0'] >= required_C0:
            bearing_recommendations.append({
                'bore_diameter': bearing['bore'],
                'dynamic_rating': bearing['C'],
                'static_rating': bearing['C0'],
                'utilization_dynamic': required_C / bearing['C'],
                'utilization_static': required_C0 / bearing['C0']
            })
    
    return {
        'required_dynamic_capacity': required_C,
        'required_static_capacity': required_C0,
        'recommendations': bearing_recommendations[:3],  # Top 3 options
        'peak_radial_load': peak_loads.peak_radial,
        'peak_axial_load': peak_loads.peak_axial,
        'rms_equivalent_load': peak_loads.rms_equivalent
    }


def analyze_bearing_kinematics(
    joint_angles: np.ndarray,
    time: np.ndarray,
    bearing_geometry: Dict[str, float]) -> Dict[str, np.ndarray]:
    """
    Analyze bearing kinematics including speeds and accelerations.
    
    Args:
        joint_angles: Joint angle time series [rad]
        time: Time vector [s]
        bearing_geometry: Dict with bearing geometric parameters
        
    Returns:
        Dictionary with kinematic analysis results
    """
    if joint_angles.ndim == 1:
        joint_angles = joint_angles.reshape(-1, 1)
    
    n_times, n_joints = joint_angles.shape
    dt = time[1] - time[0] if len(time) > 1 else 0.001
    
    # Angular velocities and accelerations
    angular_velocity = np.gradient(joint_angles, dt, axis=0)  # [rad/s]
    angular_acceleration = np.gradient(angular_velocity, dt, axis=0)  # [rad/s²]
    
    # Convert to RPM
    rotational_speed_rpm = angular_velocity * 60 / (2 * np.pi)  # [rpm]
    
    # Surface velocities (if bearing pitch diameter available)
    surface_velocity = np.zeros_like(angular_velocity)
    if 'pitch_diameter' in bearing_geometry:
        pitch_radius = bearing_geometry['pitch_diameter'] / 2  # [m]
        surface_velocity = np.abs(angular_velocity) * pitch_radius  # [m/s]
    
    return {
        'angular_velocity': angular_velocity,          # [rad/s]
        'angular_acceleration': angular_acceleration,  # [rad/s²]
        'rotational_speed_rpm': rotational_speed_rpm, # [rpm]
        'surface_velocity': surface_velocity,          # [m/s]
        'peak_speed': np.max(np.abs(rotational_speed_rpm)),
        'peak_acceleration': np.max(np.abs(angular_acceleration))
    }


def compute_bearing_temperature_rise(
    bearing_loads: BearingLoads,
    rotational_speed: np.ndarray,
    bearing_properties: BearingProperties,
    operating_conditions: Dict[str, float]) -> Dict[str, float]:
    """
    Estimate bearing temperature rise due to friction.
    
    This is a simplified model - actual temperature analysis requires
    detailed thermal modeling.
    
    Args:
        bearing_loads: BearingLoads object
        rotational_speed: Rotational speed [rpm]
        bearing_properties: BearingProperties object
        operating_conditions: Dict with ambient temperature, etc.
        
    Returns:
        Dictionary with temperature estimates
    """
    # Simplified friction coefficient (depends on bearing type, lubrication, etc.)
    mu = 0.002  # Typical for well-lubricated ball bearings
    
    # Mean values for steady-state analysis
    mean_radial_load = np.mean(bearing_loads.radial_load)
    mean_speed_rps = np.mean(rotational_speed) / 60  # [rev/s]
    
    # Friction torque (simplified)
    if hasattr(bearing_properties, 'bore_diameter') and bearing_properties.bore_diameter > 0:
        effective_radius = bearing_properties.bore_diameter * 0.001 / 2  # Convert mm to m
        friction_torque = mu * mean_radial_load * effective_radius  # [N⋅m]
    else:
        friction_torque = mu * mean_radial_load * 0.025  # Assume 50mm bore
    
    # Power dissipation
    power_dissipated = friction_torque * mean_speed_rps * 2 * np.pi  # [W]
    
    # Temperature rise (very simplified - would need thermal resistance model)
    ambient_temp = operating_conditions.get('ambient_temperature', 20)  # °C
    thermal_resistance = 10.0  # [°C/W] - typical for small bearings with air cooling
    
    temperature_rise = power_dissipated * thermal_resistance
    operating_temperature = ambient_temp + temperature_rise
    
    return {
        'friction_torque': friction_torque,        # [N⋅m]
        'power_dissipated': power_dissipated,      # [W]
        'temperature_rise': temperature_rise,      # [°C]
        'operating_temperature': operating_temperature,  # [°C]
        'thermal_limit_exceeded': operating_temperature > 80  # Typical limit
    }


# NOT YET USED: Intended as a high-level wrapper to run bearing analysis for all joints in one call; not yet called — main.py iterates over joints individually instead
def process_all_joint_bearings(
    simulation_results,
    bearing_configurations: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Process bearing analysis for all joints in the simulation.
    
    Args:
        simulation_results: SimulationResults object
        bearing_configurations: Dict with bearing config for each joint
        
    Returns:
        Dictionary with complete bearing analysis for all joints
    """
    bearing_analysis = {}
    
    joint_axes = {
        'joint1': np.array([0, 0, 1]),  # Z-axis rotation
        'joint2': np.array([0, 1, 0]),  # Y-axis rotation
        'joint3': np.array([1, 0, 0])   # X-axis rotation
    }
    
    for joint_name, joint_loads in simulation_results.joint_loads.items():
        
        # Extract load components
        from .loads import extract_load_components
        loads = extract_load_components(
            forces=joint_loads['force'],
            moments=joint_loads['moment'],
            joint_axis=joint_axes.get(joint_name, np.array([0, 0, 1]))
        )
        
        # Compute bearing loads
        bearing_loads = compute_bearing_loads(loads)
        
        # Get bearing configuration
        bearing_config = bearing_configurations.get(joint_name, {})
        bearing_props = BearingProperties(**bearing_config.get('properties', {}))
        
        # Bearing life analysis
        if bearing_props.dynamic_load_rating > 0:
            life_estimate = estimate_bearing_life_L10(
                equivalent_load_P=bearing_loads.equivalent_load_P,
                rotational_speed=bearing_loads.rotational_speed,
                dynamic_load_rating=bearing_props.dynamic_load_rating,
                bearing_type=bearing_props.bearing_type
            )
        else:
            life_estimate = {'L10_revolutions': 0, 'L10_hours': 0, 'L10_years': 0}
        
        # Bearing sizing recommendation
        sizing = select_bearing_size(bearing_loads)
        
        bearing_analysis[joint_name] = {
            'loads': bearing_loads,
            'properties': bearing_props,
            'life_estimate': life_estimate,
            'sizing_recommendation': sizing
        }
    
    return bearing_analysis