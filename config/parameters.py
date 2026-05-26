"""
Default parameters for the 3-axis nested rotational motion platform simulation.

This module defines the complete parameter structure with default values
for masses, centers of gravity, moments of inertia, axis offsets, and limits.

All values are in SI units: meters, kilograms, seconds, radians.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any


@dataclass
class MassProperties:
    """Mass properties for each body in the system."""
    payload: float = 800.0  # kg — spec §3.1 placeholder
    inner: float = 300.0    # kg — spec §3.2 placeholder
    middle: float = 500.0   # kg — spec §3.3 placeholder
    outer: float = 800.0    # kg — spec §3.4 placeholder


@dataclass
class CenterOfGravity:
    """Center of gravity coordinates for each body in local frame [x, y, z] meters.
    Estimated from geometry; replace with CAD mass-properties output before structural sizing.
    Offsets are relative to each body's joint/pivot origin."""
    payload: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0,  0.4]))  # cockpit seat + instruments biased ~0.4 m above pitch axis
    inner:   np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0,  0.05])) # inner ring nominally balanced; small vertical bias
    middle:  np.ndarray = field(default_factory=lambda: np.array([0.05, 0.0, 0.0]))  # small radial offset from roll axis
    outer:   np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0,  0.05])) # outer ring designed symmetric; small vertical bias


@dataclass
class MomentOfInertia:
    """Moment of inertia tensors for each body in local frame [kg⋅m²].
    Test values estimated as uniform box I = m*L²/6, symmetric about all axes.
    Products of inertia = 0 per spec §3.1.
    All values TBD from CAD — replace before structural sizing."""
    payload: np.ndarray = field(default_factory=lambda: np.array([
        [300.0,   0.0,   0.0],
        [  0.0, 300.0,   0.0],
        [  0.0,   0.0, 150.0]
    ]))  # 800 kg cockpit, ~1.5 m envelope
    inner: np.ndarray = field(default_factory=lambda: np.array([
        [112.0,   0.0,  0.0],
        [  0.0, 112.0,  0.0],
        [  0.0,   0.0, 56.0]
    ]))  # 300 kg inner frame, ~1.5 m envelope
    middle: np.ndarray = field(default_factory=lambda: np.array([
        [225.0,   0.0,   0.0],
        [  0.0, 225.0,   0.0],
        [  0.0,   0.0, 112.0]
    ]))  # 500 kg middle frame, ~1.8 m envelope
    outer: np.ndarray = field(default_factory=lambda: np.array([
        [400.0,   0.0,   0.0],
        [  0.0, 400.0,   0.0],
        [  0.0,   0.0, 200.0]
    ]))  # 800 kg outer frame, ~2.0 m envelope


@dataclass
class AxisOffsets:
    """Offsets between axis frames [x, y, z] meters.
    Estimated from typical gimbal geometry; confirm with design team / CAD."""
    a1_to_a2:      np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.6]))  # roll axis sits ~0.6 m above yaw axis
    a2_to_a3:      np.ndarray = field(default_factory=lambda: np.array([0.0, 0.5, 0.0]))  # pitch axis ~0.5 m inboard of roll axis
    a3_to_payload: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.2]))  # payload attachment ~0.2 m above pitch axis

    def to_dict(self) -> Dict[str, np.ndarray]:
        return {
            'a1_to_a2': self.a1_to_a2,
            'a2_to_a3': self.a2_to_a3,
            'a3_to_payload': self.a3_to_payload,
        }


@dataclass
class MotionLimits:
    """Motion limits for the platform — spec §3.6."""
    omega_max: float = 2.094    # rad/s  — 120 deg/s per spec
    alpha_max: float = 0.262    # rad/s² — 15 deg/s² per spec
    alpha_stop: float = 100.0   # rad/s² — TBD from drive/brake spec
    theta_max: float = 2 * np.pi  # rad  — continuous 360° rotation per spec §2


@dataclass
class PhysicalConstants:
    """Physical constants used in simulation."""
    gravity: float = 9.81  # m/s² - gravitational acceleration
    gravity_vector: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -9.81]))


@dataclass
class SimulationSettings:
    """Simulation time settings."""
    dt: float = 0.001           # s - time step
    t_start: float = 0.0        # s - start time
    t_end: float = 10.0         # s - end time
    tolerance: float = 1e-6     # numerical tolerance


@dataclass
class SystemParameters:
    """Complete system parameter structure."""
    masses: MassProperties = field(default_factory=MassProperties)
    cg: CenterOfGravity = field(default_factory=CenterOfGravity)
    inertia: MomentOfInertia = field(default_factory=MomentOfInertia)
    axis_offsets: AxisOffsets = field(default_factory=AxisOffsets)
    limits: MotionLimits = field(default_factory=MotionLimits)
    constants: PhysicalConstants = field(default_factory=PhysicalConstants)
    simulation: SimulationSettings = field(default_factory=SimulationSettings)

    def to_dict(self) -> Dict[str, Any]:
        """Convert parameters to dictionary format for backward compatibility."""
        return {
            "masses": {
                "payload": self.masses.payload,
                "inner": self.masses.inner,
                "middle": self.masses.middle,
                "outer": self.masses.outer
            },
            "cg": {
                "payload": self.cg.payload,
                "inner": self.cg.inner,
                "middle": self.cg.middle,
                "outer": self.cg.outer
            },
            "inertia": {
                "payload": self.inertia.payload,
                "inner": self.inertia.inner,
                "middle": self.inertia.middle,
                "outer": self.inertia.outer
            },
            "axis_offsets": {
                "a1_to_a2": self.axis_offsets.a1_to_a2,
                "a2_to_a3": self.axis_offsets.a2_to_a3,
                "a3_to_payload": self.axis_offsets.a3_to_payload
            },
            "limits": {
                "omega_max": self.limits.omega_max,
                "alpha_max": self.limits.alpha_max,
                "alpha_stop": self.limits.alpha_stop,
                "theta_max": self.limits.theta_max
            },
            "constants": {
                "gravity": self.constants.gravity,
                "gravity_vector": self.constants.gravity_vector
            },
            "simulation": {
                "dt": self.simulation.dt,
                "t_start": self.simulation.t_start,
                "t_end": self.simulation.t_end,
                "tolerance": self.simulation.tolerance
            }
        }

    def validate(self) -> None:
        """Validate parameter consistency and physical reasonableness."""
        validate_parameters(self)

    @classmethod
    def from_dict(cls, params_dict: Dict[str, Any]) -> 'SystemParameters':
        """Create SystemParameters from dictionary."""
        params = cls()
        
        if "masses" in params_dict:
            params.masses = MassProperties(**params_dict["masses"])
        
        if "cg" in params_dict:
            cg_data = {}
            for key, value in params_dict["cg"].items():
                cg_data[key] = np.array(value)
            params.cg = CenterOfGravity(**cg_data)
        
        if "inertia" in params_dict:
            inertia_data = {}
            for key, value in params_dict["inertia"].items():
                inertia_data[key] = np.array(value)
            params.inertia = MomentOfInertia(**inertia_data)
            
        if "axis_offsets" in params_dict:
            offset_data = {}
            for key, value in params_dict["axis_offsets"].items():
                offset_data[key] = np.array(value)
            params.axis_offsets = AxisOffsets(**offset_data)
            
        if "limits" in params_dict:
            params.limits = MotionLimits(**params_dict["limits"])
            
        if "constants" in params_dict:
            const_data = params_dict["constants"].copy()
            if "gravity_vector" in const_data:
                const_data["gravity_vector"] = np.array(const_data["gravity_vector"])
            params.constants = PhysicalConstants(**const_data)
            
        if "simulation" in params_dict:
            params.simulation = SimulationSettings(**params_dict["simulation"])
            
        return params


def get_default_parameters() -> SystemParameters:
    """Return default system parameters."""
    return SystemParameters()


def validate_parameters(params: SystemParameters) -> None:
    """
    Validate parameter consistency and physical reasonableness.
    
    Args:
        params: SystemParameters to validate
        
    Raises:
        ValueError: If parameters are invalid
    """
    # Check positive masses
    if any(mass <= 0 for mass in [params.masses.payload, params.masses.inner,
                                  params.masses.middle, params.masses.outer]):
        raise ValueError("All masses must be positive")
    
    # Check inertia tensor positive definiteness
    for body in ["payload", "inner", "middle", "outer"]:
        I = getattr(params.inertia, body)
        if not np.all(np.linalg.eigvals(I) > 0):
            raise ValueError(f"Inertia tensor for {body} must be positive definite")
    
    # Check limits
    if params.limits.omega_max <= 0:
        raise ValueError("Maximum angular velocity must be positive")
    if params.limits.alpha_max <= 0:
        raise ValueError("Maximum angular acceleration must be positive")
    if params.limits.alpha_stop <= 0:
        raise ValueError("Stop acceleration must be positive")
    
    # Check simulation settings
    if params.simulation.dt <= 0:
        raise ValueError("Time step must be positive")
    if params.simulation.t_end <= params.simulation.t_start:
        raise ValueError("End time must be greater than start time")