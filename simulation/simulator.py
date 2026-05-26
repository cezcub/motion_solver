"""
Main simulation engine for the 3-axis nested rotational motion platform.

This module orchestrates the complete simulation process, integrating
kinematics, dynamics, and force propagation over time.

The simulator follows a time-stepping approach:
1. For each time step:
   - Compute kinematics (positions, velocities, accelerations)
   - Compute dynamics (forces and moments) 
   - Propagate loads through the system
   - Store results
2. Return complete time history
"""

import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import time as time_module
import warnings

from config.default_parameters import SystemParameters
from inputs.motion_profiles import MotionProfile
from core.rigid_body import RigidBody
from core.kinematics import (
    compute_kinematics_time_series,
    compute_frame_positions,
    validate_kinematics
)
from core.dynamics import (
    compute_system_dynamics,
    propagate_joint_loads,
    validate_dynamics
)


@dataclass
class SimulationResults:
    """Container for complete simulation results."""
    
    # Meta information
    simulation_time: float = 0.0  # Wall clock time for simulation
    parameters: SystemParameters = None
    motion_profile: MotionProfile = None
    
    # Time vector
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Kinematic results
    kinematics: Dict[str, Any] = field(default_factory=dict)
    frame_positions: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Dynamic results  
    dynamics: Dict[str, Any] = field(default_factory=dict)
    joint_loads: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    
    # System states
    total_kinetic_energy: np.ndarray = field(default_factory=lambda: np.array([]))
    total_potential_energy: np.ndarray = field(default_factory=lambda: np.array([]))
    total_mechanical_energy: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Peak values for quick access
    peak_values: Dict[str, Any] = field(default_factory=dict)
    
    def compute_peak_values(self):
        """Compute peak values from simulation results."""
        self.peak_values = {}
        
        # Peak joint loads
        if self.joint_loads:
            self.peak_values['joint_loads'] = {}
            for joint_name, loads in self.joint_loads.items():
                self.peak_values['joint_loads'][joint_name] = {
                    'force_magnitude': np.max(np.linalg.norm(loads['force'], axis=1)),
                    'moment_magnitude': np.max(np.linalg.norm(loads['moment'], axis=1)),
                    'peak_force_time': self.time[np.argmax(np.linalg.norm(loads['force'], axis=1))],
                    'peak_moment_time': self.time[np.argmax(np.linalg.norm(loads['moment'], axis=1))]
                }
        
        # Peak energies
        if len(self.total_mechanical_energy) > 0:
            self.peak_values['energy'] = {
                'max_kinetic': np.max(self.total_kinetic_energy),
                'max_potential': np.max(self.total_potential_energy),
                'max_mechanical': np.max(self.total_mechanical_energy),
                'min_mechanical': np.min(self.total_mechanical_energy)
            }
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert results to dictionary format."""
        return {
            'simulation_time': self.simulation_time,
            'time': self.time,
            'kinematics': self.kinematics,
            'frame_positions': self.frame_positions,
            'dynamics': self.dynamics,
            'joint_loads': self.joint_loads,
            'energies': {
                'kinetic': self.total_kinetic_energy,
                'potential': self.total_potential_energy,
                'mechanical': self.total_mechanical_energy
            },
            'peak_values': self.peak_values
        }


class Simulator:
    """
    Main simulation engine for the motion platform.
    
    This class orchestrates the complete simulation process with proper
    separation of concerns and no side effects.
    """
    
    def __init__(self, parameters: SystemParameters):
        """
        Initialize simulator with system parameters.
        
        Args:
            parameters: Complete system parameters
        """
        self.parameters = parameters
        self._bodies = self._create_rigid_bodies()
        self._validate_parameters()
    
    def _create_rigid_bodies(self) -> Dict[str, RigidBody]:
        """Create rigid body objects from parameters."""
        bodies = {}
        
        # Create each body from parameters
        body_names = ['payload', 'inner', 'middle', 'outer']
        
        for name in body_names:
            if hasattr(self.parameters.masses, name):
                mass = getattr(self.parameters.masses, name)
                cg = getattr(self.parameters.cg, name)
                inertia = getattr(self.parameters.inertia, name)
                
                bodies[name] = RigidBody(
                    name=name.capitalize(),
                    mass=mass,
                    cg_local=cg.copy(),
                    inertia_local=inertia.copy()
                )
        
        return bodies
    
    def _validate_parameters(self):
        """Validate parameter consistency."""
        # Check that all required bodies exist
        required_bodies = ['payload', 'inner', 'middle', 'outer']
        for body_name in required_bodies:
            if body_name not in self._bodies:
                raise ValueError(f"Missing required body: {body_name}")
        
        # Validate individual body parameters
        for body in self._bodies.values():
            body.validate()
        
        # Check simulation parameters
        if self.parameters.simulation.dt <= 0:
            raise ValueError("Time step must be positive")
        
        if self.parameters.simulation.t_end <= self.parameters.simulation.t_start:
            raise ValueError("End time must be greater than start time")
    
    def run_simulation(
        self,
        motion_profile: MotionProfile,
        verbose: bool = True,
        validate_results: bool = True
    ) -> SimulationResults:
        """
        Run complete simulation with given motion profile.
        
        Args:
            motion_profile: Motion profile for all axes
            verbose: Print progress information
            validate_results: Perform validation checks on results
            
        Returns:
            Complete simulation results
        """
        start_time = time_module.time()
        
        if verbose:
            print("Starting multi-body dynamics simulation...")
            print(f"Time range: {self.parameters.simulation.t_start:.3f} to "
                  f"{self.parameters.simulation.t_end:.3f} s")
            print(f"Time step: {self.parameters.simulation.dt:.6f} s")
            print(f"Number of time steps: {len(motion_profile.time)}")
        
        # Step 1: Compute kinematics
        if verbose:
            print("Computing kinematics...")
        
        kinematics = self._compute_kinematics(motion_profile)
        
        if validate_results:
            validate_kinematics(kinematics)
        
        # Step 2: Compute frame positions
        frame_positions = compute_frame_positions(
            axis_offsets=self.parameters.axis_offsets.to_dict(),
            rotation_matrices=kinematics['rotation_matrices']
        )
        
        # Step 3: Compute dynamics
        if verbose:
            print("Computing dynamics...")
        
        dynamics = compute_system_dynamics(
            bodies=self._bodies,
            kinematics=kinematics,
            axis_offsets=self.parameters.axis_offsets.to_dict(),
            gravity_vector=self.parameters.constants.gravity_vector
        )
        
        if validate_results:
            validate_dynamics(dynamics)
        
        # Step 4: Propagate joint loads
        if verbose:
            print("Propagating joint loads...")
        
        joint_loads = propagate_joint_loads(
            body_forces=dynamics['forces'],
            body_moments=dynamics['moments'],
            axis_offsets=self.parameters.axis_offsets.to_dict(),
            frame_positions=frame_positions
        )
        
        # Step 5: Compute system energies
        total_ke, total_pe, total_me = self._compute_system_energies(dynamics)
        
        # Create results object
        simulation_time = time_module.time() - start_time
        
        results = SimulationResults(
            simulation_time=simulation_time,
            parameters=self.parameters,
            motion_profile=motion_profile,
            time=motion_profile.time,
            kinematics=kinematics,
            frame_positions=frame_positions,
            dynamics=dynamics,
            joint_loads=joint_loads,
            total_kinetic_energy=total_ke,
            total_potential_energy=total_pe,
            total_mechanical_energy=total_me
        )
        
        # Compute peak values
        results.compute_peak_values()
        
        if verbose:
            print(f"Simulation completed in {simulation_time:.3f} seconds")
            print(f"Peak joint 1 force: {results.peak_values['joint_loads']['joint1']['force_magnitude']:.1f} N")
            print(f"Peak joint 1 moment: {results.peak_values['joint_loads']['joint1']['moment_magnitude']:.1f} N⋅m")
        
        return results
    
    def _compute_kinematics(self, motion_profile: MotionProfile) -> Dict[str, Any]:
        """Compute kinematics for the motion profile."""
        motion_dict = motion_profile.to_dict()
        
        return compute_kinematics_time_series(
            time_vector=motion_dict['time'],
            theta_series=motion_dict['theta'],
            omega_series=motion_dict['omega'],
            alpha_series=motion_dict['alpha']
        )
    
    def _compute_system_energies(self, dynamics: Dict[str, Any]) -> tuple:
        """Compute total system energies."""
        n_times = len(dynamics['time'])
        
        total_ke = np.zeros(n_times)
        total_pe = np.zeros(n_times)
        
        for body_name in dynamics['kinetic_energies']:
            total_ke += dynamics['kinetic_energies'][body_name]
            total_pe += dynamics['potential_energies'][body_name]
        
        total_me = total_ke + total_pe
        
        return total_ke, total_pe, total_me
    
    def run_parametric_study(
        self,
        motion_profile: MotionProfile,
        parameter_variations: Dict[str, List[float]],
        verbose: bool = False
    ) -> Dict[str, SimulationResults]:
        """
        Run parametric study by varying specified parameters.
        
        Args:
            motion_profile: Base motion profile
            parameter_variations: Dict of parameter paths and values to vary
            verbose: Print progress information
            
        Returns:
            Dictionary of results keyed by parameter variation description
        """
        results = {}
        
        for param_path, values in parameter_variations.items():
            if verbose:
                print(f"Varying parameter {param_path}...")
            
            for i, value in enumerate(values):
                # Create modified parameters
                modified_params = self._modify_parameter(self.parameters, param_path, value)
                
                # Create new simulator with modified parameters
                temp_simulator = Simulator(modified_params)
                
                # Run simulation
                result_key = f"{param_path}_{i}_{value}"
                results[result_key] = temp_simulator.run_simulation(
                    motion_profile=motion_profile,
                    verbose=False
                )
                
                if verbose:
                    print(f"  {param_path} = {value}: Peak force = "
                          f"{results[result_key].peak_values['joint_loads']['joint1']['force_magnitude']:.1f} N")
        
        return results
    
    def _modify_parameter(
        self,
        params: SystemParameters,
        param_path: str,
        value: float
    ) -> SystemParameters:
        """Create modified parameters with single parameter changed."""
        # This is a simplified implementation
        # A more robust version would parse the parameter path dynamically
        
        import copy
        new_params = copy.deepcopy(params)
        
        if param_path == 'masses.payload':
            new_params.masses.payload = value
        elif param_path == 'masses.inner':
            new_params.masses.inner = value
        # Add more parameter paths as needed
        else:
            raise ValueError(f"Parameter path not implemented: {param_path}")
        
        return new_params
    
    def get_bodies(self) -> Dict[str, RigidBody]:
        """Get copy of rigid bodies for inspection."""
        return {name: body.copy() for name, body in self._bodies.items()}
    
    def validate_motion_profile(self, motion_profile: MotionProfile) -> None:
        """
        Validate motion profile against system limits.
        
        Args:
            motion_profile: Motion profile to validate
            
        Raises:
            ValueError: If profile violates system limits
        """
        limits = {
            'omega_max': self.parameters.limits.omega_max,
            'alpha_max': self.parameters.limits.alpha_max,
            'theta_max': self.parameters.limits.theta_max
        }
        
        from inputs.motion_profiles import validate_motion_profile
        validate_motion_profile(motion_profile, limits)
    
    def estimate_computation_time(
        self,
        motion_profile: MotionProfile,
        n_samples: int = 100
    ) -> float:
        """
        Estimate simulation computation time.
        
        Args:
            motion_profile: Motion profile to simulate
            n_samples: Number of time steps to use for estimation
            
        Returns:
            Estimated computation time in seconds
        """
        if len(motion_profile.time) <= n_samples:
            return 0.0  # Short simulation
        
        # Create shortened motion profile
        indices = np.linspace(0, len(motion_profile.time)-1, n_samples, dtype=int)
        
        from inputs.motion_profiles import MotionProfile, AxisMotion
        
        short_profile = MotionProfile(
            time=motion_profile.time[indices],
            axis1=AxisMotion(
                time=motion_profile.time[indices],
                theta=motion_profile.axis1.theta[indices],
                omega=motion_profile.axis1.omega[indices],
                alpha=motion_profile.axis1.alpha[indices]
            ),
            axis2=AxisMotion(
                time=motion_profile.time[indices],
                theta=motion_profile.axis2.theta[indices],
                omega=motion_profile.axis2.omega[indices],
                alpha=motion_profile.axis2.alpha[indices]
            ),
            axis3=AxisMotion(
                time=motion_profile.time[indices],
                theta=motion_profile.axis3.theta[indices],
                omega=motion_profile.axis3.omega[indices],
                alpha=motion_profile.axis3.alpha[indices]
            )
        )
        
        # Run short simulation
        start_time = time_module.time()
        self.run_simulation(short_profile, verbose=False, validate_results=False)
        sample_time = time_module.time() - start_time
        
        # Scale to full simulation
        scaling_factor = len(motion_profile.time) / n_samples
        estimated_time = sample_time * scaling_factor
        
        return estimated_time


# NOT YET USED: Convenience wrapper to run a full simulation using default parameters and an optional motion profile; not yet called in the pipeline (main.py constructs Simulator directly)
def run_simulation_with_defaults(
    motion_profile: Optional[MotionProfile] = None,
    parameters: Optional[SystemParameters] = None
) -> SimulationResults:
    """
    Convenience function to run simulation with default parameters.
    
    Args:
        motion_profile: Motion profile (uses default if None)
        parameters: System parameters (uses default if None)
        
    Returns:
        Simulation results
    """
    if parameters is None:
        from config.default_parameters import get_default_parameters
        parameters = get_default_parameters()
    
    if motion_profile is None:
        from inputs.motion_profiles import get_default_motion_profile
        motion_profile = get_default_motion_profile(
            dt=parameters.simulation.dt,
            t_end=parameters.simulation.t_end
        )
    
    simulator = Simulator(parameters)
    return simulator.run_simulation(motion_profile)