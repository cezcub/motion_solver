"""
Load analysis and processing for the motion platform simulation.

This module processes joint forces and moments to extract:
- Global force/moment components (Fx, Fy, Fz, Mx, My, Mz)
- Local joint loads (axial, radial, bending)
- Peak values and orientations
- Load envelopes and statistics
"""

import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, field
import warnings

from simulation.simulator import SimulationResults


@dataclass
class LoadComponents:
    """Container for load components at a joint."""
    
    # Global components
    Fx: np.ndarray = field(default_factory=lambda: np.array([]))  # Global X force [N]
    Fy: np.ndarray = field(default_factory=lambda: np.array([]))  # Global Y force [N]
    Fz: np.ndarray = field(default_factory=lambda: np.array([]))  # Global Z force [N]
    Mx: np.ndarray = field(default_factory=lambda: np.array([]))  # Global X moment [N⋅m]
    My: np.ndarray = field(default_factory=lambda: np.array([]))  # Global Y moment [N⋅m]
    Mz: np.ndarray = field(default_factory=lambda: np.array([]))  # Global Z moment [N⋅m]
    
    # Local components (joint-specific coordinates)
    F_axial: np.ndarray = field(default_factory=lambda: np.array([]))      # Axial force [N]
    F_radial: np.ndarray = field(default_factory=lambda: np.array([]))     # Radial force [N]
    M_bending: np.ndarray = field(default_factory=lambda: np.array([]))    # Bending moment [N⋅m]
    M_torsion: np.ndarray = field(default_factory=lambda: np.array([]))    # Torsional moment [N⋅m]
    
    # Resultant magnitudes
    F_magnitude: np.ndarray = field(default_factory=lambda: np.array([]))  # Total force magnitude [N]
    M_magnitude: np.ndarray = field(default_factory=lambda: np.array([]))  # Total moment magnitude [N⋅m]


@dataclass
class LoadStatistics:
    """Statistical analysis of loads."""
    
    # Peak values
    peak_force: float = 0.0
    peak_moment: float = 0.0
    peak_force_time: float = 0.0
    peak_moment_time: float = 0.0
    
    # Peak orientations (angles at which peaks occur)
    peak_force_orientation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    peak_moment_orientation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    
    # RMS values
    rms_force: float = 0.0
    rms_moment: float = 0.0
    
    # Mean and standard deviation
    mean_force: float = 0.0
    std_force: float = 0.0
    mean_moment: float = 0.0
    std_moment: float = 0.0
    
    # Extreme values per component
    extreme_values: Dict[str, Dict[str, float]] = field(default_factory=dict)


def extract_load_components(
    forces: np.ndarray,
    moments: np.ndarray,
    joint_axis: np.ndarray = np.array([0, 0, 1])
) -> LoadComponents:
    """
    Extract load components from force and moment time series.
    
    Args:
        forces: Force time series (N_times x 3) in global frame [N]
        moments: Moment time series (N_times x 3) in global frame [N⋅m]
        joint_axis: Joint axis direction in global frame (for axial/radial decomposition)
        
    Returns:
        LoadComponents object with all load components
    """
    forces = np.array(forces)
    moments = np.array(moments)
    joint_axis = np.array(joint_axis)
    
    if forces.ndim != 2 or forces.shape[1] != 3:
        raise ValueError("Forces must be (N_times x 3) array")
    if moments.ndim != 2 or moments.shape[1] != 3:
        raise ValueError("Moments must be (N_times x 3) array")
    if joint_axis.shape != (3,):
        raise ValueError("Joint axis must be 3-element vector")
    
    # Normalize joint axis
    joint_axis = joint_axis / np.linalg.norm(joint_axis)
    
    n_times = forces.shape[0]
    
    # Global components
    Fx, Fy, Fz = forces[:, 0], forces[:, 1], forces[:, 2]
    Mx, My, Mz = moments[:, 0], moments[:, 1], moments[:, 2]
    
    # Local components
    F_axial = np.zeros(n_times)
    F_radial = np.zeros(n_times)
    M_bending = np.zeros(n_times)
    M_torsion = np.zeros(n_times)
    
    for i in range(n_times):
        F = forces[i]
        M = moments[i]
        
        # Axial force (component along joint axis)
        F_axial[i] = np.dot(F, joint_axis)
        
        # Radial force (perpendicular to joint axis)
        F_radial_vector = F - F_axial[i] * joint_axis
        F_radial[i] = np.linalg.norm(F_radial_vector)
        
        # Torsional moment (component about joint axis)
        M_torsion[i] = np.dot(M, joint_axis)
        
        # Bending moment (perpendicular to joint axis)
        M_bending_vector = M - M_torsion[i] * joint_axis
        M_bending[i] = np.linalg.norm(M_bending_vector)
    
    # Resultant magnitudes
    F_magnitude = np.linalg.norm(forces, axis=1)
    M_magnitude = np.linalg.norm(moments, axis=1)
    
    return LoadComponents(
        Fx=Fx, Fy=Fy, Fz=Fz,
        Mx=Mx, My=My, Mz=Mz,
        F_axial=F_axial, F_radial=F_radial,
        M_bending=M_bending, M_torsion=M_torsion,
        F_magnitude=F_magnitude, M_magnitude=M_magnitude
    )


def compute_load_statistics(
    time: np.ndarray,
    loads: LoadComponents,
    joint_angles: Optional[np.ndarray] = None
) -> LoadStatistics:
    """
    Compute statistical analysis of loads.
    
    Args:
        time: Time vector
        loads: LoadComponents object
        joint_angles: Optional joint angles for orientation analysis (N_times x 3)
        
    Returns:
        LoadStatistics object
    """
    # Peak values
    peak_force_idx = np.argmax(loads.F_magnitude)
    peak_moment_idx = np.argmax(loads.M_magnitude)
    
    peak_force = loads.F_magnitude[peak_force_idx]
    peak_moment = loads.M_magnitude[peak_moment_idx]
    peak_force_time = time[peak_force_idx]
    peak_moment_time = time[peak_moment_idx]
    
    # Peak orientations
    peak_force_orientation = np.zeros(3)
    peak_moment_orientation = np.zeros(3)
    
    if joint_angles is not None:
        peak_force_orientation = joint_angles[peak_force_idx]
        peak_moment_orientation = joint_angles[peak_moment_idx]
    
    # RMS values
    rms_force = np.sqrt(np.mean(loads.F_magnitude**2))
    rms_moment = np.sqrt(np.mean(loads.M_magnitude**2))
    
    # Mean and standard deviation
    mean_force = np.mean(loads.F_magnitude)
    std_force = np.std(loads.F_magnitude)
    mean_moment = np.mean(loads.M_magnitude)
    std_moment = np.std(loads.M_magnitude)
    
    # Extreme values per component
    extreme_values = {
        'force': {
            'Fx_max': np.max(loads.Fx), 'Fx_min': np.min(loads.Fx),
            'Fy_max': np.max(loads.Fy), 'Fy_min': np.min(loads.Fy),
            'Fz_max': np.max(loads.Fz), 'Fz_min': np.min(loads.Fz),
            'F_axial_max': np.max(loads.F_axial), 'F_axial_min': np.min(loads.F_axial),
            'F_radial_max': np.max(loads.F_radial)
        },
        'moment': {
            'Mx_max': np.max(loads.Mx), 'Mx_min': np.min(loads.Mx),
            'My_max': np.max(loads.My), 'My_min': np.min(loads.My),
            'Mz_max': np.max(loads.Mz), 'Mz_min': np.min(loads.Mz),
            'M_torsion_max': np.max(loads.M_torsion), 'M_torsion_min': np.min(loads.M_torsion),
            'M_bending_max': np.max(loads.M_bending)
        }
    }
    
    return LoadStatistics(
        peak_force=peak_force,
        peak_moment=peak_moment,
        peak_force_time=peak_force_time,
        peak_moment_time=peak_moment_time,
        peak_force_orientation=peak_force_orientation,
        peak_moment_orientation=peak_moment_orientation,
        rms_force=rms_force,
        rms_moment=rms_moment,
        mean_force=mean_force,
        std_force=std_force,
        mean_moment=mean_moment,
        std_moment=std_moment,
        extreme_values=extreme_values
    )


# NOT YET USED: Intended to compute load envelopes (peak/confidence-level bounds) across multiple load cases; not yet called — only single-case load analysis is run in the current pipeline
def compute_load_envelopes(
    loads_dict: Dict[str, LoadComponents],
    confidence_level: float = 0.95
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Compute load envelopes across multiple load cases.
    
    Args:
        loads_dict: Dictionary of LoadComponents for different cases
        confidence_level: Confidence level for envelope (0-1)
        
    Returns:
        Dictionary with envelope data for each load component
    """
    if not loads_dict:
        return {}
    
    # Get first case to determine structure
    first_case = list(loads_dict.values())[0]
    n_times = len(first_case.F_magnitude)
    
    # Initialize envelope arrays
    envelopes = {
        'F_magnitude': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'M_magnitude': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'Fx': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'Fy': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'Fz': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'Mx': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'My': {'max': np.zeros(n_times), 'min': np.zeros(n_times)},
        'Mz': {'max': np.zeros(n_times), 'min': np.zeros(n_times)}
    }
    
    # Collect all values at each time step
    for i in range(n_times):
        values = {comp: [] for comp in envelopes.keys()}
        
        for loads in loads_dict.values():
            values['F_magnitude'].append(loads.F_magnitude[i])
            values['M_magnitude'].append(loads.M_magnitude[i])
            values['Fx'].append(loads.Fx[i])
            values['Fy'].append(loads.Fy[i])
            values['Fz'].append(loads.Fz[i])
            values['Mx'].append(loads.Mx[i])
            values['My'].append(loads.My[i])
            values['Mz'].append(loads.Mz[i])
        
        # Compute envelopes
        for comp in envelopes.keys():
            values_array = np.array(values[comp])
            
            if confidence_level >= 1.0:
                # Use absolute max/min
                envelopes[comp]['max'][i] = np.max(values_array)
                envelopes[comp]['min'][i] = np.min(values_array)
            else:
                # Use percentile-based envelope
                alpha = (1 - confidence_level) / 2
                lower_percentile = alpha * 100
                upper_percentile = (1 - alpha) * 100
                
                envelopes[comp]['max'][i] = np.percentile(values_array, upper_percentile)
                envelopes[comp]['min'][i] = np.percentile(values_array, lower_percentile)
    
    return envelopes


def analyze_load_frequency_content(
    time: np.ndarray,
    loads: LoadComponents,
    component: str = 'F_magnitude'
) -> Dict[str, np.ndarray]:
    """
    Analyze frequency content of loads using FFT.
    
    Args:
        time: Time vector
        loads: LoadComponents object
        component: Load component to analyze
        
    Returns:
        Dictionary with frequency analysis results
    """
    if not hasattr(loads, component):
        raise ValueError(f"Unknown load component: {component}")
    
    signal = getattr(loads, component)
    dt = time[1] - time[0]  # Assuming uniform time step
    
    # Compute FFT
    fft_signal = np.fft.fft(signal)
    frequencies = np.fft.fftfreq(len(signal), dt)
    
    # Take positive frequencies only
    positive_freq_idx = frequencies > 0
    frequencies = frequencies[positive_freq_idx]
    magnitude = np.abs(fft_signal[positive_freq_idx])
    phase = np.angle(fft_signal[positive_freq_idx])
    
    # Power spectral density
    psd = magnitude**2 / len(signal)
    
    return {
        'frequencies': frequencies,
        'magnitude': magnitude,
        'phase': phase,
        'psd': psd,
        'dominant_frequency': frequencies[np.argmax(magnitude)]
    }


def process_simulation_loads(
    results: SimulationResults,
    joint_axes: Optional[Dict[str, np.ndarray]] = None
) -> Dict[str, Any]:
    """
    Process loads from simulation results.
    
    Args:
        results: SimulationResults object from simulation
        joint_axes: Optional dictionary with joint axis directions
        
    Returns:
        Dictionary with processed load data for all joints
    """
    if joint_axes is None:
        # Default joint axes (Z for rotational joints)
        joint_axes = {
            'joint1': np.array([0, 0, 1]),  # Outer joint - Z axis
            'joint2': np.array([0, 1, 0]),  # Middle joint - Y axis  
            'joint3': np.array([1, 0, 0])   # Inner joint - X axis
        }
    
    # Joint-to-rotation-matrix key mapping (global → local frame)
    joint_r_matrix_key = {
        'joint1': 'R1',
        'joint2': 'R2',
        'joint3': 'R3',
    }

    # Axis index for extracting (θ1, θ2, θ3) from motion profile
    axis_theta_keys = ('axis1', 'axis2', 'axis3')
    motion_dict = results.motion_profile.to_dict() if results.motion_profile is not None else None

    processed_loads = {}

    for joint_name, joint_loads in results.joint_loads.items():
        # Extract load components
        loads = extract_load_components(
            forces=joint_loads['force'],
            moments=joint_loads['moment'],
            joint_axis=joint_axes.get(joint_name, np.array([0, 0, 1]))
        )

        # Compute statistics
        stats = compute_load_statistics(
            time=results.time,
            loads=loads
        )

        # Frequency analysis for force magnitude
        freq_analysis = analyze_load_frequency_content(
            time=results.time,
            loads=loads,
            component='F_magnitude'
        )

        # ── Spec output #5: platform config (θ1, θ2, θ3) at peak resultant ──
        peak_idx = int(np.argmax(loads.F_magnitude))
        if motion_dict is not None:
            platform_config_at_peak = {
                ax: float(motion_dict['theta'][ax][peak_idx])
                for ax in axis_theta_keys
            }
        else:
            platform_config_at_peak = {ax: float('nan') for ax in axis_theta_keys}

        # ── Spec output #3: direction cosines of peak resultant force ──
        peak_force_vec = joint_loads['force'][peak_idx]
        peak_force_mag = float(np.linalg.norm(peak_force_vec))
        if peak_force_mag > 1e-12:
            direction_cosines = {
                'l': float(peak_force_vec[0] / peak_force_mag),  # cos α with X
                'm': float(peak_force_vec[1] / peak_force_mag),  # cos β with Y
                'n': float(peak_force_vec[2] / peak_force_mag),  # cos γ with Z
            }
        else:
            direction_cosines = {'l': 0.0, 'm': 0.0, 'n': 0.0}

        # ── Spec output #2: loads in local joint frame at peak resultant ──
        r_key = joint_r_matrix_key.get(joint_name)
        R_matrices = results.kinematics.get('rotation_matrices', {})
        if r_key and r_key in R_matrices:
            R_at_peak = R_matrices[r_key][peak_idx]  # global-to-local
            force_local = R_at_peak @ peak_force_vec
            moment_local = R_at_peak @ joint_loads['moment'][peak_idx]
        else:
            force_local = peak_force_vec.copy()
            moment_local = joint_loads['moment'][peak_idx].copy()

        local_frame_loads_at_peak = {
            'Fx_local': float(force_local[0]),
            'Fy_local': float(force_local[1]),
            'Fz_local': float(force_local[2]),
            'Mx_local': float(moment_local[0]),
            'My_local': float(moment_local[1]),
            'Mz_local': float(moment_local[2]),
            'peak_resultant_force': peak_force_mag,
            'peak_resultant_moment': float(np.linalg.norm(joint_loads['moment'][peak_idx])),
        }

        processed_loads[joint_name] = {
            'components': loads,
            'statistics': stats,
            'frequency_analysis': freq_analysis,
            'local_frame_loads_at_peak': local_frame_loads_at_peak,   # spec #2
            'direction_cosines_at_peak': direction_cosines,            # spec #3
            'platform_config_at_peak': platform_config_at_peak,       # spec #5
        }

    return processed_loads


# NOT YET USED: Intended to identify which joint/case produces the governing design load based on a chosen criterion (peak force, peak moment, or RMS); not yet called in the pipeline
def identify_governing_load_case(
    processed_loads: Dict[str, Any],
    criteria: str = 'peak_force'
) -> Dict[str, str]:
    """
    Identify governing load case for each joint.
    
    Args:
        processed_loads: Processed load data from multiple cases
        criteria: Criteria for governing case ('peak_force', 'peak_moment', 'rms_force')
        
    Returns:
        Dictionary mapping joints to governing load case names
    """
    governing_cases = {}
    
    # This function would need multiple load cases to compare
    # For now, return the single case if available
    for joint_name in processed_loads:
        governing_cases[joint_name] = "single_case"
    
    return governing_cases


# NOT YET USED: Intended to reduce dynamic load time histories into a single equivalent static load value for structural design purposes; not yet called in the pipeline
def compute_equivalent_static_loads(
    loads: LoadComponents,
    method: str = 'peak'
) -> Dict[str, float]:
    """
    Compute equivalent static loads for design purposes.
    
    Args:
        loads: LoadComponents object
        method: Method for computing equivalent loads ('peak', 'rms', 'mean_plus_std')
        
    Returns:
        Dictionary with equivalent static load values
    """
    if method == 'peak':
        equivalent_loads = {
            'force': np.max(loads.F_magnitude),
            'moment': np.max(loads.M_magnitude),
            'axial_force': np.max(np.abs(loads.F_axial)),
            'radial_force': np.max(loads.F_radial),
            'bending_moment': np.max(loads.M_bending),
            'torsional_moment': np.max(np.abs(loads.M_torsion))
        }
    elif method == 'rms':
        equivalent_loads = {
            'force': np.sqrt(np.mean(loads.F_magnitude**2)),
            'moment': np.sqrt(np.mean(loads.M_magnitude**2)),
            'axial_force': np.sqrt(np.mean(loads.F_axial**2)),
            'radial_force': np.sqrt(np.mean(loads.F_radial**2)),
            'bending_moment': np.sqrt(np.mean(loads.M_bending**2)),
            'torsional_moment': np.sqrt(np.mean(loads.M_torsion**2))
        }
    elif method == 'mean_plus_std':
        equivalent_loads = {
            'force': np.mean(loads.F_magnitude) + np.std(loads.F_magnitude),
            'moment': np.mean(loads.M_magnitude) + np.std(loads.M_magnitude),
            'axial_force': np.mean(np.abs(loads.F_axial)) + np.std(loads.F_axial),
            'radial_force': np.mean(loads.F_radial) + np.std(loads.F_radial),
            'bending_moment': np.mean(loads.M_bending) + np.std(loads.M_bending),
            'torsional_moment': np.mean(np.abs(loads.M_torsion)) + np.std(loads.M_torsion)
        }
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return equivalent_loads