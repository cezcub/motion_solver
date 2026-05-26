"""
Dynamic Amplification Factor (DAF) analysis for the motion platform.

This module computes DAF values to quantify dynamic effects:
DAF = dynamic_peak / static_reference

DAF analysis helps understand:
- How much dynamic motion amplifies loads compared to static conditions
- Critical frequencies and resonance effects  
- Design margin requirements for dynamic loading
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from dataclasses import dataclass, field
import warnings

from simulation.simulator import SimulationResults


@dataclass
class DAFResults:
    """Container for Dynamic Amplification Factor results."""
    
    # DAF values per component
    force_daf: Dict[str, float] = field(default_factory=dict)     # Force DAF by component
    moment_daf: Dict[str, float] = field(default_factory=dict)    # Moment DAF by component  
    
    # Overall DAF values
    overall_force_daf: float = 0.0     # Maximum force DAF
    overall_moment_daf: float = 0.0    # Maximum moment DAF
    
    # Reference values (static or quasi-static)
    static_reference: Dict[str, float] = field(default_factory=dict)
    dynamic_peaks: Dict[str, float] = field(default_factory=dict)
    
    # Frequency analysis
    dominant_frequencies: Dict[str, float] = field(default_factory=dict)
    frequency_daf: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Critical conditions
    worst_case_time: float = 0.0       # Time of maximum DAF
    worst_case_component: str = ""     # Component with maximum DAF


@dataclass
class StaticReference:
    """Static reference loads for DAF calculation."""
    
    # Static load components
    static_forces: Dict[str, np.ndarray] = field(default_factory=dict)   # [N]
    static_moments: Dict[str, np.ndarray] = field(default_factory=dict)  # [N⋅m]
    
    # Gravity-only loads
    gravity_forces: Dict[str, np.ndarray] = field(default_factory=dict)
    gravity_moments: Dict[str, np.ndarray] = field(default_factory=dict)
    
    # Quasi-static loads (slow motion)
    quasi_static_forces: Dict[str, np.ndarray] = field(default_factory=dict)
    quasi_static_moments: Dict[str, np.ndarray] = field(default_factory=dict)


def compute_static_reference_loads(
    simulation_results: SimulationResults,
    reference_type: str = 'gravity'
) -> StaticReference:
    """
    Compute static reference loads for DAF calculation.
    
    Args:
        simulation_results: SimulationResults with dynamic analysis
        reference_type: Type of reference ('gravity', 'quasi_static', 'mean')
        
    Returns:
        StaticReference object with reference load values
    """
    static_ref = StaticReference()
    
    for joint_name, joint_loads in simulation_results.joint_loads.items():
        forces = joint_loads['force']
        moments = joint_loads['moment']
        
        if reference_type == 'gravity':
            # For forces: use the time-mean (force is constant or near-constant
            # in a gravity-dominated system, so mean ≈ static gravity load).
            # For moments: the first timestep has near-zero moment (starts from
            # rest), so we use the time-mean moment as the quasi-static reference
            # instead of the initial value to avoid an artificially inflated DAF.
            static_ref.gravity_forces[joint_name] = np.mean(forces, axis=0)
            static_ref.gravity_moments[joint_name] = np.mean(moments, axis=0)
            
        elif reference_type == 'quasi_static':
            # Use time-averaged values as quasi-static reference
            static_ref.quasi_static_forces[joint_name] = np.mean(forces, axis=0)
            static_ref.quasi_static_moments[joint_name] = np.mean(moments, axis=0)
            
        elif reference_type == 'mean':
            # Use mean values as reference
            static_ref.static_forces[joint_name] = np.mean(forces, axis=0)
            static_ref.static_moments[joint_name] = np.mean(moments, axis=0)
            
        else:
            raise ValueError(f"Unknown reference type: {reference_type}")
    
    return static_ref


def compute_static_loads_from_motion(
    simulation_results: SimulationResults,
    scale_factor: float = 0.01
) -> StaticReference:
    """
    Compute static reference by running simulation with very slow motion.
    
    Args:
        simulation_results: Original dynamic simulation results
        scale_factor: Factor to scale motion speeds (e.g., 0.01 for 1% speed)
        
    Returns:
        StaticReference with quasi-static loads
    """
    # This would require re-running simulation with scaled motion
    # For now, use simplified approach with filtered results
    
    static_ref = StaticReference()
    
    for joint_name, joint_loads in simulation_results.joint_loads.items():
        forces = joint_loads['force']
        moments = joint_loads['moment']
        
        # Apply low-pass filter to approximate quasi-static response
        from scipy import signal
        
        # Design low-pass filter (cutoff at 0.1 Hz)
        sos = signal.butter(4, 0.1, btype='low', fs=1000, output='sos')  # Assume 1kHz sample rate
        
        # Filter each component
        static_forces = np.zeros_like(forces)
        static_moments = np.zeros_like(moments)
        
        for i in range(3):
            static_forces[:, i] = signal.sosfilt(sos, forces[:, i])
            static_moments[:, i] = signal.sosfilt(sos, moments[:, i])
        
        static_ref.quasi_static_forces[joint_name] = static_forces
        static_ref.quasi_static_moments[joint_name] = static_moments
    
    return static_ref


def compute_daf_per_joint(
    dynamic_loads: np.ndarray,
    static_reference: np.ndarray,
    time: np.ndarray,
    component_names: List[str] = None
) -> Dict[str, Any]:
    """
    Compute DAF for a single joint.
    
    Args:
        dynamic_loads: Dynamic load time series (N_times x N_components)
        static_reference: Static reference loads (N_times x N_components or N_components)
        time: Time vector
        component_names: Names for each load component
        
    Returns:
        Dictionary with DAF analysis for the joint
    """
    dynamic_loads = np.array(dynamic_loads)
    static_reference = np.array(static_reference)
    
    if component_names is None:
        component_names = [f'component_{i}' for i in range(dynamic_loads.shape[1])]
    
    # Ensure static reference has same shape
    if static_reference.ndim == 1:
        static_reference = np.tile(static_reference, (dynamic_loads.shape[0], 1))
    
    # Compute DAF for each component
    daf_results = {}
    
    for i, comp_name in enumerate(component_names):
        dynamic_series = dynamic_loads[:, i]
        static_series = static_reference[:, i]
        
        # Avoid division by zero
        static_nonzero = np.where(np.abs(static_series) > 1e-6, static_series, 1e-6)
        
        # DAF time series
        daf_time_series = np.abs(dynamic_series) / np.abs(static_nonzero)
        
        # Peak DAF
        peak_daf = np.max(daf_time_series)
        peak_time = time[np.argmax(daf_time_series)]
        
        # Mean DAF
        mean_daf = np.mean(daf_time_series)
        
        # RMS DAF
        rms_daf = np.sqrt(np.mean(daf_time_series**2))
        
        daf_results[comp_name] = {
            'peak_daf': peak_daf,
            'mean_daf': mean_daf,
            'rms_daf': rms_daf,
            'peak_time': peak_time,
            'daf_time_series': daf_time_series,
            'dynamic_peak': np.max(np.abs(dynamic_series)),
            'static_reference': np.mean(np.abs(static_series))
        }
    
    # Overall joint DAF (maximum across all components)
    all_peak_dafs = [result['peak_daf'] for result in daf_results.values()]
    overall_daf = np.max(all_peak_dafs)
    worst_component = component_names[np.argmax(all_peak_dafs)]
    
    return {
        'component_daf': daf_results,
        'overall_daf': overall_daf,
        'worst_component': worst_component
    }


def compute_system_daf(
    simulation_results: SimulationResults,
    static_reference: StaticReference
) -> Dict[str, DAFResults]:
    """
    Compute DAF for the complete system.
    
    Args:
        simulation_results: Dynamic simulation results
        static_reference: Static reference loads
        
    Returns:
        Dictionary with DAF results for each joint
    """
    system_daf = {}
    
    for joint_name, joint_loads in simulation_results.joint_loads.items():
        
        # Dynamic loads
        dynamic_forces = joint_loads['force']
        dynamic_moments = joint_loads['moment']
        dynamic_loads = np.hstack([dynamic_forces, dynamic_moments])
        
        # Static reference
        if joint_name in static_reference.quasi_static_forces:
            static_forces = static_reference.quasi_static_forces[joint_name]
            static_moments = static_reference.quasi_static_moments[joint_name]
        elif joint_name in static_reference.gravity_forces:
            static_forces = static_reference.gravity_forces[joint_name]
            static_moments = static_reference.gravity_moments[joint_name]
        else:
            # Use mean as fallback
            static_forces = np.mean(dynamic_forces, axis=0)
            static_moments = np.mean(dynamic_moments, axis=0)
        
        static_loads = np.hstack([static_forces, static_moments])
        
        # Component names
        component_names = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        
        # Compute DAF for this joint
        joint_daf = compute_daf_per_joint(
            dynamic_loads=dynamic_loads,
            static_reference=static_loads,
            time=simulation_results.time,
            component_names=component_names
        )
        
        # Create DAFResults object
        force_daf = {}
        moment_daf = {}
        static_ref_dict = {}
        dynamic_peaks_dict = {}
        
        for i, comp_name in enumerate(component_names):
            comp_result = joint_daf['component_daf'][comp_name]
            
            if i < 3:  # Force components
                force_daf[comp_name] = comp_result['peak_daf']
            else:  # Moment components
                moment_daf[comp_name] = comp_result['peak_daf']
            
            static_ref_dict[comp_name] = comp_result['static_reference']
            dynamic_peaks_dict[comp_name] = comp_result['dynamic_peak']
        
        system_daf[joint_name] = DAFResults(
            force_daf=force_daf,
            moment_daf=moment_daf,
            overall_force_daf=np.max(list(force_daf.values())),
            overall_moment_daf=np.max(list(moment_daf.values())),
            static_reference=static_ref_dict,
            dynamic_peaks=dynamic_peaks_dict,
            worst_case_component=joint_daf['worst_component']
        )
    
    return system_daf


# NOT YET USED: Intended to compute DAF broken down by frequency band using spectral analysis; not yet called — only broadband DAF is computed in the current pipeline
def analyze_frequency_dependent_daf(
    time: np.ndarray,
    dynamic_signal: np.ndarray,
    static_reference: float,
    frequency_bands: Optional[List[Tuple[float, float]]] = None
) -> Dict[str, Any]:
    """
    Analyze frequency-dependent DAF using spectral analysis.
    
    Args:
        time: Time vector
        dynamic_signal: Dynamic load time series
        static_reference: Static reference value
        frequency_bands: Optional frequency bands for analysis
        
    Returns:
        Dictionary with frequency-dependent DAF analysis
    """
    if frequency_bands is None:
        # Default frequency bands [Hz]
        frequency_bands = [(0, 1), (1, 5), (5, 10), (10, 50), (50, 100)]
    
    dt = time[1] - time[0]
    fs = 1.0 / dt  # Sample frequency
    
    # Compute FFT
    fft_signal = np.fft.fft(dynamic_signal)
    frequencies = np.fft.fftfreq(len(dynamic_signal), dt)
    
    # Power spectral density
    psd = np.abs(fft_signal)**2 / len(dynamic_signal)
    
    # Analyze each frequency band
    band_analysis = {}
    
    for i, (f_low, f_high) in enumerate(frequency_bands):
        # Find indices in frequency band
        band_indices = np.where((frequencies >= f_low) & (frequencies <= f_high))[0]
        
        if len(band_indices) > 0:
            # RMS in frequency band
            band_rms = np.sqrt(np.sum(psd[band_indices]))
            
            # DAF for this band
            band_daf = band_rms / abs(static_reference) if abs(static_reference) > 1e-6 else 0
            
            # Dominant frequency in band
            band_psd = psd[band_indices]
            band_freqs = frequencies[band_indices]
            
            if len(band_freqs) > 0:
                dominant_freq = band_freqs[np.argmax(band_psd)]
            else:
                dominant_freq = (f_low + f_high) / 2
            
            band_analysis[f'band_{f_low}_{f_high}_Hz'] = {
                'frequency_range': (f_low, f_high),
                'rms_amplitude': band_rms,
                'daf': band_daf,
                'dominant_frequency': dominant_freq,
                'energy_fraction': np.sum(band_psd) / np.sum(psd)
            }
    
    return {
        'band_analysis': band_analysis,
        'total_rms': np.sqrt(np.sum(psd)),
        'dominant_frequency': frequencies[np.argmax(psd)],
        'frequencies': frequencies,
        'psd': psd
    }


def identify_critical_frequencies(
    daf_results: Dict[str, DAFResults],
    threshold_daf: float = 2.0
) -> Dict[str, List[float]]:
    """
    Identify critical frequencies where DAF exceeds threshold.
    
    Args:
        daf_results: DAF results for all joints
        threshold_daf: DAF threshold for identifying critical frequencies
        
    Returns:
        Dictionary with critical frequencies for each joint
    """
    critical_frequencies = {}
    
    for joint_name, daf_result in daf_results.items():
        joint_critical_freqs = []
        
        # Check if any DAF values exceed threshold
        all_dafs = list(daf_result.force_daf.values()) + list(daf_result.moment_daf.values())
        
        if any(daf > threshold_daf for daf in all_dafs):
            # Would need frequency analysis to identify specific frequencies
            # For now, store the worst case information
            if hasattr(daf_result, 'dominant_frequencies'):
                for comp, freq in daf_result.dominant_frequencies.items():
                    if comp in daf_result.force_daf:
                        if daf_result.force_daf[comp] > threshold_daf:
                            joint_critical_freqs.append(freq)
                    if comp in daf_result.moment_daf:
                        if daf_result.moment_daf[comp] > threshold_daf:
                            joint_critical_freqs.append(freq)
        
        critical_frequencies[joint_name] = list(set(joint_critical_freqs))  # Remove duplicates
    
    return critical_frequencies


def compute_design_margins(
    daf_results: Dict[str, DAFResults],
    target_safety_factor: float = 2.0
) -> Dict[str, Dict[str, float]]:
    """
    Compute design margins based on DAF analysis.
    
    Args:
        daf_results: DAF results for all joints
        target_safety_factor: Target safety factor for design
        
    Returns:
        Dictionary with design margin recommendations
    """
    design_margins = {}
    
    for joint_name, daf_result in daf_results.items():
        
        # Maximum DAF for forces and moments
        max_force_daf = daf_result.overall_force_daf
        max_moment_daf = daf_result.overall_moment_daf
        
        # Required margin = DAF * target_safety_factor
        force_margin = max_force_daf * target_safety_factor
        moment_margin = max_moment_daf * target_safety_factor
        
        # Design recommendations
        design_margins[joint_name] = {
            'force_design_margin': force_margin,
            'moment_design_margin': moment_margin,
            'max_force_daf': max_force_daf,
            'max_moment_daf': max_moment_daf,
            'dynamic_amplification_severe': max_force_daf > 3.0 or max_moment_daf > 3.0,
            'requires_dynamic_analysis': max_force_daf > 1.5 or max_moment_daf > 1.5
        }
    
    return design_margins


def generate_daf_report(
    daf_results: Dict[str, DAFResults],
    design_margins: Dict[str, Dict[str, float]]
) -> str:
    """
    Generate DAF analysis report.
    
    Args:
        daf_results: DAF results for all joints
        design_margins: Design margin recommendations
        
    Returns:
        Formatted DAF report string
    """
    report = []
    report.append("DYNAMIC AMPLIFICATION FACTOR (DAF) ANALYSIS REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Summary table
    report.append("SUMMARY TABLE")
    report.append("-" * 30)
    report.append(f"{'Joint':<10} {'Force DAF':<12} {'Moment DAF':<12} {'Worst Component':<15}")
    report.append("-" * 55)
    
    for joint_name, daf_result in daf_results.items():
        report.append(
            f"{joint_name:<10} "
            f"{daf_result.overall_force_daf:<12.2f} "
            f"{daf_result.overall_moment_daf:<12.2f} "
            f"{daf_result.worst_case_component:<15}"
        )
    
    report.append("")
    report.append("")
    
    # Detailed analysis per joint
    for joint_name, daf_result in daf_results.items():
        report.append(f"JOINT: {joint_name.upper()}")
        report.append("-" * 25)
        
        # Force DAF
        report.append("Force Components:")
        for comp, daf_val in daf_result.force_daf.items():
            report.append(f"  {comp}: DAF = {daf_val:.2f}")
        
        report.append("")
        
        # Moment DAF  
        report.append("Moment Components:")
        for comp, daf_val in daf_result.moment_daf.items():
            report.append(f"  {comp}: DAF = {daf_val:.2f}")
        
        report.append("")
        
        # Design margins
        if joint_name in design_margins:
            margins = design_margins[joint_name]
            report.append("Design Recommendations:")
            report.append(f"  Force Design Margin: {margins['force_design_margin']:.1f}x")
            report.append(f"  Moment Design Margin: {margins['moment_design_margin']:.1f}x")
            
            if margins['dynamic_amplification_severe']:
                report.append("  WARNING: Severe dynamic amplification detected!")
            elif margins['requires_dynamic_analysis']:
                report.append("  NOTE: Dynamic analysis recommended for design")
            else:
                report.append("  INFO: Low dynamic amplification")
        
        report.append("")
        report.append("")
    
    # Overall recommendations
    report.append("OVERALL RECOMMENDATIONS")
    report.append("-" * 30)
    
    max_system_daf = max(
        max(daf.overall_force_daf, daf.overall_moment_daf) 
        for daf in daf_results.values()
    )
    
    if max_system_daf > 5.0:
        report.append("• CRITICAL: Very high dynamic amplification (DAF > 5)")
        report.append("  - Consider resonance avoidance in motion planning")
        report.append("  - Implement active vibration control")
        report.append("  - Use high damping materials/joints")
    elif max_system_daf > 3.0:
        report.append("• HIGH: Significant dynamic amplification (DAF > 3)")
        report.append("  - Apply dynamic load factors in design")
        report.append("  - Consider motion profile optimization")
    elif max_system_daf > 1.5:
        report.append("• MODERATE: Noticeable dynamic effects (DAF > 1.5)")
        report.append("  - Use dynamic analysis for critical components")
        report.append("  - Standard dynamic design factors adequate")
    else:
        report.append("• LOW: Minimal dynamic amplification (DAF < 1.5)")
        report.append("  - Quasi-static analysis may be sufficient")
    
    return "\n".join(report)


# NOT YET USED: Intended as a high-level wrapper to run the full DAF analysis pipeline (static reference, per-joint DAF, design margins) in a single call; not yet called in the pipeline
def process_complete_daf_analysis(
    simulation_results: SimulationResults
) -> Dict[str, Any]:
    """
    Perform complete DAF analysis for simulation results.
    
    Args:
        simulation_results: SimulationResults from dynamics simulation
        
    Returns:
        Dictionary with complete DAF analysis
    """
    # Compute static reference loads
    static_ref = compute_static_reference_loads(
        simulation_results=simulation_results,
        reference_type='quasi_static'
    )
    
    # Compute system DAF
    daf_results = compute_system_daf(
        simulation_results=simulation_results,
        static_reference=static_ref
    )
    
    # Identify critical frequencies
    critical_freqs = identify_critical_frequencies(daf_results)
    
    # Compute design margins
    design_margins = compute_design_margins(daf_results)
    
    # Generate report
    report = generate_daf_report(daf_results, design_margins)
    
    return {
        'daf_results': daf_results,
        'static_reference': static_ref,
        'critical_frequencies': critical_freqs,
        'design_margins': design_margins,
        'report': report
    }