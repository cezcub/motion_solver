"""
Report generation for motion platform simulation results.

This module generates comprehensive structured reports including:
- Peak loads per joint
- Governing load case identification
- DAF values summary
- Bearing analysis inputs
- Drive system sizing inputs
- Design recommendations
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict, field
import json
from datetime import datetime

from simulation.simulator import SimulationResults
from postprocessing.loads import LoadComponents, LoadStatistics
from postprocessing.bearings import BearingLoads
from postprocessing.drive import DriveLoads, DriveSpecification
from postprocessing.daf import DAFResults
from validation.sanity_checks import ValidationResults
from analysis.sensitivity import SensitivityResults


@dataclass
class JointSummary:
    """Summary of loads and performance for a single joint."""
    
    joint_name: str
    
    # Peak loads
    peak_force_magnitude: float
    peak_moment_magnitude: float
    peak_force_components: List[float]
    peak_moment_components: List[float]
    
    # Load statistics
    rms_force: float
    rms_moment: float
    mean_force: float
    mean_moment: float
    
    # Timing information
    peak_force_time: float
    peak_moment_time: float
    
    # DAF values
    force_daf: float
    moment_daf: float

    # Spec output #2: loads resolved into local joint frame at peak resultant
    local_frame_loads_at_peak: Dict[str, float] = field(default_factory=dict)

    # Spec output #3: direction cosines of peak resultant force
    direction_cosines_at_peak: Dict[str, float] = field(default_factory=dict)

    # Spec output #5: platform configuration (θ1, θ2, θ3) at peak load
    platform_config_at_peak: Dict[str, float] = field(default_factory=dict)

    # Bearing information
    bearing_loads: Optional[BearingLoads] = None
    
    # Drive information
    drive_loads: Optional[DriveLoads] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = asdict(self)
        
        # Handle non-serializable objects
        if self.bearing_loads:
            result['bearing_loads'] = {
                'dynamic_load': float(self.bearing_loads.dynamic_load),
                'static_load': float(self.bearing_loads.static_load),
                'life_hours': float(self.bearing_loads.life_hours),
                'recommended_size': self.bearing_loads.recommended_size
            }
        
        if self.drive_loads:
            result['drive_loads'] = {
                'peak_torque': float(self.drive_loads.peak_torque),
                'rms_torque': float(self.drive_loads.rms_torque),
                'peak_power': float(self.drive_loads.peak_power),
                'continuous_power': float(self.drive_loads.continuous_power)
            }
        
        return result


@dataclass
class SystemSummary:
    """Overall system performance summary."""
    
    # System-wide peaks
    max_system_force: float
    max_system_moment: float
    governing_joint_force: str
    governing_joint_moment: str
    
    # Energy metrics
    peak_kinetic_energy: float
    total_energy_change: float
    energy_conservation_error: float
    
    # DAF summary
    max_force_daf: float
    max_moment_daf: float
    average_force_daf: float
    average_moment_daf: float
    
    # Motion characteristics
    max_angular_velocity: float
    max_angular_acceleration: float
    motion_amplitude: float
    
    # Validation status
    validation_passed: bool
    critical_violations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class DesignRecommendations:
    """Design recommendations based on analysis results."""
    
    # Load-based recommendations
    structural_recommendations: List[str]
    bearing_recommendations: List[str]
    drive_recommendations: List[str]
    
    # Dynamic response recommendations
    dynamics_recommendations: List[str]
    
    # Parameter sensitivity recommendations
    sensitivity_recommendations: List[str]
    
    # Safety factors
    recommended_safety_factors: Dict[str, float]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class ComprehensiveReport:
    """Complete analysis report."""
    
    # Metadata
    generated_at: str
    simulation_duration: float
    analysis_version: str
    
    # System configuration summary
    system_description: str
    motion_profile_description: str
    
    # Results
    system_summary: SystemSummary
    joint_summaries: List[JointSummary]
    design_recommendations: DesignRecommendations
    
    # Raw data references
    validation_results: Optional[ValidationResults] = None
    sensitivity_results: Optional[SensitivityResults] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            'generated_at': self.generated_at,
            'simulation_duration': self.simulation_duration,
            'analysis_version': self.analysis_version,
            'system_description': self.system_description,
            'motion_profile_description': self.motion_profile_description,
            'system_summary': self.system_summary.to_dict(),
            'joint_summaries': [js.to_dict() for js in self.joint_summaries],
        }
        
        # Add validation summary if available
        if self.validation_results:
            eq = self.validation_results.static_equilibrium
            energy = self.validation_results.energy_consistency
            result['validation_summary'] = {
                'all_checks_passed': self.validation_results.all_checks_passed,
                'force_equilibrium_error': float(eq.get('max_force_imbalance', float('nan'))),
                'moment_equilibrium_error': float(eq.get('max_moment_imbalance', float('nan'))),
                'energy_conservation_error': float(energy.get('relative_energy_change', float('nan'))),
                'failed_checks': self.validation_results.critical_failures
            }
        
        # Add sensitivity summary if available
        if self.sensitivity_results and self.sensitivity_results.most_sensitive_parameters:
            result['sensitivity_summary'] = {
                'most_sensitive_parameter': self.sensitivity_results.most_sensitive_parameters[0][0],
                'top_sensitive_parameters': self.sensitivity_results.most_sensitive_parameters[:5],
                'output_variation_ranges': self.sensitivity_results.output_ranges
            }
        
        return result
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)


def extract_joint_summary(
    joint_name: str,
    simulation_results: SimulationResults,
    load_statistics: Optional[LoadStatistics] = None,
    daf_results: Optional[DAFResults] = None,
    bearing_loads: Optional[BearingLoads] = None,
    drive_loads: Optional[DriveLoads] = None,
    processed_load: Optional[Dict[str, Any]] = None
) -> JointSummary:
    """
    Extract summary information for a single joint.
    
    Args:
        joint_name: Name of the joint
        simulation_results: Complete simulation results
        load_statistics: Processed load statistics
        daf_results: DAF analysis results
        bearing_loads: Bearing analysis results
        drive_loads: Drive analysis results
        
    Returns:
        JointSummary object
    """
    joint_loads = simulation_results.joint_loads[joint_name]
    forces = joint_loads['force']
    moments = joint_loads['moment']
    time = simulation_results.time
    
    # Peak magnitudes
    force_magnitudes = np.linalg.norm(forces, axis=1)
    moment_magnitudes = np.linalg.norm(moments, axis=1)
    
    peak_force_idx = np.argmax(force_magnitudes)
    peak_moment_idx = np.argmax(moment_magnitudes)
    
    peak_force_magnitude = force_magnitudes[peak_force_idx]
    peak_moment_magnitude = moment_magnitudes[peak_moment_idx]
    
    # Component peaks (signed)
    peak_force_components = [
        np.max(np.abs(forces[:, 0])),  # Fx
        np.max(np.abs(forces[:, 1])),  # Fy  
        np.max(np.abs(forces[:, 2]))   # Fz
    ]
    
    peak_moment_components = [
        np.max(np.abs(moments[:, 0])),  # Mx
        np.max(np.abs(moments[:, 1])),  # My
        np.max(np.abs(moments[:, 2]))   # Mz
    ]
    
    # Statistics
    rms_force = np.sqrt(np.mean(force_magnitudes**2))
    rms_moment = np.sqrt(np.mean(moment_magnitudes**2))
    mean_force = np.mean(force_magnitudes)
    mean_moment = np.mean(moment_magnitudes)
    
    # Timing
    peak_force_time = time[peak_force_idx] if len(time) > peak_force_idx else 0.0
    peak_moment_time = time[peak_moment_idx] if len(time) > peak_moment_idx else 0.0
    
    # DAF values
    force_daf = daf_results.overall_force_daf if daf_results else 1.0
    moment_daf = daf_results.overall_moment_daf if daf_results else 1.0

    # Spec outputs #2, #3, #5 — from processed load dict if available
    local_frame_loads_at_peak = (processed_load or {}).get('local_frame_loads_at_peak', {})
    direction_cosines_at_peak = (processed_load or {}).get('direction_cosines_at_peak', {})
    platform_config_at_peak   = (processed_load or {}).get('platform_config_at_peak', {})

    return JointSummary(
        joint_name=joint_name,
        peak_force_magnitude=float(peak_force_magnitude),
        peak_moment_magnitude=float(peak_moment_magnitude),
        peak_force_components=[float(x) for x in peak_force_components],
        peak_moment_components=[float(x) for x in peak_moment_components],
        rms_force=float(rms_force),
        rms_moment=float(rms_moment),
        mean_force=float(mean_force),
        mean_moment=float(mean_moment),
        peak_force_time=float(peak_force_time),
        peak_moment_time=float(peak_moment_time),
        force_daf=float(force_daf),
        moment_daf=float(moment_daf),
        local_frame_loads_at_peak=local_frame_loads_at_peak,
        direction_cosines_at_peak=direction_cosines_at_peak,
        platform_config_at_peak=platform_config_at_peak,
        bearing_loads=bearing_loads,
        drive_loads=drive_loads
    )


def extract_system_summary(
    simulation_results: SimulationResults,
    joint_summaries: List[JointSummary],
    validation_results: Optional[ValidationResults] = None
) -> SystemSummary:
    """
    Extract system-wide summary information.
    
    Args:
        simulation_results: Complete simulation results
        joint_summaries: Individual joint summaries
        validation_results: Validation results
        
    Returns:
        SystemSummary object
    """
    # Find governing joints
    max_force = 0.0
    max_moment = 0.0
    governing_joint_force = ""
    governing_joint_moment = ""
    
    force_dafs = []
    moment_dafs = []
    
    for joint_summary in joint_summaries:
        if joint_summary.peak_force_magnitude > max_force:
            max_force = joint_summary.peak_force_magnitude
            governing_joint_force = joint_summary.joint_name
        
        if joint_summary.peak_moment_magnitude > max_moment:
            max_moment = joint_summary.peak_moment_magnitude
            governing_joint_moment = joint_summary.joint_name
        
        force_dafs.append(joint_summary.force_daf)
        moment_dafs.append(joint_summary.moment_daf)
    
    # Energy metrics
    peak_kinetic_energy = 0.0
    total_energy_change = 0.0
    energy_conservation_error = 0.0
    
    if len(simulation_results.total_kinetic_energy) > 0:
        peak_kinetic_energy = float(np.max(simulation_results.total_kinetic_energy))
        
        if len(simulation_results.total_mechanical_energy) > 1:
            total_energy_change = float(
                simulation_results.total_mechanical_energy[-1] - 
                simulation_results.total_mechanical_energy[0]
            )
            
            # Energy conservation error as percentage
            initial_energy = simulation_results.total_mechanical_energy[0]
            if abs(initial_energy) > 1e-12:
                energy_conservation_error = abs(total_energy_change / initial_energy) * 100
    
    # Motion characteristics
    motion_dict = simulation_results.motion_profile.to_dict()
    max_angular_velocity = 0.0
    max_angular_acceleration = 0.0
    motion_amplitude = 0.0
    
    for axis in ['axis1', 'axis2', 'axis3']:
        omega = motion_dict['omega'][axis]
        alpha = motion_dict['alpha'][axis]
        theta = motion_dict['theta'][axis]
        
        max_angular_velocity = max(max_angular_velocity, np.max(np.abs(omega)))
        max_angular_acceleration = max(max_angular_acceleration, np.max(np.abs(alpha)))
        motion_amplitude = max(motion_amplitude, np.max(theta) - np.min(theta))
    
    # Validation status
    validation_passed = True
    critical_violations = []
    
    if validation_results:
        validation_passed = validation_results.all_checks_passed
        critical_violations = validation_results.critical_failures
    
    # DAF statistics
    max_force_daf = max(force_dafs) if force_dafs else 1.0
    max_moment_daf = max(moment_dafs) if moment_dafs else 1.0
    average_force_daf = np.mean(force_dafs) if force_dafs else 1.0
    average_moment_daf = np.mean(moment_dafs) if moment_dafs else 1.0
    
    return SystemSummary(
        max_system_force=float(max_force),
        max_system_moment=float(max_moment),
        governing_joint_force=governing_joint_force,
        governing_joint_moment=governing_joint_moment,
        peak_kinetic_energy=float(peak_kinetic_energy),
        total_energy_change=float(total_energy_change),
        energy_conservation_error=float(energy_conservation_error),
        max_force_daf=float(max_force_daf),
        max_moment_daf=float(max_moment_daf),
        average_force_daf=float(average_force_daf),
        average_moment_daf=float(average_moment_daf),
        max_angular_velocity=float(max_angular_velocity),
        max_angular_acceleration=float(max_angular_acceleration),
        motion_amplitude=float(motion_amplitude),
        validation_passed=validation_passed,
        critical_violations=critical_violations
    )


def generate_design_recommendations(
    system_summary: SystemSummary,
    joint_summaries: List[JointSummary],
    validation_results: Optional[ValidationResults] = None,
    sensitivity_results: Optional[SensitivityResults] = None
) -> DesignRecommendations:
    """
    Generate design recommendations based on analysis results.
    
    Args:
        system_summary: System-wide summary
        joint_summaries: Individual joint summaries
        validation_results: Validation results
        sensitivity_results: Sensitivity analysis results
        
    Returns:
        DesignRecommendations object
    """
    structural_recommendations = []
    bearing_recommendations = []
    drive_recommendations = []
    dynamics_recommendations = []
    sensitivity_recommendations = []
    
    # Structural recommendations
    if system_summary.max_system_force > 10000:  # Example threshold
        structural_recommendations.append(
            f"High system forces detected ({system_summary.max_system_force:.0f} N). "
            f"Consider structural reinforcement at {system_summary.governing_joint_force}."
        )
    
    if system_summary.max_system_moment > 5000:  # Example threshold
        structural_recommendations.append(
            f"High system moments detected ({system_summary.max_system_moment:.0f} N⋅m). "
            f"Verify structural capacity at {system_summary.governing_joint_moment}."
        )
    
    # Dynamic response recommendations
    if system_summary.max_force_daf > 2.0:
        dynamics_recommendations.append(
            f"High force DAF ({system_summary.max_force_daf:.2f}) indicates significant "
            "dynamic amplification. Consider motion profile optimization or damping."
        )
    
    if system_summary.max_moment_daf > 2.0:
        dynamics_recommendations.append(
            f"High moment DAF ({system_summary.max_moment_daf:.2f}) detected. "
            "Review motion acceleration profiles and add damping if possible."
        )
    
    if system_summary.energy_conservation_error > 1.0:  # > 1%
        dynamics_recommendations.append(
            f"Energy conservation error ({system_summary.energy_conservation_error:.2f}%) "
            "is high. Verify simulation settings and timestep size."
        )
    
    # Bearing recommendations — disabled; re-enable when bearing selection is ready
    # for joint_summary in joint_summaries:
    #     if joint_summary.bearing_loads:
    #         bearing_load = joint_summary.bearing_loads
    #         if bearing_load.life_hours < 8760:
    #             bearing_recommendations.append(...)
    #         if bearing_load.static_load > 0 and bearing_load.dynamic_load / bearing_load.static_load > 0.5:
    #             bearing_recommendations.append(...)
    
    # Drive recommendations  
    for joint_summary in joint_summaries:
        if joint_summary.drive_loads:
            drive_load = joint_summary.drive_loads
            
            if drive_load.peak_torque / drive_load.rms_torque > 3.0:
                drive_recommendations.append(
                    f"{joint_summary.joint_name}: High peak/RMS torque ratio "
                    f"({drive_load.peak_torque/drive_load.rms_torque:.1f}). "
                    "Size drive for peak torque or add torque limiting."
                )
            
            if drive_load.peak_power > 10000:  # 10 kW threshold
                drive_recommendations.append(
                    f"{joint_summary.joint_name}: High peak power ({drive_load.peak_power:.0f} W). "
                    "Consider power supply and thermal management requirements."
                )
    
    # Sensitivity recommendations
    if sensitivity_results and sensitivity_results.most_sensitive_parameters:
        top_param, top_sensitivity = sensitivity_results.most_sensitive_parameters[0]
        
        sensitivity_recommendations.append(
            f"Most sensitive parameter: {top_param}. "
            "Implement tight tolerance control and quality monitoring."
        )
        
        # Check for parameters with very high sensitivity
        high_sensitivity_params = [
            param for param, sens in sensitivity_results.most_sensitive_parameters[:5]
            if sens > 1000  # Arbitrary threshold
        ]
        
        if high_sensitivity_params:
            sensitivity_recommendations.append(
                f"Parameters with high sensitivity: {', '.join(high_sensitivity_params)}. "
                "Consider robust design methods or active compensation."
            )
    
    # Validation-based recommendations
    if validation_results and not validation_results.all_checks_passed:
        for failed_check in validation_results.failed_checks:
            if 'static equilibrium' in failed_check.lower():
                structural_recommendations.append(
                    "Static equilibrium violation detected. Verify load path analysis "
                    "and boundary conditions."
                )
            elif 'energy' in failed_check.lower():
                dynamics_recommendations.append(
                    "Energy conservation violation detected. Review damping models "
                    "and numerical integration settings."
                )
    
    # Recommended safety factors
    recommended_safety_factors = {
        'structural': 2.0,  # Based on peak loads
        'bearing_static': 1.5,
        'bearing_dynamic': 2.0,
        'drive_torque': 1.3,
        'drive_power': 1.5
    }
    
    # Adjust safety factors based on DAF
    if system_summary.max_force_daf > 1.5:
        recommended_safety_factors['structural'] = 2.5
        recommended_safety_factors['bearing_dynamic'] = 2.5
    
    if system_summary.energy_conservation_error > 0.5:
        recommended_safety_factors['structural'] = 2.5
        recommended_safety_factors['drive_torque'] = 1.5
    
    return DesignRecommendations(
        structural_recommendations=structural_recommendations,
        bearing_recommendations=bearing_recommendations,
        drive_recommendations=drive_recommendations,
        dynamics_recommendations=dynamics_recommendations,
        sensitivity_recommendations=sensitivity_recommendations,
        recommended_safety_factors=recommended_safety_factors
    )


def generate_comprehensive_report(
    simulation_results: SimulationResults,
    system_parameters,
    load_components: Optional[Dict[str, LoadComponents]] = None,
    daf_results: Optional[Dict[str, DAFResults]] = None,
    bearing_results: Optional[Dict[str, BearingLoads]] = None,
    drive_results: Optional[Dict[str, DriveLoads]] = None,
    validation_results: Optional[ValidationResults] = None,
    sensitivity_results: Optional[SensitivityResults] = None,
    processed_loads: Optional[Dict[str, Any]] = None
) -> ComprehensiveReport:
    """
    Generate comprehensive analysis report from all results.
    
    Args:
        simulation_results: Complete simulation results
        system_parameters: System configuration parameters
        load_components: Load analysis results
        daf_results: DAF analysis results
        bearing_results: Bearing analysis results
        drive_results: Drive system analysis results
        validation_results: Validation results
        sensitivity_results: Sensitivity analysis results
        
    Returns:
        ComprehensiveReport object
    """
    # Extract joint summaries
    joint_summaries = []
    
    for joint_name in simulation_results.joint_loads.keys():
        joint_bearing_loads = bearing_results.get(joint_name) if bearing_results else None
        joint_drive_loads = drive_results.get(joint_name) if drive_results else None
        joint_daf_results = daf_results.get(joint_name) if daf_results else None
        
        joint_summary = extract_joint_summary(
            joint_name=joint_name,
            simulation_results=simulation_results,
            daf_results=joint_daf_results,
            bearing_loads=joint_bearing_loads,
            drive_loads=joint_drive_loads,
            processed_load=(processed_loads or {}).get(joint_name)
        )
        
        joint_summaries.append(joint_summary)
    
    # Extract system summary
    system_summary = extract_system_summary(
        simulation_results=simulation_results,
        joint_summaries=joint_summaries,
        validation_results=validation_results
    )
    
    # Generate recommendations
    design_recommendations = generate_design_recommendations(
        system_summary=system_summary,
        joint_summaries=joint_summaries,
        validation_results=validation_results,
        sensitivity_results=sensitivity_results
    )
    
    # System description
    system_description = (
        f"3-axis nested rotational motion platform with "
        f"{len(simulation_results.joint_loads)} joints. "
        f"Simulation duration: {simulation_results.time[-1]:.2f} s, "
        f"Time steps: {len(simulation_results.time)}"
    )
    
    # Motion profile description
    motion_dict = simulation_results.motion_profile.to_dict()
    motion_description = (
        f"Motion profile with {len(motion_dict['time'])} time points. "
        f"Max angular velocity: {system_summary.max_angular_velocity:.2f} rad/s, "
        f"Max acceleration: {system_summary.max_angular_acceleration:.2f} rad/s², "
        f"Motion amplitude: {np.degrees(system_summary.motion_amplitude):.1f}°"
    )
    
    return ComprehensiveReport(
        generated_at=datetime.now().isoformat(),
        simulation_duration=float(simulation_results.time[-1]),
        analysis_version="1.0.0",
        system_description=system_description,
        motion_profile_description=motion_description,
        system_summary=system_summary,
        joint_summaries=joint_summaries,
        design_recommendations=design_recommendations,
        validation_results=validation_results,
        sensitivity_results=sensitivity_results
    )


def save_report_to_file(
    report: ComprehensiveReport,
    filepath: str,
    format: str = "json"
) -> None:
    """
    Save comprehensive report to file.
    
    Args:
        report: Report to save
        filepath: Output file path
        format: Output format ("json", "txt")
    """
    if format.lower() == "json":
        with open(filepath, 'w') as f:
            f.write(report.to_json())
    
    elif format.lower() == "txt":
        with open(filepath, 'w') as f:
            f.write(generate_text_report(report))
    
    else:
        raise ValueError(f"Unsupported format: {format}")


def generate_text_report(report: ComprehensiveReport) -> str:
    """
    Generate human-readable text report — numerical results only.
    """
    W = 80
    lines = []

    def sep(char='='):  lines.append(char * W)
    def hdr(title):     lines.append(f"\n{title}"); lines.append('-' * W)
    def row(label, value, unit=''):
        lines.append(f"  {label:<40} {value}{'  ' + unit if unit else ''}")

    sep()
    lines.append("MOTION PLATFORM ANALYSIS REPORT".center(W))
    sep()
    lines.append(f"Generated : {report.generated_at}")
    lines.append(f"Version   : {report.analysis_version}")

    # ── System configuration ──────────────────────────────────────────────────
    hdr("SYSTEM CONFIGURATION")
    lines.append(f"  {report.system_description}")
    lines.append(f"  {report.motion_profile_description}")

    # ── System-level summary ──────────────────────────────────────────────────
    hdr("SYSTEM SUMMARY")
    s = report.system_summary
    row("Peak system force",          f"{s.max_system_force:>12.1f}",  f"N    (governing: {s.governing_joint_force})")
    row("Peak system moment",         f"{s.max_system_moment:>12.1f}",  f"N·m  (governing: {s.governing_joint_moment})")
    row("Max force DAF",              f"{s.max_force_daf:>12.3f}",  "[-]")
    row("Max moment DAF",             f"{s.max_moment_daf:>12.3f}",  "[-]")
    row("Peak kinetic energy",        f"{s.peak_kinetic_energy:>12.1f}",  "J")
    row("Energy conservation error",  f"{s.energy_conservation_error:>12.2e}",  "[-]")
    row("Max angular velocity",       f"{s.max_angular_velocity:>12.4f}",  "rad/s")
    row("Max angular acceleration",   f"{s.max_angular_acceleration:>12.4f}",  "rad/s²")
    row("Validation",                 "PASSED" if s.validation_passed else "FAILED")
    if not s.validation_passed:
        for v in s.critical_violations:
            lines.append(f"    ✗ {v}")

    # ── Per-joint detail ──────────────────────────────────────────────────────
    for js in report.joint_summaries:
        hdr(f"JOINT: {js.joint_name.upper()}")

        # --- Global loads ---
        lines.append("  Global frame loads (peak resultant timestep):")
        row("  Peak resultant force",    f"{js.peak_force_magnitude:>12.1f}",  "N")
        row("  Peak resultant moment",   f"{js.peak_moment_magnitude:>12.1f}",  "N·m")
        row("  RMS force",               f"{js.rms_force:>12.1f}",  "N")
        row("  RMS moment",              f"{js.rms_moment:>12.1f}",  "N·m")
        row("  Mean force",              f"{js.mean_force:>12.1f}",  "N")
        row("  Mean moment",             f"{js.mean_moment:>12.1f}",  "N·m")
        row("  Peak force time",         f"{js.peak_force_time:>12.4f}",  "s")
        row("  Peak moment time",        f"{js.peak_moment_time:>12.4f}",  "s")
        row("  Force DAF",               f"{js.force_daf:>12.3f}",  "[-]")
        row("  Moment DAF",              f"{js.moment_daf:>12.3f}",  "[-]")

        # --- Direction cosines at peak (spec output #3) ---
        dc = js.direction_cosines_at_peak
        if dc:
            lines.append("  Direction cosines of peak resultant force:")
            row("  cos α (X)",  f"{dc.get('l', float('nan')):>12.6f}",  "[-]")
            row("  cos β (Y)",  f"{dc.get('m', float('nan')):>12.6f}",  "[-]")
            row("  cos γ (Z)",  f"{dc.get('n', float('nan')):>12.6f}",  "[-]")

        # --- Platform config at peak (spec output #5) ---
        pc = js.platform_config_at_peak
        if pc:
            lines.append("  Platform configuration at peak load:")
            row("  θ1 (yaw/outer)",   f"{pc.get('axis1', float('nan')):>12.6f}",  "rad")
            row("  θ2 (roll/middle)", f"{pc.get('axis2', float('nan')):>12.6f}",  "rad")
            row("  θ3 (pitch/inner)", f"{pc.get('axis3', float('nan')):>12.6f}",  "rad")

        # --- Local joint frame loads at peak (spec output #2) ---
        lf = js.local_frame_loads_at_peak
        if lf:
            lines.append("  Loads in local joint frame at peak:")
            row("  Fx_local",  f"{lf.get('Fx_local', float('nan')):>12.1f}",  "N")
            row("  Fy_local",  f"{lf.get('Fy_local', float('nan')):>12.1f}",  "N")
            row("  Fz_local",  f"{lf.get('Fz_local', float('nan')):>12.1f}",  "N")
            row("  Mx_local",  f"{lf.get('Mx_local', float('nan')):>12.1f}",  "N·m")
            row("  My_local",  f"{lf.get('My_local', float('nan')):>12.1f}",  "N·m")
            row("  Mz_local",  f"{lf.get('Mz_local', float('nan')):>12.1f}",  "N·m")

        # --- Bearing ---
        bl = js.bearing_loads
        if bl:
            lines.append("  Bearing loads (ISO 281):")
            lines.append("    Radial:")
            row("    Peak radial load",             f"{bl.peak_radial:>12.1f}",  "N")
            row("    RMS radial load",              f"{bl.rms_radial:>12.1f}",  "N")
            lines.append("    Axial:")
            row("    Peak axial load",              f"{bl.peak_axial:>12.1f}",  "N")
            row("    RMS axial load",               f"{bl.rms_axial:>12.1f}",  "N")
            lines.append("    Combined:")
            row("    Dynamic load (RMS equivalent)", f"{bl.dynamic_load:>12.1f}",  "N")
            row("    Static load (peak combined)",   f"{bl.static_load:>12.1f}",  "N")
            life_str = f"{bl.life_hours:>12.0f}" if bl.life_hours != float('inf') else "         ∞   "
            row("    L10 bearing life",              life_str,  "hours")

        # --- Drive ---
        dl = js.drive_loads
        if dl:
            lines.append("  Drive loads:")
            row("  Peak torque",       f"{dl.peak_torque:>12.1f}",  "N·m")
            row("  RMS torque",        f"{dl.rms_torque:>12.1f}",  "N·m")
            row("  Peak power",        f"{dl.peak_power:>12.1f}",  "W")
            row("  Continuous power",  f"{dl.continuous_power:>12.1f}",  "W")

    # ── Validation detail ─────────────────────────────────────────────────────
    if report.validation_results:
        hdr("VALIDATION CHECKS")
        vr = report.validation_results
        eq = vr.static_equilibrium
        en = vr.energy_consistency
        row("Force equilibrium error",   f"{eq.get('max_force_imbalance', float('nan')):>12.2e}",  "[-]")
        row("Moment equilibrium error",  f"{eq.get('max_moment_imbalance', float('nan')):>12.2e}",  "[-]")
        row("Relative energy change",    f"{en.get('relative_energy_change', float('nan')):>12.2e}",  "[-]")
        if vr.critical_failures:
            lines.append("  Critical failures:")
            for f_ in vr.critical_failures:
                lines.append(f"    ✗ {f_}")

    lines.append("")
    sep()
    return "\n".join(lines)
