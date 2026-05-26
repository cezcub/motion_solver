"""
Sensitivity analysis for the motion platform simulation.

This module automates parameter sweeps to understand:
- Parameter variations ±20% (mass)
- CG variations ±50 mm
- Acceleration variations ±20%
- Effect on peak outputs and design drivers

Enables automated parameter studies to identify critical design parameters.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

from simulation.simulator import Simulator, SimulationResults
from config.default_parameters import SystemParameters
from inputs.motion_profiles import MotionProfile


@dataclass
class ParameterVariation:
    """Definition of a parameter variation."""
    
    parameter_path: str         # e.g., "masses.payload"
    base_value: float          # Base parameter value
    variation_type: str        # "relative", "absolute"
    variations: List[float]    # List of variation values
    description: str = ""      # Human-readable description


@dataclass
class SensitivityCase:
    """Single case in sensitivity analysis."""
    
    case_id: str
    parameter_changes: Dict[str, float]  # Parameter path -> new value
    parameters: SystemParameters
    results: Optional[SimulationResults] = None
    
    # Key metrics extracted from results
    peak_force: float = 0.0
    peak_moment: float = 0.0
    max_daf: float = 0.0
    max_acceleration: float = 0.0


@dataclass
class SensitivityResults:
    """Complete sensitivity analysis results."""
    
    # All cases
    cases: List[SensitivityCase] = field(default_factory=list)
    
    # Parameter variations studied
    parameter_variations: List[ParameterVariation] = field(default_factory=list)
    
    # Summary statistics
    sensitivity_coefficients: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Rankings
    most_sensitive_parameters: List[Tuple[str, float]] = field(default_factory=list)
    
    # Output ranges
    output_ranges: Dict[str, Dict[str, float]] = field(default_factory=dict)
    
    # Statistical analysis
    correlation_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    parameter_names: List[str] = field(default_factory=list)


def create_standard_parameter_variations(
    base_parameters: SystemParameters
) -> List[ParameterVariation]:
    """
    Create standard parameter variations for sensitivity analysis.
    
    As specified:
    - Mass ±20%
    - CG ±50 mm
    - Acceleration ±20%
    
    Args:
        base_parameters: Base system parameters
        
    Returns:
        List of ParameterVariation objects
    """
    variations = []
    
    # Mass variations (±20%)
    mass_params = ['payload', 'inner', 'middle', 'outer']
    for mass_param in mass_params:
        base_mass = getattr(base_parameters.masses, mass_param)
        variations.append(ParameterVariation(
            parameter_path=f"masses.{mass_param}",
            base_value=base_mass,
            variation_type="relative",
            variations=[-0.2, -0.1, 0.0, 0.1, 0.2],  # ±20%
            description=f"{mass_param.capitalize()} mass variation"
        ))
    
    # CG variations (±50 mm = ±0.05 m)
    cg_params = ['payload', 'inner', 'middle', 'outer']
    cg_components = ['x', 'y', 'z']
    
    for cg_param in cg_params:
        base_cg = getattr(base_parameters.cg, cg_param)
        for i, component in enumerate(cg_components):
            base_value = base_cg[i]
            variations.append(ParameterVariation(
                parameter_path=f"cg.{cg_param}.{component}",
                base_value=base_value,
                variation_type="absolute",
                variations=[-0.05, -0.025, 0.0, 0.025, 0.05],  # ±50 mm
                description=f"{cg_param.capitalize()} CG {component} variation"
            ))
    
    # Motion acceleration variations (±20%)
    # This would modify the motion profile scaling, not parameters directly
    variations.append(ParameterVariation(
        parameter_path="motion.acceleration_scale",
        base_value=1.0,
        variation_type="relative",
        variations=[-0.2, -0.1, 0.0, 0.1, 0.2],  # ±20%
        description="Motion acceleration scaling"
    ))
    
    return variations


def modify_parameters(
    base_parameters: SystemParameters,
    parameter_path: str,
    new_value: float
) -> SystemParameters:
    """
    Modify system parameters at specified path.
    
    Args:
        base_parameters: Base parameters to modify
        parameter_path: Dot-separated path to parameter
        new_value: New parameter value
        
    Returns:
        Modified SystemParameters object
    """
    # Create deep copy to avoid modifying original
    modified_params = copy.deepcopy(base_parameters)
    
    # Parse parameter path
    path_parts = parameter_path.split('.')
    
    if len(path_parts) == 2:
        # Simple case: masses.payload, etc.
        section, param = path_parts
        if section == "masses":
            setattr(modified_params.masses, param, new_value)
        elif section == "limits":
            setattr(modified_params.limits, param, new_value)
        elif section == "constants":
            setattr(modified_params.constants, param, new_value)
        elif section == "simulation":
            setattr(modified_params.simulation, param, new_value)
        else:
            raise ValueError(f"Unknown parameter section: {section}")
            
    elif len(path_parts) == 3:
        # Complex case: cg.payload.x, inertia.inner.xx, etc.
        section, subsection, component = path_parts
        
        if section == "cg":
            base_cg = getattr(modified_params.cg, subsection).copy()
            if component == 'x':
                base_cg[0] = new_value
            elif component == 'y':
                base_cg[1] = new_value
            elif component == 'z':
                base_cg[2] = new_value
            else:
                raise ValueError(f"Unknown CG component: {component}")
            setattr(modified_params.cg, subsection, base_cg)
            
        elif section == "axis_offsets":
            base_offset = getattr(modified_params.axis_offsets, subsection).copy()
            if component == 'x':
                base_offset[0] = new_value
            elif component == 'y':
                base_offset[1] = new_value
            elif component == 'z':
                base_offset[2] = new_value
            else:
                raise ValueError(f"Unknown offset component: {component}")
            setattr(modified_params.axis_offsets, subsection, base_offset)
        else:
            raise ValueError(f"Unknown parameter section: {section}")
    else:
        raise ValueError(f"Unsupported parameter path: {parameter_path}")
    
    return modified_params


def modify_motion_profile(
    base_motion_profile: MotionProfile,
    scale_factor: float
) -> MotionProfile:
    """
    Scale motion profile accelerations.
    
    Args:
        base_motion_profile: Base motion profile
        scale_factor: Scaling factor for accelerations
        
    Returns:
        Modified motion profile
    """
    from inputs.motion_profiles import MotionProfile, AxisMotion
    
    # Scale accelerations while keeping positions and velocities consistent
    # This is a simplified approach - more sophisticated scaling could be implemented
    
    scaled_profile = MotionProfile(
        time=base_motion_profile.time.copy(),
        axis1=AxisMotion(
            time=base_motion_profile.time.copy(),
            theta=base_motion_profile.axis1.theta.copy(),
            omega=base_motion_profile.axis1.omega * np.sqrt(scale_factor),  # Scale for consistency
            alpha=base_motion_profile.axis1.alpha * scale_factor
        ),
        axis2=AxisMotion(
            time=base_motion_profile.time.copy(),
            theta=base_motion_profile.axis2.theta.copy(),
            omega=base_motion_profile.axis2.omega * np.sqrt(scale_factor),
            alpha=base_motion_profile.axis2.alpha * scale_factor
        ),
        axis3=AxisMotion(
            time=base_motion_profile.time.copy(),
            theta=base_motion_profile.axis3.theta.copy(),
            omega=base_motion_profile.axis3.omega * np.sqrt(scale_factor),
            alpha=base_motion_profile.axis3.alpha * scale_factor
        )
    )
    
    return scaled_profile


def extract_key_metrics(simulation_results: SimulationResults) -> Dict[str, float]:
    """
    Extract key metrics from simulation results for sensitivity analysis.
    
    Args:
        simulation_results: Complete simulation results
        
    Returns:
        Dictionary with key metrics
    """
    metrics = {}
    
    # Peak forces and moments across all joints
    peak_forces = []
    peak_moments = []
    
    for joint_name, joint_loads in simulation_results.joint_loads.items():
        forces = joint_loads['force']
        moments = joint_loads['moment']
        
        peak_force = np.max(np.linalg.norm(forces, axis=1))
        peak_moment = np.max(np.linalg.norm(moments, axis=1))
        
        peak_forces.append(peak_force)
        peak_moments.append(peak_moment)
        
        metrics[f'peak_force_{joint_name}'] = peak_force
        metrics[f'peak_moment_{joint_name}'] = peak_moment
    
    # System-level metrics
    metrics['peak_force_system'] = max(peak_forces) if peak_forces else 0.0
    metrics['peak_moment_system'] = max(peak_moments) if peak_moments else 0.0
    
    # Energy metrics
    if len(simulation_results.total_kinetic_energy) > 0:
        metrics['peak_kinetic_energy'] = np.max(simulation_results.total_kinetic_energy)
        metrics['total_energy_change'] = (simulation_results.total_mechanical_energy[-1] - 
                                        simulation_results.total_mechanical_energy[0])
    
    # Motion metrics from motion profile
    motion_dict = simulation_results.motion_profile.to_dict()
    max_accelerations = []
    
    for axis in ['axis1', 'axis2', 'axis3']:
        alpha = motion_dict['alpha'][axis]
        max_accel = np.max(np.abs(alpha))
        max_accelerations.append(max_accel)
        metrics[f'max_acceleration_{axis}'] = max_accel
    
    metrics['max_acceleration_system'] = max(max_accelerations) if max_accelerations else 0.0
    
    return metrics


def run_single_sensitivity_case(
    case_params: Tuple[str, Dict[str, float], SystemParameters, MotionProfile]
) -> SensitivityCase:
    """
    Run single sensitivity case (for parallel execution).
    
    Args:
        case_params: Tuple of (case_id, parameter_changes, parameters, motion_profile)
        
    Returns:
        SensitivityCase with results
    """
    case_id, parameter_changes, parameters, motion_profile = case_params
    
    try:
        # Create simulator and run
        simulator = Simulator(parameters)
        results = simulator.run_simulation(motion_profile, verbose=False)
        
        # Extract key metrics
        metrics = extract_key_metrics(results)
        
        # Create case
        case = SensitivityCase(
            case_id=case_id,
            parameter_changes=parameter_changes,
            parameters=parameters,
            results=results,
            peak_force=metrics.get('peak_force_system', 0.0),
            peak_moment=metrics.get('peak_moment_system', 0.0),
            max_acceleration=metrics.get('max_acceleration_system', 0.0)
        )
        
        return case
        
    except Exception as e:
        # Return case with error information
        return SensitivityCase(
            case_id=case_id,
            parameter_changes=parameter_changes,
            parameters=parameters,
            results=None
        )


def run_sensitivity_analysis(
    base_parameters: SystemParameters,
    base_motion_profile: MotionProfile,
    parameter_variations: Optional[List[ParameterVariation]] = None,
    max_workers: int = 4,
    one_at_a_time: bool = True
) -> SensitivityResults:
    """
    Run complete sensitivity analysis.
    
    Args:
        base_parameters: Base system parameters
        base_motion_profile: Base motion profile
        parameter_variations: List of parameter variations (uses standard if None)
        max_workers: Number of parallel workers
        one_at_a_time: If True, vary one parameter at a time; if False, full factorial
        
    Returns:
        Complete sensitivity analysis results
    """
    if parameter_variations is None:
        parameter_variations = create_standard_parameter_variations(base_parameters)
    
    # Generate cases
    cases_to_run = []
    
    if one_at_a_time:
        # One-at-a-time sensitivity (OAT)
        for param_var in parameter_variations:
            for variation in param_var.variations:
                # Calculate new value
                if param_var.variation_type == "relative":
                    new_value = param_var.base_value * (1 + variation)
                else:  # absolute
                    new_value = param_var.base_value + variation
                
                # Skip baseline case for non-motion parameters
                if variation == 0.0 and param_var.parameter_path != "motion.acceleration_scale":
                    continue
                
                case_id = f"{param_var.parameter_path}_{variation:+.3f}"
                parameter_changes = {param_var.parameter_path: new_value}
                
                # Modify parameters or motion profile
                if param_var.parameter_path == "motion.acceleration_scale":
                    modified_params = base_parameters
                    motion_profile = modify_motion_profile(base_motion_profile, 1 + variation)
                else:
                    modified_params = modify_parameters(base_parameters, param_var.parameter_path, new_value)
                    motion_profile = base_motion_profile
                
                cases_to_run.append((case_id, parameter_changes, modified_params, motion_profile))
    
    else:
        # Full factorial design (warning: can be very large)
        warnings.warn("Full factorial design can generate many cases")
        
        # Create all combinations (limited to first few parameters to avoid explosion)
        limited_variations = parameter_variations[:5]  # Limit to avoid too many cases
        
        variation_lists = []
        param_paths = []
        
        for param_var in limited_variations:
            variation_lists.append(param_var.variations)
            param_paths.append(param_var.parameter_path)
        
        for variation_combo in itertools.product(*variation_lists):
            case_id = "_".join([f"{path}_{var:+.3f}" for path, var in zip(param_paths, variation_combo)])
            
            parameter_changes = {}
            modified_params = base_parameters
            
            for param_path, variation in zip(param_paths, variation_combo):
                param_var = next(pv for pv in limited_variations if pv.parameter_path == param_path)
                
                if param_var.variation_type == "relative":
                    new_value = param_var.base_value * (1 + variation)
                else:
                    new_value = param_var.base_value + variation
                
                parameter_changes[param_path] = new_value
                
                if param_path != "motion.acceleration_scale":
                    modified_params = modify_parameters(modified_params, param_path, new_value)
            
            motion_profile = base_motion_profile
            if "motion.acceleration_scale" in parameter_changes:
                scale_factor = parameter_changes["motion.acceleration_scale"] - 1.0
                motion_profile = modify_motion_profile(base_motion_profile, 1 + scale_factor)
            
            cases_to_run.append((case_id, parameter_changes, modified_params, motion_profile))
    
    print(f"Running sensitivity analysis with {len(cases_to_run)} cases...")
    
    # Run cases in parallel
    cases = []
    
    if max_workers == 1:
        # Sequential execution
        for case_params in cases_to_run:
            case = run_single_sensitivity_case(case_params)
            cases.append(case)
            print(f"Completed case: {case.case_id}")
    
    else:
        # Parallel execution
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_single_sensitivity_case, case_params) 
                      for case_params in cases_to_run]
            
            for future in as_completed(futures):
                case = future.result()
                cases.append(case)
                print(f"Completed case: {case.case_id}")
    
    # Analyze results
    results = analyze_sensitivity_results(cases, parameter_variations)
    
    return results


def analyze_sensitivity_results(
    cases: List[SensitivityCase],
    parameter_variations: List[ParameterVariation]
) -> SensitivityResults:
    """
    Analyze sensitivity analysis results to extract insights.
    
    Args:
        cases: List of completed sensitivity cases
        parameter_variations: Parameter variations studied
        
    Returns:
        SensitivityResults with analysis
    """
    # Filter successful cases
    successful_cases = [case for case in cases if case.results is not None]
    
    if not successful_cases:
        return SensitivityResults(cases=cases, parameter_variations=parameter_variations)
    
    # Collect data for analysis
    parameter_names = []
    parameter_values = []
    output_metrics = {
        'peak_force': [],
        'peak_moment': [],
        'max_acceleration': []
    }
    
    # Find baseline case (all variations = 0)
    baseline_case = None
    for case in successful_cases:
        if all(abs(change) < 1e-6 for change in case.parameter_changes.values()):
            baseline_case = case
            break
    
    if baseline_case is None:
        # Use first case as baseline
        baseline_case = successful_cases[0]
    
    # Calculate sensitivity coefficients
    sensitivity_coefficients = {}
    
    for param_var in parameter_variations:
        param_path = param_var.parameter_path
        sensitivity_coefficients[param_path] = {}
        
        # Find cases that vary this parameter
        param_cases = [case for case in successful_cases 
                      if param_path in case.parameter_changes]
        
        if len(param_cases) >= 2:
            # Calculate sensitivity as d(output)/d(parameter)
            param_values = [case.parameter_changes[param_path] for case in param_cases]
            
            for metric_name in output_metrics.keys():
                if metric_name == 'peak_force':
                    metric_values = [case.peak_force for case in param_cases]
                elif metric_name == 'peak_moment':
                    metric_values = [case.peak_moment for case in param_cases]
                elif metric_name == 'max_acceleration':
                    metric_values = [case.max_acceleration for case in param_cases]
                
                # Linear sensitivity coefficient
                if len(param_values) > 1 and np.std(param_values) > 1e-12:
                    sensitivity = np.polyfit(param_values, metric_values, 1)[0]
                    sensitivity_coefficients[param_path][metric_name] = sensitivity
                else:
                    sensitivity_coefficients[param_path][metric_name] = 0.0
    
    # Rank parameters by sensitivity
    most_sensitive = []
    
    for param_path, sensitivities in sensitivity_coefficients.items():
        # Use maximum absolute sensitivity across all metrics
        max_sensitivity = max(abs(s) for s in sensitivities.values())
        most_sensitive.append((param_path, max_sensitivity))
    
    most_sensitive.sort(key=lambda x: x[1], reverse=True)
    
    # Output ranges
    output_ranges = {}
    for metric_name in output_metrics.keys():
        if metric_name == 'peak_force':
            values = [case.peak_force for case in successful_cases]
        elif metric_name == 'peak_moment':
            values = [case.peak_moment for case in successful_cases]
        elif metric_name == 'max_acceleration':
            values = [case.max_acceleration for case in successful_cases]
        
        output_ranges[metric_name] = {
            'min': min(values),
            'max': max(values),
            'range': max(values) - min(values),
            'baseline': getattr(baseline_case, metric_name)
        }
    
    return SensitivityResults(
        cases=cases,
        parameter_variations=parameter_variations,
        sensitivity_coefficients=sensitivity_coefficients,
        most_sensitive_parameters=most_sensitive,
        output_ranges=output_ranges
    )


# NOT YET USED: Intended to format sensitivity analysis results as a human-readable text report; not yet called — report generation is handled by outputs/reports.py
def generate_sensitivity_report(results: SensitivityResults) -> str:
    """
    Generate comprehensive sensitivity analysis report.
    
    Args:
        results: Complete sensitivity analysis results
        
    Returns:
        Formatted report string
    """
    report = []
    report.append("SENSITIVITY ANALYSIS REPORT")
    report.append("=" * 50)
    report.append("")
    
    # Summary
    successful_cases = [case for case in results.cases if case.results is not None]
    failed_cases = len(results.cases) - len(successful_cases)
    
    report.append(f"Total cases: {len(results.cases)}")
    report.append(f"Successful: {len(successful_cases)}")
    report.append(f"Failed: {failed_cases}")
    report.append("")
    
    # Most sensitive parameters
    report.append("MOST SENSITIVE PARAMETERS")
    report.append("-" * 30)
    report.append(f"{'Parameter':<30} {'Sensitivity':<15}")
    report.append("-" * 50)
    
    for param_path, sensitivity in results.most_sensitive_parameters[:10]:  # Top 10
        report.append(f"{param_path:<30} {sensitivity:<15.2e}")
    
    report.append("")
    
    # Output ranges
    report.append("OUTPUT RANGES")
    report.append("-" * 20)
    
    for metric_name, ranges in results.output_ranges.items():
        report.append(f"{metric_name.upper()}:")
        report.append(f"  Baseline: {ranges['baseline']:.2e}")
        report.append(f"  Range: {ranges['min']:.2e} to {ranges['max']:.2e}")
        report.append(f"  Variation: ±{ranges['range']/2:.2e} ({ranges['range']/ranges['baseline']*50:.1f}%)")
        report.append("")
    
    # Sensitivity coefficients table
    report.append("DETAILED SENSITIVITY COEFFICIENTS")
    report.append("-" * 40)
    
    for param_path, sensitivities in results.sensitivity_coefficients.items():
        report.append(f"\n{param_path}:")
        for metric, coeff in sensitivities.items():
            report.append(f"  {metric}: {coeff:.2e}")
    
    # Recommendations
    report.append("\nRECOMMENDAIIONS")
    report.append("-" * 20)
    
    if results.most_sensitive_parameters:
        top_param, top_sensitivity = results.most_sensitive_parameters[0]
        report.append(f"• Most critical parameter: {top_param}")
        report.append(f"  - Requires tight tolerance control")
        report.append(f"  - Consider robust design methods")
        
        # Check if any parameter has very high sensitivity
        high_sensitivity_threshold = 1e3  # Arbitrary threshold
        high_sensitivity_params = [p for p, s in results.most_sensitive_parameters 
                                 if s > high_sensitivity_threshold]
        
        if high_sensitivity_params:
            report.append(f"• High sensitivity detected for:")
            for param in high_sensitivity_params[:3]:
                report.append(f"  - {param}")
            report.append(f"  Consider design modifications to reduce sensitivity")
    
    return "\n".join(report)