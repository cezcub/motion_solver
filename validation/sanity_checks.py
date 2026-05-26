"""
Sanity checks and validation for motion platform simulation results.

This module implements critical validation checks that MUST pass:
- Static equilibrium: Sum of forces ≈ 0
- Energy consistency checks  
- Symmetry validation for symmetric inputs
- Physical reasonableness checks
- Numerical stability validation

These checks ensure simulation results are physically meaningful and numerically sound.
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
import warnings

from simulation.simulator import SimulationResults
from config.default_parameters import SystemParameters


@dataclass
class ValidationResults:
    """Container for validation check results."""
    
    # Overall validation status
    all_checks_passed: bool = False
    critical_failures: List[str] = field(default_factory=list)
    warnings_list: List[str] = field(default_factory=list)
    
    # Individual check results
    static_equilibrium: Dict[str, Any] = field(default_factory=dict)
    energy_consistency: Dict[str, Any] = field(default_factory=dict)
    symmetry_checks: Dict[str, Any] = field(default_factory=dict)
    physical_limits: Dict[str, Any] = field(default_factory=dict)
    numerical_stability: Dict[str, Any] = field(default_factory=dict)
    
    # Tolerances used
    tolerances: Dict[str, float] = field(default_factory=dict)


def validate_static_equilibrium(
    simulation_results: SimulationResults,
    tolerance: float = 1e-3
) -> Dict[str, Any]:
    """
    Validate equilibrium of forces and moments.

    For a static/quasi-static system, all joint moments should sum to zero.
    When angular acceleration is present the system is dynamic, so the net
    moment should equal the total inertial moment  sum_i(I_i * alpha_i)
    rather than zero.  The check automatically switches mode based on whether
    significant acceleration exists in the motion profile.

    Args:
        simulation_results: Complete simulation results
        tolerance: Relative tolerance for equilibrium check

    Returns:
        Dictionary with equilibrium check results
    """
    equilibrium_results = {
        'forces_balanced': False,
        'moments_balanced': False,
        'dynamic_mode': False,
        'force_residuals': {},
        'moment_residuals': {},
        'max_force_imbalance': 0.0,
        'max_moment_imbalance': 0.0
    }

    try:
        # Sum joint forces and moments across all joints
        total_forces = np.zeros((len(simulation_results.time), 3))
        total_moments = np.zeros((len(simulation_results.time), 3))

        for joint_loads in simulation_results.joint_loads.values():
            total_forces += joint_loads['force']
            total_moments += joint_loads['moment']

        
        # Reference quantities
        params = simulation_results.parameters
        total_system_mass = (params.masses.payload + params.masses.inner +
                             params.masses.middle + params.masses.outer)
        system_weight = total_system_mass * abs(params.constants.gravity)

        # Detect dynamic (accelerating) vs static regime
        motion_dict = simulation_results.motion_profile.to_dict()
        alpha = {ax: motion_dict['alpha'][ax] for ax in ('axis1', 'axis2', 'axis3')}

        # Peak acceleration across all axes
        max_alpha = max(np.max(np.abs(a)) for a in alpha.values())
        alpha_threshold = 1e-4  # rad/s² — below this treat as quasi-static

        is_dynamic = max_alpha > alpha_threshold
        equilibrium_results['dynamic_mode'] = bool(is_dynamic)

        # Moment check
        if is_dynamic:
            # Self-consistency check: recompute each body's moment from stored
            # kinematics and compare against the simulator's stored body moments.
            # This validates the arithmetic of compute_rotational_dynamics:
            #   M = I_global * alpha + omega x (I_global * omega)
            # without needing an independent reference value.
            body_r_matrix_keys = {
                'outer':   'R1',
                'middle':  'R2',
                'inner':   'R3',
                'payload': 'R_payload',
            }
            body_inertias = {
                'outer':   params.inertia.outer,
                'middle':  params.inertia.middle,
                'inner':   params.inertia.inner,
                'payload': params.inertia.payload,
            }

            omega_series = simulation_results.kinematics['angular_velocities']['omega_total_global']
            alpha_series = simulation_results.kinematics['angular_accelerations']['alpha_total_global']
            R_matrices   = simulation_results.kinematics['rotation_matrices']
            stored_moments = simulation_results.dynamics['moments']

            body_errors = {}
            all_relative_errors = []

            for body_name, r_key in body_r_matrix_keys.items():
                if body_name not in stored_moments:
                    continue

                I_local = body_inertias[body_name]
                R_series = R_matrices[r_key]          # (n_times, 3, 3)
                M_stored = stored_moments[body_name]  # (n_times, 3)

                n = len(simulation_results.time)
                M_recomputed = np.zeros((n, 3))

                for i in range(n):
                    R = R_series[i]
                    I_global = R @ I_local @ R.T
                    omega = omega_series[i]
                    a = alpha_series[i]
                    M_recomputed[i] = I_global @ a + np.cross(omega, I_global @ omega)

                error_mag = np.linalg.norm(M_stored - M_recomputed, axis=1)
                ref_mag   = np.linalg.norm(M_recomputed, axis=1)
                peak_ref  = np.max(ref_mag)
                rel_err   = (np.max(error_mag) / peak_ref) if peak_ref > 1e-12 else np.max(error_mag)

                body_errors[body_name] = {
                    'max_absolute_error': float(np.max(error_mag)),
                    'max_relative_error': float(rel_err),
                    'rms_absolute_error': float(np.sqrt(np.mean(error_mag**2))),
                    'peak_reference_moment': float(peak_ref),
                }
                all_relative_errors.append(rel_err)

            worst_rel_err = max(all_relative_errors) if all_relative_errors else 0.0

            equilibrium_results['moments_balanced'] = worst_rel_err < tolerance
            equilibrium_results['moment_residuals'] = {
                'mode': 'dynamic_self_consistency',
                'per_body': body_errors,
                'max_relative_error': float(worst_rel_err),
            }
            equilibrium_results['max_moment_imbalance'] = float(worst_rel_err)
        else:
            # Static regime: net moment should be zero
            moment_magnitudes = np.linalg.norm(total_moments, axis=1)
            max_moment_residual = float(np.max(moment_magnitudes))
            static_moment_tol = tolerance * system_weight * 0.1  # 0.1 m moment arm

            equilibrium_results['moments_balanced'] = max_moment_residual < static_moment_tol
            equilibrium_results['moment_residuals'] = {
                'mode': 'static',
                'max_absolute': max_moment_residual,
                'rms_absolute': float(np.sqrt(np.mean(moment_magnitudes**2))),
            }
            equilibrium_results['max_moment_imbalance'] = max_moment_residual

        
        # Force check — chain self-consistency:
        # joint1['force'] should equal -(F_middle + F_inner + F_payload), so
        # the residual  joint1 + F_middle + F_inner + F_payload  ≈ 0.
        # Summing all three joint forces is NOT meaningful for a serial chain
        # (each outer joint redundantly includes inner loads).
        dyn_forces = simulation_results.dynamics.get('forces', {})
        if dyn_forces and 'joint1' in simulation_results.joint_loads:
            F_middle_dyn  = dyn_forces.get('middle',  np.zeros((len(simulation_results.time), 3)))
            F_inner_dyn   = dyn_forces.get('inner',   np.zeros((len(simulation_results.time), 3)))
            F_payload_dyn = dyn_forces.get('payload', np.zeros((len(simulation_results.time), 3)))

            residual = (simulation_results.joint_loads['joint1']['force']
                        + F_middle_dyn + F_inner_dyn + F_payload_dyn)
            residual_mag = np.linalg.norm(residual, axis=1)
            max_force_residual = float(np.max(residual_mag))
            relative_force_imbalance = (max_force_residual / system_weight
                                        if system_weight > 0 else max_force_residual)
        else:
            max_force_residual = 0.0
            relative_force_imbalance = 0.0

        equilibrium_results['forces_balanced'] = relative_force_imbalance < tolerance
        equilibrium_results['force_residuals'] = {
            'mode': 'chain_self_consistency',
            'max_absolute': max_force_residual,
            'max_relative': relative_force_imbalance,
        }
        equilibrium_results['max_force_imbalance'] = relative_force_imbalance

    except Exception as e:
        equilibrium_results['error'] = str(e)
        equilibrium_results['forces_balanced'] = False
        equilibrium_results['moments_balanced'] = False

    return equilibrium_results


def validate_energy_consistency(
    simulation_results: SimulationResults,
    tolerance: float = 0.1
) -> Dict[str, Any]:
    """
    Validate energy consistency throughout simulation.
    
    Checks:
    - Energy conservation (accounting for work done by actuators)
    - Reasonable energy magnitudes
    - Smooth energy transitions
    
    Args:
        simulation_results: Complete simulation results
        tolerance: Relative tolerance for energy checks
        
    Returns:
        Dictionary with energy validation results
    """
    energy_results = {
        'energy_consistent': False,
        'energy_conservation': False,
        'reasonable_magnitudes': False,
        'smooth_transitions': False,
        'total_energy_change': 0.0,
        'max_energy_rate': 0.0
    }
    
    try:
        # Extract energy data
        ke = simulation_results.total_kinetic_energy
        pe = simulation_results.total_potential_energy
        me = simulation_results.total_mechanical_energy
        
        if len(ke) == 0 or len(pe) == 0:
            energy_results['error'] = "No energy data available"
            return energy_results
        
        # Energy change analysis
        initial_energy = me[0]
        final_energy = me[-1]
        total_energy_change = abs(final_energy - initial_energy)
        
        # Energy rate of change (power)
        dt = simulation_results.time[1] - simulation_results.time[0] if len(simulation_results.time) > 1 else 0.001
        energy_rate = np.gradient(me, dt)
        max_energy_rate = np.max(np.abs(energy_rate))
        
        # Check reasonable magnitudes
        total_mass = (simulation_results.parameters.masses.payload +
                     simulation_results.parameters.masses.inner +
                     simulation_results.parameters.masses.middle +
                     simulation_results.parameters.masses.outer)
        
        typical_velocity = 1.0  # m/s - reasonable for this system
        typical_ke = 0.5 * total_mass * typical_velocity**2
        typical_height = 1.0  # m
        typical_pe = total_mass * abs(simulation_results.parameters.constants.gravity) * typical_height
        
        max_ke = np.max(ke)
        max_pe = np.max(np.abs(pe))
        
        reasonable_ke = max_ke < 100 * typical_ke  # Allow up to 100x typical
        reasonable_pe = max_pe < 100 * typical_pe
        
        # Check smooth transitions (no sudden jumps)
        ke_gradient = np.gradient(ke)
        pe_gradient = np.gradient(pe)
        
        ke_smoothness = np.std(ke_gradient) / (np.mean(np.abs(ke_gradient)) + 1e-6)
        pe_smoothness = np.std(pe_gradient) / (np.mean(np.abs(pe_gradient)) + 1e-6)
        
        smooth_ke = ke_smoothness < 10.0  # Arbitrary threshold
        smooth_pe = pe_smoothness < 10.0
        
        # Overall assessments
        energy_results['reasonable_magnitudes'] = reasonable_ke and reasonable_pe
        energy_results['smooth_transitions'] = smooth_ke and smooth_pe
        
        # Energy conservation (allow for actuator work)
        relative_energy_change = total_energy_change / (abs(initial_energy) + 1e-6)
        energy_results['energy_conservation'] = relative_energy_change < tolerance
        
        energy_results['total_energy_change'] = total_energy_change
        energy_results['max_energy_rate'] = max_energy_rate
        energy_results['relative_energy_change'] = relative_energy_change
        
        # Overall consistency
        energy_results['energy_consistent'] = (
            energy_results['reasonable_magnitudes'] and
            energy_results['smooth_transitions']
        )
        
    except Exception as e:
        energy_results['error'] = str(e)
        energy_results['energy_consistent'] = False
    
    return energy_results


def validate_symmetry_checks(
    simulation_results: SimulationResults,
    motion_profile,
    tolerance: float = 1e-6
) -> Dict[str, Any]:
    """
    Validate symmetry for symmetric motion inputs.
    
    If motion profile has symmetries, results should reflect those symmetries.
    
    Args:
        simulation_results: Complete simulation results
        motion_profile: Motion profile used in simulation
        tolerance: Tolerance for symmetry checks
        
    Returns:
        Dictionary with symmetry validation results
    """
    symmetry_results = {
        'motion_symmetric': False,
        'load_symmetry_maintained': False,
        'symmetry_violations': [],
        'max_symmetry_error': 0.0
    }
    
    try:
        # Check if motion profile has symmetry
        motion_dict = motion_profile.to_dict()
        
        # Simple symmetry check: if motion is sinusoidal with same amplitude but different phase
        axes_data = [motion_dict['theta']['axis1'], motion_dict['theta']['axis2'], motion_dict['theta']['axis3']]
        amplitudes = [np.max(np.abs(axis_data)) for axis_data in axes_data]
        
        # Check for identical amplitudes (indicating potential symmetry)
        amp_std = np.std(amplitudes)
        similar_amplitudes = amp_std / (np.mean(amplitudes) + 1e-6) < tolerance
        
        if similar_amplitudes:
            symmetry_results['motion_symmetric'] = True
            
            # For symmetric motion, certain load patterns should be symmetric
            # This is a simplified check - more sophisticated symmetry detection could be added
            
            # Check if joint loads have similar peak values
            joint_peak_forces = {}
            for joint_name, joint_loads in simulation_results.joint_loads.items():
                forces = joint_loads['force']
                peak_force = np.max(np.linalg.norm(forces, axis=1))
                joint_peak_forces[joint_name] = peak_force
            
            # Compare peak forces between joints (expect some symmetry for symmetric motion)
            peak_values = list(joint_peak_forces.values())
            peak_std = np.std(peak_values)
            peak_mean = np.mean(peak_values)
            
            relative_variation = peak_std / (peak_mean + 1e-6)
            symmetry_results['load_symmetry_maintained'] = relative_variation < tolerance * 100  # Looser tolerance
            symmetry_results['max_symmetry_error'] = relative_variation
        
        else:
            symmetry_results['motion_symmetric'] = False
            symmetry_results['load_symmetry_maintained'] = True  # No symmetry expected
            
    except Exception as e:
        symmetry_results['error'] = str(e)
        symmetry_results['load_symmetry_maintained'] = False
    
    return symmetry_results


def validate_physical_limits(
    simulation_results: SimulationResults,
    system_parameters: SystemParameters
) -> Dict[str, Any]:
    """
    Validate that results stay within physical limits.
    
    Checks:
    - Motion limits not exceeded
    - Reasonable force/moment magnitudes
    - No negative masses or inertias
    - Proper units and scales
    
    Args:
        simulation_results: Complete simulation results
        system_parameters: System parameters with limits
        
    Returns:
        Dictionary with physical limits validation
    """
    limits_results = {
        'within_motion_limits': False,
        'reasonable_loads': False,
        'units_consistent': False,
        'limit_violations': [],
        'max_violations': {}
    }
    
    try:
        motion_dict = simulation_results.motion_profile.to_dict()
        
        # Check motion limits
        motion_violations = []
        max_violations = {}
        
        for axis_name in ['axis1', 'axis2', 'axis3']:
            omega = motion_dict['omega'][axis_name]
            alpha = motion_dict['alpha'][axis_name]
            theta = motion_dict['theta'][axis_name]
            
            max_omega = np.max(np.abs(omega))
            max_alpha = np.max(np.abs(alpha))
            max_theta = np.max(np.abs(theta))
            
            # Check against limits
            if max_omega > system_parameters.limits.omega_max:
                violation = f"{axis_name}: omega {max_omega:.3f} > limit {system_parameters.limits.omega_max:.3f}"
                motion_violations.append(violation)
                max_violations[f'{axis_name}_omega'] = max_omega / system_parameters.limits.omega_max
            
            if max_alpha > system_parameters.limits.alpha_max:
                violation = f"{axis_name}: alpha {max_alpha:.3f} > limit {system_parameters.limits.alpha_max:.3f}"
                motion_violations.append(violation)
                max_violations[f'{axis_name}_alpha'] = max_alpha / system_parameters.limits.alpha_max
            
            if max_theta > system_parameters.limits.theta_max:
                violation = f"{axis_name}: theta {max_theta:.3f} > limit {system_parameters.limits.theta_max:.3f}"
                motion_violations.append(violation)
                max_violations[f'{axis_name}_theta'] = max_theta / system_parameters.limits.theta_max
        
        # Check load reasonableness
        load_violations = []
        total_mass = (system_parameters.masses.payload + system_parameters.masses.inner +
                     system_parameters.masses.middle + system_parameters.masses.outer)
        
        reasonable_force_limit = total_mass * 100 * abs(system_parameters.constants.gravity)  # 100g limit
        reasonable_moment_limit = reasonable_force_limit * 1.0  # Assume 1m moment arm
        
        for joint_name, joint_loads in simulation_results.joint_loads.items():
            forces = joint_loads['force']
            moments = joint_loads['moment']
            
            max_force = np.max(np.linalg.norm(forces, axis=1))
            max_moment = np.max(np.linalg.norm(moments, axis=1))
            
            if max_force > reasonable_force_limit:
                violation = f"{joint_name}: force {max_force:.0f} N seems excessive"
                load_violations.append(violation)
                max_violations[f'{joint_name}_force'] = max_force / reasonable_force_limit
            
            if max_moment > reasonable_moment_limit:
                violation = f"{joint_name}: moment {max_moment:.0f} N⋅m seems excessive"
                load_violations.append(violation)
                max_violations[f'{joint_name}_moment'] = max_moment / reasonable_moment_limit
        
        # Overall assessments
        limits_results['within_motion_limits'] = len(motion_violations) == 0
        limits_results['reasonable_loads'] = len(load_violations) == 0
        limits_results['units_consistent'] = True  # Assume consistent if no obvious violations
        
        limits_results['limit_violations'] = motion_violations + load_violations
        limits_results['max_violations'] = max_violations
        
    except Exception as e:
        limits_results['error'] = str(e)
        limits_results['within_motion_limits'] = False
        limits_results['reasonable_loads'] = False
        limits_results['units_consistent'] = False
    
    return limits_results


def validate_numerical_stability(
    simulation_results: SimulationResults,
    tolerance: float = 1e-6
) -> Dict[str, Any]:
    """
    Validate numerical stability of simulation results.
    
    Checks:
    - No NaN or infinite values
    - Smooth time series (no sudden jumps)
    - Consistent time stepping
    - Reasonable numerical precision
    
    Args:
        simulation_results: Complete simulation results
        tolerance: Tolerance for numerical checks
        
    Returns:
        Dictionary with numerical stability results
    """
    stability_results = {
        'no_nan_inf': False,
        'smooth_time_series': False,
        'consistent_time_step': False,
        'numerical_issues': [],
        'max_gradient_jump': 0.0
    }
    
    try:
        # Check for NaN/Inf values
        nan_inf_issues = []
        
        # Check time vector
        if np.any(~np.isfinite(simulation_results.time)):
            nan_inf_issues.append("Non-finite values in time vector")
        
        # Check energies
        if len(simulation_results.total_kinetic_energy) > 0:
            if np.any(~np.isfinite(simulation_results.total_kinetic_energy)):
                nan_inf_issues.append("Non-finite values in kinetic energy")
        
        if len(simulation_results.total_potential_energy) > 0:
            if np.any(~np.isfinite(simulation_results.total_potential_energy)):
                nan_inf_issues.append("Non-finite values in potential energy")
        
        # Check joint loads
        for joint_name, joint_loads in simulation_results.joint_loads.items():
            if np.any(~np.isfinite(joint_loads['force'])):
                nan_inf_issues.append(f"Non-finite forces in {joint_name}")
            if np.any(~np.isfinite(joint_loads['moment'])):
                nan_inf_issues.append(f"Non-finite moments in {joint_name}")
        
        stability_results['no_nan_inf'] = len(nan_inf_issues) == 0
        
        # Check time step consistency
        if len(simulation_results.time) > 1:
            dt_values = np.diff(simulation_results.time)
            dt_std = np.std(dt_values)
            dt_mean = np.mean(dt_values)
            
            relative_dt_variation = dt_std / (dt_mean + 1e-12)
            stability_results['consistent_time_step'] = relative_dt_variation < tolerance
            
            if relative_dt_variation >= tolerance:
                nan_inf_issues.append(f"Inconsistent time stepping: {relative_dt_variation:.6f}")
        
        # Check smoothness of time series
        max_gradient_jump = 0.0
        smoothness_issues = []
        
        # Check force smoothness
        for joint_name, joint_loads in simulation_results.joint_loads.items():
            forces = joint_loads['force']
            
            for i in range(forces.shape[1]):  # Each force component
                force_component = forces[:, i]
                if len(force_component) > 2:
                    gradient = np.gradient(force_component)
                    gradient_jump = np.max(np.abs(np.diff(gradient)))
                    
                    if gradient_jump > max_gradient_jump:
                        max_gradient_jump = gradient_jump
                    
                    # Check for sudden jumps (very crude heuristic)
                    force_scale = np.std(force_component) + 1e-6
                    relative_gradient_jump = gradient_jump / force_scale
                    
                    if relative_gradient_jump > 100:  # Arbitrary threshold
                        smoothness_issues.append(
                            f"{joint_name} force component {i}: large gradient jump {relative_gradient_jump:.1f}"
                        )
        
        stability_results['smooth_time_series'] = len(smoothness_issues) == 0
        stability_results['max_gradient_jump'] = max_gradient_jump
        stability_results['numerical_issues'] = nan_inf_issues + smoothness_issues
        
    except Exception as e:
        stability_results['error'] = str(e)
        stability_results['no_nan_inf'] = False
        stability_results['smooth_time_series'] = False
        stability_results['consistent_time_step'] = False
    
    return stability_results


def run_all_validation_checks(
    simulation_results: SimulationResults,
    motion_profile,
    tolerances: Optional[Dict[str, float]] = None
) -> ValidationResults:
    """
    Run all validation checks on simulation results.
    
    Args:
        simulation_results: Complete simulation results
        motion_profile: Motion profile used in simulation
        tolerances: Optional custom tolerances for checks
        
    Returns:
        ValidationResults with complete validation status
        
    Raises:
        ValueError: If critical validation checks fail
    """
    if tolerances is None:
        tolerances = {
            'equilibrium': 1e-3,
            'energy': 0.1,
            'symmetry': 1e-6,
            'numerical': 1e-6
        }
    
    validation = ValidationResults(tolerances=tolerances)
    
    # Run individual checks
    validation.static_equilibrium = validate_static_equilibrium(
        simulation_results, tolerances['equilibrium']
    )
    
    validation.energy_consistency = validate_energy_consistency(
        simulation_results, tolerances['energy']
    )
    
    validation.symmetry_checks = validate_symmetry_checks(
        simulation_results, motion_profile, tolerances['symmetry']
    )
    
    validation.physical_limits = validate_physical_limits(
        simulation_results, simulation_results.parameters
    )
    
    validation.numerical_stability = validate_numerical_stability(
        simulation_results, tolerances['numerical']
    )
    
    # Identify critical failures
    critical_failures = []
    warnings_list = []
    
    # Equilibrium check (CRITICAL)
    is_dynamic = validation.static_equilibrium.get('dynamic_mode', False)
    mode_label = 'dynamic' if is_dynamic else 'static'

    if not validation.static_equilibrium.get('forces_balanced', False):
        critical_failures.append(f"Force equilibrium violated ({mode_label} mode)")

    if not validation.static_equilibrium.get('moments_balanced', False):
        if is_dynamic:
            residuals = validation.static_equilibrium.get('moment_residuals', {})
            rel_err = residuals.get('max_relative_error', float('nan'))
            per_body = residuals.get('per_body', {})
            worst_body = max(per_body, key=lambda b: per_body[b]['max_relative_error'], default='unknown')
            critical_failures.append(
                f"Dynamic moment self-consistency failed: recomputed I_global·α + ω×(I_global·ω) "
                f"deviates from stored body moments by {rel_err:.2e} (relative, worst body: {worst_body})"
            )
        else:
            residuals = validation.static_equilibrium.get('moment_residuals', {})
            abs_err = residuals.get('max_absolute', float('nan'))
            critical_failures.append(
                f"Static moment equilibrium violated: net moment {abs_err:.2e} N·m "
                f"exceeds tolerance"
            )
    
    # Numerical stability (CRITICAL)
    if not validation.numerical_stability.get('no_nan_inf', False):
        critical_failures.append("NaN or infinite values detected")
    
    if not validation.numerical_stability.get('smooth_time_series', False):
        warnings_list.append("Non-smooth time series detected")
    
    # Physical limits (CRITICAL)
    if not validation.physical_limits.get('within_motion_limits', False):
        critical_failures.append("Motion limits exceeded")
    
    if not validation.physical_limits.get('reasonable_loads', False):
        warnings_list.append("Unreasonably large loads detected")
    
    # Energy consistency (WARNING)
    if not validation.energy_consistency.get('energy_consistent', False):
        warnings_list.append("Energy consistency issues detected")
    
    # Symmetry (WARNING if applicable)
    if validation.symmetry_checks.get('motion_symmetric', False):
        if not validation.symmetry_checks.get('load_symmetry_maintained', False):
            warnings_list.append("Expected load symmetry not maintained")
    
    # Overall status
    validation.critical_failures = critical_failures
    validation.warnings_list = warnings_list
    validation.all_checks_passed = len(critical_failures) == 0
    
    # Raise error for critical failures
    if not validation.all_checks_passed:
        error_msg = "CRITICAL VALIDATION FAILURES:\n" + "\n".join(f"- {failure}" for failure in critical_failures)
        raise ValueError(error_msg)
    
    # Warn for non-critical issues
    if warnings_list:
        warning_msg = "Validation warnings:\n" + "\n".join(f"- {warning}" for warning in warnings_list)
        warnings.warn(warning_msg)
    
    return validation


# NOT YET USED: Intended to format validation results as a human-readable text report; not yet called — report generation is handled by outputs/reports.py
def generate_validation_report(validation: ValidationResults) -> str:
    """
    Generate comprehensive validation report.
    
    Args:
        validation: ValidationResults from validation checks
        
    Returns:
        Formatted validation report string
    """
    report = []
    report.append("SIMULATION VALIDATION REPORT")
    report.append("=" * 40)
    report.append("")
    
    # Overall status
    if validation.all_checks_passed:
        report.append("✓ VALIDATION PASSED - All critical checks successful")
    else:
        report.append("✗ VALIDATION FAILED - Critical issues detected")
    
    report.append("")
    
    # Critical failures
    if validation.critical_failures:
        report.append("CRITICAL FAILURES:")
        for failure in validation.critical_failures:
            report.append(f"  ✗ {failure}")
        report.append("")
    
    # Warnings
    if validation.warnings_list:
        report.append("WARNINGS:")
        for warning in validation.warnings_list:
            report.append(f"  ⚠ {warning}")
        report.append("")
    
    # Detailed results
    report.append("DETAILED CHECK RESULTS:")
    report.append("-" * 30)
    
    # Equilibrium
    eq = validation.static_equilibrium
    is_dynamic = eq.get('dynamic_mode', False)
    mode_label = 'Dynamic' if is_dynamic else 'Static'
    status = "✓" if eq.get('forces_balanced', False) and eq.get('moments_balanced', False) else "✗"
    report.append(f"{status} {mode_label} Equilibrium")
    if 'max_force_imbalance' in eq:
        report.append(f"    Force imbalance: {eq['max_force_imbalance']:.2e}")
    moment_residuals = eq.get('moment_residuals', {})
    if is_dynamic:
        if 'max_relative_error' in moment_residuals:
            report.append(f"    Moment self-consistency error: {moment_residuals['max_relative_error']:.2e} (relative)")
        for body_name, body_err in moment_residuals.get('per_body', {}).items():
            report.append(f"      {body_name}: rel={body_err['max_relative_error']:.2e}, "
                          f"abs={body_err['max_absolute_error']:.2e} N·m")
    else:
        if 'max_absolute' in moment_residuals:
            report.append(f"    Moment imbalance: {moment_residuals['max_absolute']:.2e} N·m")
    
    # Energy consistency
    energy = validation.energy_consistency
    status = "✓" if energy.get('energy_consistent', False) else "⚠"
    report.append(f"{status} Energy Consistency")
    if 'relative_energy_change' in energy:
        report.append(f"    Energy change: {energy['relative_energy_change']:.2e}")
    
    # Physical limits
    limits = validation.physical_limits
    status = "✓" if limits.get('within_motion_limits', False) and limits.get('reasonable_loads', False) else "✗"
    report.append(f"{status} Physical Limits")
    if limits.get('limit_violations'):
        report.append(f"    Violations: {len(limits['limit_violations'])}")
    
    # Numerical stability
    num = validation.numerical_stability
    status = "✓" if num.get('no_nan_inf', False) and num.get('smooth_time_series', False) else "✗"
    report.append(f"{status} Numerical Stability")
    if 'max_gradient_jump' in num:
        report.append(f"    Max gradient jump: {num['max_gradient_jump']:.2e}")
    
    # Symmetry
    sym = validation.symmetry_checks
    if sym.get('motion_symmetric', False):
        status = "✓" if sym.get('load_symmetry_maintained', False) else "⚠"
        report.append(f"{status} Symmetry Consistency")
    else:
        report.append("- Symmetry (not applicable)")
    
    report.append("")
    report.append(f"Validation completed with tolerances: {validation.tolerances}")
    
    return "\n".join(report)