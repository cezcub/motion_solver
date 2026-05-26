"""
Main execution pipeline for the motion platform simulation.

This module provides the complete automated pipeline:
1. Load parameters
2. Load motion profile
3. Run simulation
4. Run postprocessing
5. Run validation
6. Run sensitivity analysis (optional)
7. Generate outputs (plots and reports)

The pipeline is fully automated and re-runnable with no manual intervention.
"""

import os
import sys
import argparse
import time
import warnings
from typing import Optional, Dict, Any, List
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Core imports
from config.default_parameters import SystemParameters, get_default_parameters, validate_parameters
from inputs.motion_profiles import MotionProfile, get_default_motion_profile, create_combined_motion_profile
from simulation.simulator import Simulator, SimulationResults

# Postprocessing imports
from postprocessing.loads import process_simulation_loads
from postprocessing.bearings import compute_bearing_loads
from postprocessing.drive import compute_drive_torques
from postprocessing.daf import compute_system_daf, compute_static_reference_loads

# Analysis imports
from validation.sanity_checks import run_all_validation_checks
from analysis.sensitivity import run_sensitivity_analysis, create_standard_parameter_variations

# Output imports
from outputs.plots import generate_all_plots
from outputs.reports import generate_comprehensive_report, save_report_to_file


def setup_output_directories(base_output_dir: str = "./results") -> Dict[str, str]:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_output_dir, f"run_{timestamp}")
    
    directories = {
        'base': run_dir,
        'plots': os.path.join(run_dir, "plots"),
        'reports': os.path.join(run_dir, "reports"),
        'data': os.path.join(run_dir, "data"),
        'sensitivity': os.path.join(run_dir, "sensitivity")
    }
    
    for dir_path in directories.values():
        os.makedirs(dir_path, exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    return directories


def load_system_parameters(config_file: Optional[str] = None) -> SystemParameters:
    if config_file is not None:
        # TODO: Implement parameter loading from file
        warnings.warn("Parameter loading from file not yet implemented. Using defaults.")
    
    print("Loading default system parameters...")
    parameters = get_default_parameters()
    
    # Validate parameters
    try:
        validate_parameters(parameters)
        print("System parameters validated successfully")
        return parameters
        
    except Exception as e:
        print(f"Parameter validation failed: {str(e)}")
        raise


def create_motion_profile(
    motion_type: str = "sinusoidal",
    duration: float = 10.0,
    frequency: float = 0.1,
    amplitude_degrees: float = 30.0) -> MotionProfile:
    """
    Create motion profile for simulation.
    
    Args:
        motion_type: Type of motion profile
        duration: Simulation duration [s]
        frequency: Motion frequency [Hz]
        amplitude_degrees: Motion amplitude [degrees]
        
    Returns:
        MotionProfile object
    """
    print(f"Creating {motion_type} motion profile...")
    print(f"  Duration: {duration} s")
    print(f"  Frequency: {frequency} Hz")
    print(f"  Amplitude: {amplitude_degrees}°")
    
    if motion_type.lower() == "sinusoidal":
        import numpy as np
        time_vector = np.arange(0, duration + 0.001, 0.001)
        amplitude_rad = np.deg2rad(amplitude_degrees)
        motion_profile = create_combined_motion_profile(
            time_vector=time_vector,
            axis1_params={'type': 'sinusoidal', 'amplitude': amplitude_rad, 'frequency': frequency, 'phase': 0.0},
            axis2_params={'type': 'sinusoidal', 'amplitude': amplitude_rad, 'frequency': frequency, 'phase': np.pi / 4},
            axis3_params={'type': 'sinusoidal', 'amplitude': amplitude_rad, 'frequency': frequency, 'phase': np.pi / 2},
        )
    else:
        raise ValueError(f"Motion type '{motion_type}' not supported")
    
    print(f"Motion profile created with {len(motion_profile.time)} time points")
    return motion_profile


def run_main_simulation(
    parameters: SystemParameters,
    motion_profile: MotionProfile) -> SimulationResults:
    """
    Run the main dynamics simulation.
    
    Args:
        parameters: System parameters
        motion_profile: Motion profile to execute
        
    Returns:
        Complete simulation results
    """
    print("Starting main simulation...")
    start_time = time.time()
    
    # Create and run simulator
    simulator = Simulator(parameters)
    results = simulator.run_simulation(motion_profile, verbose=True)
    
    end_time = time.time()
    simulation_time = end_time - start_time
    
    print(f"Simulation completed in {simulation_time:.2f} seconds")
    print(f"Simulated {results.time[-1]:.2f} seconds of motion")
    print(f"Performance ratio: {results.time[-1]/simulation_time:.1f}x real-time")
    
    return results


def run_postprocessing_analysis(
    simulation_results: SimulationResults,
    parameters: SystemParameters) -> Dict[str, Any]:
    """
    Run complete postprocessing analysis.
    
    Args:
        simulation_results: Raw simulation results
        parameters: System parameters
        
    Returns:
        Dictionary with all postprocessing results
    """
    print("Running postprocessing analysis...")
    
    results = {}
    
    # Load analysis
    print("  - Load analysis")
    load_components = process_simulation_loads(simulation_results)
    results['loads'] = load_components
    
    # DAF analysis
    print("  - Dynamic Amplification Factor (DAF) analysis")
    static_reference = compute_static_reference_loads(simulation_results)
    daf_results = compute_system_daf(simulation_results, static_reference)
    results['daf'] = daf_results
    
    # Bearing analysis
    print("  - Bearing load analysis")
    bearing_results = {}
    motion_dict = simulation_results.motion_profile.to_dict()
    # Per-joint axis angular velocity for bearing L10 life calculation
    joint_omega_map = {
        'joint1': np.abs(motion_dict['omega']['axis1']),
        'joint2': np.abs(motion_dict['omega']['axis2']),
        'joint3': np.abs(motion_dict['omega']['axis3']),
    }
    for joint_name, load_comp in load_components.items():
        bearing_results[joint_name] = compute_bearing_loads(
            load_comp['components'],
            angular_velocity_rad_s=joint_omega_map.get(joint_name)
        )
    results['bearings'] = bearing_results
    
    # Drive system analysis
    print("  - Drive system analysis")
    drive_results = compute_drive_torques(
        simulation_results,
        axis_inertias={'axis1': 1.0, 'axis2': 1.0, 'axis3': 1.0}
    )
    results['drives'] = drive_results
    
    print("Postprocessing analysis completed")
    return results


def run_validation_checks(
    simulation_results: SimulationResults,
    parameters: SystemParameters,
    motion_profile: MotionProfile):
    """
    Run validation checks on simulation results.
    
    Args:
        simulation_results: Simulation results to validate
        parameters: System parameters
        motion_profile: Motion profile used
        
    Returns:
        ValidationResults object
    """
    print("Running validation checks...")
    
    validation_results = run_all_validation_checks(
        simulation_results, motion_profile
    )
    
    if validation_results.all_checks_passed:
        print("✓ All validation checks passed")
    else:
        print("✗ Validation failures detected:")
        for failed_check in validation_results.critical_failures:
            print(f"    - {failed_check}")

    eq = validation_results.static_equilibrium
    force_err = eq.get('max_force_imbalance', float('nan'))
    moment_err = eq.get('max_moment_imbalance', float('nan'))
    print(f"Force equilibrium error: {force_err:.2e}")
    print(f"Moment equilibrium error: {moment_err:.2e}")
    energy_err = validation_results.energy_consistency.get('relative_energy_change', float('nan'))
    print(f"Energy conservation error: {energy_err:.2e}")
    
    return validation_results


def run_sensitivity_study(
    parameters: SystemParameters,
    motion_profile: MotionProfile,
    enable_sensitivity: bool = True,
    max_workers: int = 2):
    """
    Run optional sensitivity analysis.
    
    Args:
        parameters: Base system parameters
        motion_profile: Base motion profile
        enable_sensitivity: Whether to run sensitivity analysis
        max_workers: Number of parallel workers
        
    Returns:
        SensitivityResults object or None
    """
    if not enable_sensitivity:
        print("Sensitivity analysis disabled")
        return None
    
    print("Running sensitivity analysis...")
    print("  This may take several minutes...")
    
    start_time = time.time()
    
    # Create parameter variations
    parameter_variations = create_standard_parameter_variations(parameters)
    print(f"  Analyzing {len(parameter_variations)} parameter variations")
    
    # Run sensitivity analysis
    sensitivity_results = run_sensitivity_analysis(
        base_parameters=parameters,
        base_motion_profile=motion_profile,
        parameter_variations=parameter_variations,
        max_workers=max_workers,
        one_at_a_time=True
    )
    
    end_time = time.time()
    print(f"Sensitivity analysis completed in {end_time - start_time:.1f} seconds")
    
    # Print key results
    if sensitivity_results.most_sensitive_parameters:
        print("Most sensitive parameters:")
        for i, (param, sensitivity) in enumerate(sensitivity_results.most_sensitive_parameters[:3]):
            print(f"  {i+1}. {param}: {sensitivity:.2e}")
    
    return sensitivity_results


def generate_outputs(
    simulation_results: SimulationResults,
    parameters: SystemParameters,
    postprocessing_results: Dict[str, Any],
    validation_results,
    sensitivity_results,
    output_dirs: Dict[str, str],
    generate_plots: bool = True) -> None:
    """
    Generate all output files (plots and reports).
    
    Args:
        simulation_results: Simulation results
        parameters: System parameters
        postprocessing_results: Postprocessing analysis results
        validation_results: Validation results
        sensitivity_results: Sensitivity analysis results
        output_dirs: Output directory paths
        generate_plots: Whether to generate plots
    """
    print("Generating outputs...")
    
    # Generate comprehensive report
    print("  - Generating comprehensive report")
    report = generate_comprehensive_report(
        simulation_results=simulation_results,
        system_parameters=parameters,
        load_components=postprocessing_results['loads'],
        daf_results=postprocessing_results['daf'],
        bearing_results=postprocessing_results['bearings'],
        drive_results=postprocessing_results['drives'],
        validation_results=validation_results,
        sensitivity_results=sensitivity_results,
        processed_loads=postprocessing_results['loads']
    )
    
    # Save report files
    report_base_path = os.path.join(output_dirs['reports'], 'analysis_report')
    
    save_report_to_file(report, f"{report_base_path}.json", format="json")
    save_report_to_file(report, f"{report_base_path}.txt", format="txt")
    
    print(f"  - Reports saved to: {output_dirs['reports']}")
    
    # Generate plots
    if generate_plots:
        try:
            print("  - Generating plots")
            generate_all_plots(simulation_results, output_dirs['plots'])
            print(f"  - Plots saved to: {output_dirs['plots']}")
            
        except ImportError:
            print("  - Matplotlib not available. Skipping plot generation.")
            print("  - Install matplotlib to enable plots: pip install matplotlib")
        
        except Exception as e:
            print(f"  - Plot generation failed: {str(e)}")
            print("  - Continuing without plots...")
    
    # Save raw data (optional)
    print("  - Saving raw simulation data")
    import pickle
    
    data_file = os.path.join(output_dirs['data'], 'simulation_results.pkl')
    with open(data_file, 'wb') as f:
        pickle.dump(simulation_results, f)
    
    print(f"  - Raw data saved to: {data_file}")


def main(
    config_file: Optional[str] = None,
    motion_type: str = "sinusoidal",
    duration: float = 10.0,
    frequency: float = 0.1,
    amplitude_degrees: float = 30.0,
    output_dir: str = "./results",
    enable_sensitivity: bool = True,
    enable_plots: bool = True,
    max_workers: int = 2) -> str:
    """
    Main execution pipeline for motion platform analysis.
    
    Args:
        config_file: Optional configuration file path
        motion_type: Type of motion profile
        duration: Simulation duration [s]
        frequency: Motion frequency [Hz]
        amplitude_degrees: Motion amplitude [degrees]
        output_dir: Base output directory
        enable_sensitivity: Whether to run sensitivity analysis
        enable_plots: Whether to generate plots
        max_workers: Number of parallel workers for sensitivity analysis
        
    Returns:
        Path to results directory
    """
    print("MOTION PLATFORM SIMULATION PIPELINE")
    print("=" * 50)
    print()
    
    try:
        # Setup output directories
        output_dirs = setup_output_directories(output_dir)
        print()
        
        # Step 1: Load parameters
        print("STEP 1: Loading system parameters")
        print("-" * 30)
        parameters = load_system_parameters(config_file)
        print()
        
        # Step 2: Create motion profile
        print("STEP 2: Creating motion profile")
        print("-" * 30)
        motion_profile = create_motion_profile(
            motion_type, duration, frequency, amplitude_degrees
        )
        print()
        
        # Step 3: Run simulation
        print("STEP 3: Running dynamics simulation")
        print("-" * 30)
        simulation_results = run_main_simulation(parameters, motion_profile)
        print()
        
        # Step 4: Postprocessing
        print("STEP 4: Running postprocessing analysis")
        print("-" * 30)
        postprocessing_results = run_postprocessing_analysis(
            simulation_results, parameters
        )
        print()
        
        # Step 5: Validation
        print("STEP 5: Running validation checks")
        print("-" * 30)
        validation_results = run_validation_checks(
            simulation_results, parameters, motion_profile
        )
        print()
        
        # Step 6: Sensitivity analysis (optional)
        print("STEP 6: Running sensitivity analysis")
        print("-" * 30)
        sensitivity_results = run_sensitivity_study(
            parameters, motion_profile, enable_sensitivity, max_workers
        )
        print()
        
        # Step 7: Generate outputs
        print("STEP 7: Generating outputs")
        print("-" * 30)
        generate_outputs(
            simulation_results, parameters, postprocessing_results,
            validation_results, sensitivity_results, output_dirs, enable_plots
        )
        print()
        
        # Summary
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 50)
        print(f"Results available in: {output_dirs['base']}")
        print()
        
        # Print key results
        print("KEY RESULTS SUMMARY:")
        print(f"  Max system force:  {max([max(np.linalg.norm(loads['force'], axis=1)) for loads in simulation_results.joint_loads.values()]):.0f} N")
        print(f"  Max system moment: {max([max(np.linalg.norm(loads['moment'], axis=1)) for loads in simulation_results.joint_loads.values()]):.0f} N⋅m")
        print(f"  Validation status: {'PASSED' if validation_results.all_checks_passed else 'FAILED'}")
        
        if sensitivity_results and sensitivity_results.most_sensitive_parameters:
            most_sensitive = sensitivity_results.most_sensitive_parameters[0][0]
            print(f"  Most sensitive parameter: {most_sensitive}")
        
        return output_dirs['base']
        
    except Exception as e:
        print(f"\nPIPELINE FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


def create_argument_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Motion Platform Simulation Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Input parameters
    parser.add_argument(
        '--config', type=str, default=None,
        help='Configuration file path (not implemented yet)'
    )
    
    # Motion profile parameters
    parser.add_argument(
        '--motion-type', type=str, default='sinusoidal',
        choices=['sinusoidal'], help='Motion profile type'
    )
    parser.add_argument(
        '--duration', type=float, default=10.0,
        help='Simulation duration [s]'
    )
    parser.add_argument(
        '--frequency', type=float, default=0.1,
        help='Motion frequency [Hz]'
    )
    parser.add_argument(
        '--amplitude', type=float, default=30.0,
        help='Motion amplitude [degrees]'
    )
    
    # Output parameters
    parser.add_argument(
        '--output-dir', type=str, default='./results',
        help='Base output directory'
    )
    
    # Analysis options
    parser.add_argument(
        '--no-sensitivity', action='store_true',
        help='Disable sensitivity analysis'
    )
    parser.add_argument(
        '--no-plots', action='store_true',
        help='Disable plot generation'
    )
    parser.add_argument(
        '--max-workers', type=int, default=2,
        help='Number of parallel workers for sensitivity analysis'
    )
    
    return parser


if __name__ == "__main__":
    # Parse command line arguments
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Import numpy here to avoid import issues in function definitions
    import numpy as np
    
    # Run main pipeline
    try:
        results_dir = main(
            config_file=args.config,
            motion_type=args.motion_type,
            duration=args.duration,
            frequency=args.frequency,
            amplitude_degrees=args.amplitude,
            output_dir=args.output_dir,
            enable_sensitivity=not args.no_sensitivity,
            enable_plots=not args.no_plots,
            max_workers=args.max_workers
        )
        
        print(f"\nResults saved to: {results_dir}")
        sys.exit(0)
        
    except KeyboardInterrupt:
        print("\nPipeline interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        print(f"\nPipeline failed: {str(e)}")
        sys.exit(1)