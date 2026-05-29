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
from config.parameters import SystemParameters, get_default_parameters, validate_parameters
from inputs.motion_profiles import (
    MotionProfile,
    MotionSchedule,
    AxisSchedule,
    MotionSegment,
    get_default_motion_profile,
    create_combined_motion_profile,
    build_motion_profile,
)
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
from outputs.plots import generate_all_plots, generate_all_plots_interactive, export_simulation_csv
from outputs.reports import generate_comprehensive_report, save_report_to_file


def _compute_from_point_masses(point_masses: list):
    """
    Reduce a list of point masses to an equivalent rigid body.

    Each entry must have ``mass`` (kg) and ``position`` ([x, y, z] m).

    Returns
    -------
    m_total : float
    r_cg    : np.ndarray  shape (3,)
    I       : np.ndarray  shape (3, 3)  inertia tensor about the CoG
    """
    ms = [float(p['mass']) for p in point_masses]
    rs = [np.array(p['position'], dtype=float) for p in point_masses]

    m_total = sum(ms)
    r_cg    = sum(m * r for m, r in zip(ms, rs)) / m_total

    I = np.zeros((3, 3))
    for m, r in zip(ms, rs):
        rp = r - r_cg
        I += m * (np.dot(rp, rp) * np.eye(3) - np.outer(rp, rp))

    return m_total, r_cg, I


def _parse_toml_mission(data: dict):
    """Convert a parsed TOML dict into (SystemParameters, MotionSchedule)."""
    from config.parameters import (
        SystemParameters, MassProperties, CenterOfGravity, MomentOfInertia,
        AxisOffsets, MotionLimits, PhysicalConstants, SimulationSettings,
    )
    from inputs.motion_profiles import AxisSchedule, MotionSchedule, MotionSegment

    def arr(v):
        return np.array(v, dtype=float)

    def parse_inertia(v):
        a = arr(v)
        return np.diag(a) if a.ndim == 1 else a.reshape(3, 3)

    def resolve_body(name, fallback_mass, fallback_cg, fallback_inertia):
        """Return (mass, cg_array, inertia_3x3) for a body.
        Point masses take priority; falls back to mass/cg/inertia in [body]."""
        body = data.get(name, {})
        pm_list = body.get('point_masses')
        if pm_list:
            m, r_cg, I = _compute_from_point_masses(pm_list)
            return m, r_cg, I
        return (
            float(body.get('mass', fallback_mass)),
            arr(body.get('cg',   fallback_cg)),
            parse_inertia(body.get('inertia', fallback_inertia)),
        )

    ao  = data.get('axis_offsets', {})
    lim = data.get('limits', {})
    sim = data.get('simulation', {})
    ini = data.get('initial', {})

    dt = float(sim.get('dt', 0.001))

    pm, pc, pi = resolve_body('payload', 800.0, [0.0, 0.0,  0.4 ], [300.0, 300.0, 150.0])
    im, ic, ii = resolve_body('inner',   300.0, [0.0, 0.0,  0.05], [112.0, 112.0,  56.0])
    mm, mc, mi = resolve_body('middle',  500.0, [0.05,0.0,  0.0 ], [225.0, 225.0, 112.0])
    om, oc, oi = resolve_body('outer',   800.0, [0.0, 0.0,  0.05], [400.0, 400.0, 200.0])

    parameters = SystemParameters(
        masses=MassProperties(payload=pm, inner=im, middle=mm, outer=om),
        cg=CenterOfGravity(payload=pc, inner=ic, middle=mc, outer=oc),
        inertia=MomentOfInertia(payload=pi, inner=ii, middle=mi, outer=oi),
        axis_offsets=AxisOffsets(
            a1_to_a2     =arr(ao.get('a1_to_a2',      [0.0, 0.0, 0.6])),
            a2_to_a3     =arr(ao.get('a2_to_a3',      [0.0, 0.5, 0.0])),
            a3_to_payload=arr(ao.get('a3_to_payload', [0.0, 0.0, 0.2])),
        ),
        limits=MotionLimits(
            omega_max =lim.get('omega_max',  2.094),
            alpha_max =lim.get('alpha_max',  0.262),
            alpha_stop=lim.get('alpha_stop', 100.0),
            theta_max =lim.get('theta_max',  2 * np.pi),
        ),
        constants =PhysicalConstants(),
        simulation=SimulationSettings(
            dt     =dt,
            t_start=sim.get('t_start', 0.0),
            t_end  =sim.get('t_end',   10.0),
        ),
    )

    theta0 = ini.get('theta', [0.0, 0.0, 0.0])
    omega0 = ini.get('omega', [0.0, 0.0, 0.0])

    def parse_axis(segs, th0, om0):
        segments = []
        for s in segs:
            mtype    = s['type']
            duration = float(s['duration'])
            params   = {k: v for k, v in s.items() if k not in {'type', 'duration'}}
            if 'waypoints' in params:
                params['waypoints'] = [tuple(wp) for wp in params['waypoints']]
            # Collect polynomial boundary conditions if present
            bc_keys = {'omega_start', 'omega_end', 'alpha_start', 'alpha_end'}
            bc = {k: params.pop(k) for k in bc_keys if k in params}
            if bc:
                params['boundary_conditions'] = bc
            segments.append(MotionSegment(duration, mtype, params))
        return AxisSchedule(segments=segments, initial_theta=th0, initial_omega=om0)

    sched = data.get('schedule', {})
    schedule = MotionSchedule(
        axis1=parse_axis(sched.get('axis1', []), theta0[0], omega0[0]),
        axis2=parse_axis(sched.get('axis2', []), theta0[1], omega0[1]),
        axis3=parse_axis(sched.get('axis3', []), theta0[2], omega0[2]),
        dt=dt,
    )

    return parameters, schedule


def load_mission_file(path: str):
    """
    Load a mission file and return ``(SystemParameters, MotionSchedule)``.

    Supported formats:
      *.toml  — recommended; edit ``inputs/mission.toml``
      *.py    — Python module defining ``PARAMETERS`` and ``SCHEDULE``

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file extension is not recognised.
    """
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Mission file not found: {path}")

    ext = os.path.splitext(path)[1].lower()

    if ext == '.toml':
        try:
            import tomllib          # Python 3.11+
        except ImportError:
            try:
                import tomli as tomllib   # pip install tomli
            except ImportError:
                raise ImportError(
                    "TOML support requires Python 3.11+ or: pip install tomli"
                )
        with open(path, 'rb') as f:
            data = tomllib.load(f)
        return _parse_toml_mission(data)

    if ext == '.py':
        import importlib.util
        spec   = importlib.util.spec_from_file_location("_mission", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, 'PARAMETERS') or not hasattr(module, 'SCHEDULE'):
            raise AttributeError(
                f"Mission Python file must define PARAMETERS and SCHEDULE"
            )
        return module.PARAMETERS, module.SCHEDULE

    raise ValueError(f"Unsupported mission file format: '{ext}'  (use .toml or .py)")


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
    amplitude_degrees: float = 30.0,
    schedule: Optional[MotionSchedule] = None,
) -> MotionProfile:
    """
    Create motion profile for simulation.

    Pass a :class:`~inputs.motion_profiles.MotionSchedule` via *schedule*
    for full control over multi-segment, mixed-type motion.  The legacy
    string-based interface is retained for backward compatibility and
    simple single-type runs.

    Args:
        motion_type: Type of motion profile (used when *schedule* is None).
        duration: Simulation duration [s] (used when *schedule* is None).
        frequency: Motion frequency [Hz] (used when *schedule* is None).
        amplitude_degrees: Motion amplitude [degrees] (used when *schedule* is None).
        schedule: Optional MotionSchedule; if provided all other args are ignored.

    Returns:
        MotionProfile object

    Examples
    --------
    Simple legacy call::

        profile = create_motion_profile("sinusoidal", duration=10.0)

    Full schedule — 4 s sinusoidal then 6 s trapezoidal on axis 1,
    axes 2 & 3 hold throughout::

        import numpy as np
        axis1 = AxisSchedule(segments=[
            MotionSegment(4.0, 'sinusoidal', {'amplitude': 0.5, 'frequency': 0.5}),
            MotionSegment(6.0, 'trapezoidal', {
                'total_angle': np.deg2rad(90),
                'max_velocity': 1.0,
                'acceleration': 0.5,
            }),
        ])
        still = AxisSchedule(segments=[MotionSegment(10.0, 'hold')])
        profile = create_motion_profile(
            schedule=MotionSchedule(axis1=axis1, axis2=still, axis3=still)
        )
    """
    if schedule is not None:
        n_segs = len(schedule.axis1.segments)
        total  = schedule.axis1.total_duration
        print(f"Building motion profile from schedule "
              f"({total:.3f}s total, {n_segs} segment(s) on axis1)...")
        profile = build_motion_profile(schedule)
        print(f"Motion profile created with {len(profile.time)} time points")
        return profile

    # ---- legacy single-type path ----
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
    
    # Export raw time-series data to CSV (always runs)
    print("  - Exporting CSV data")
    export_simulation_csv(simulation_results, output_dirs['data'])
    print(f"  - CSV files saved to: {output_dirs['data']}")

    # Generate plots
    if generate_plots:
        # Try interactive Plotly plots first; fall back to static matplotlib
        try:
            print("  - Generating interactive plots (Plotly)")
            generate_all_plots_interactive(simulation_results, output_dirs['plots'])
            print(f"  - Interactive plots saved to: {output_dirs['plots']}")

        except ImportError:
            print("  - Plotly not available; falling back to matplotlib.")
            print("  - For interactive plots: pip install plotly")
            try:
                generate_all_plots(simulation_results, output_dirs['plots'])
                print(f"  - Static plots saved to: {output_dirs['plots']}")
            except ImportError:
                print("  - Matplotlib also not available. Skipping plot generation.")
            except Exception as e:
                print(f"  - Plot generation failed: {str(e)}")

        except Exception as e:
            print(f"  - Interactive plot generation failed: {str(e)}")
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
    mission_file: Optional[str] = None,
    motion_type: str = "sinusoidal",
    duration: float = 10.0,
    frequency: float = 0.1,
    amplitude_degrees: float = 30.0,
    schedule: Optional[MotionSchedule] = None,
    output_dir: str = "./results",
    enable_sensitivity: bool = True,
    enable_plots: bool = True,
    max_workers: int = 2) -> str:
    """
    Main execution pipeline for motion platform analysis.

    The simplest way to run a custom simulation is to edit
    ``inputs/mission.py`` and pass ``mission_file='inputs/mission.py'``
    (or use ``--mission`` on the command line).  All other keyword
    arguments are ignored when *mission_file* is supplied.

    Args:
        config_file: Legacy parameter file path (deprecated; use mission_file).
        mission_file: Path to a mission config file (e.g. inputs/mission.py).
                      When provided, PARAMETERS and SCHEDULE are loaded from
                      it and all other motion/config args are ignored.
        motion_type: Type of motion profile (ignored when *mission_file* or
                     *schedule* is given).
        duration: Simulation duration [s] (ignored when *mission_file* or
                  *schedule* is given).
        frequency: Motion frequency [Hz] (ignored when *mission_file* or
                   *schedule* is given).
        amplitude_degrees: Motion amplitude [degrees] (ignored when
                           *mission_file* or *schedule* is given).
        schedule: Optional MotionSchedule; overrides motion_type / duration /
                  frequency / amplitude_degrees (but not mission_file).
        output_dir: Base output directory.
        enable_sensitivity: Whether to run sensitivity analysis.
        enable_plots: Whether to generate plots.
        max_workers: Number of parallel workers for sensitivity analysis.

    Returns:
        Path to results directory.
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

        if mission_file is not None:
            print(f"Loading mission file: {mission_file}")
            parameters, schedule = load_mission_file(mission_file)
            print("System parameters and motion schedule loaded from mission file")
        else:
            parameters = load_system_parameters(config_file)
        print()

        # Step 2: Create motion profile
        print("STEP 2: Creating motion profile")
        print("-" * 30)
        motion_profile = create_motion_profile(
            motion_type, duration, frequency, amplitude_degrees, schedule=schedule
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
        '--mission', type=str, default=None,
        help='Mission config file (e.g. inputs/mission.py). '
             'When provided, all other input flags are ignored.'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Legacy parameter file path (not implemented; use --mission)'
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
            mission_file=args.mission,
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