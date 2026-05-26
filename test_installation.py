"""
Quick test script to verify motion platform simulation installation.

This script performs a basic validation of the key modules and runs
a minimal simulation to ensure everything is working correctly.
"""

import sys
import os
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    print("Testing module imports...")
    
    try:
        # Core modules
        from config.default_parameters import SystemParameters, create_default_system_parameters
        from inputs.motion_profiles import MotionProfile, generate_sinusoidal_motion
        from core.transformations import rotation_matrix
        from core.rigid_body import RigidBody
        from core.kinematics import compute_kinematics_at_time
        from core.dynamics import compute_rotational_dynamics
        from simulation.simulator import Simulator
        
        # Postprocessing modules  
        from postprocessing.loads import process_simulation_loads
        from postprocessing.bearings import analyze_bearing_loads
        from postprocessing.drive import analyze_drive_loads
        from postprocessing.daf import compute_system_daf
        
        # Analysis modules
        from validation.sanity_checks import run_all_validation_checks
        from analysis.sensitivity import create_standard_parameter_variations
        
        # Output modules
        from outputs.reports import generate_comprehensive_report
        
        print("✓ All imports successful")
        return True
        
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_parameter_creation():
    """Test system parameter creation and validation."""
    print("Testing parameter creation...")
    
    try:
        params = create_default_system_parameters()
        params.validate()
        print("✓ Parameter creation and validation successful")
        return True
        
    except Exception as e:
        print(f"✗ Parameter test failed: {e}")
        return False


def test_motion_profile():
    """Test motion profile creation."""
    print("Testing motion profile creation...")
    
    try:
        motion_profile = generate_sinusoidal_motion(
            duration=1.0,
            frequency=0.5,
            amplitude_deg=10.0,
            dt=0.01
        )
        
        # Basic validation
        assert len(motion_profile.time) > 0
        assert len(motion_profile.axis1.theta) == len(motion_profile.time)
        assert np.max(np.abs(motion_profile.axis1.theta)) > 0
        
        print("✓ Motion profile creation successful")
        return True
        
    except Exception as e:
        print(f"✗ Motion profile test failed: {e}")
        return False


def test_basic_simulation():
    """Test basic simulation execution."""
    print("Testing basic simulation...")
    
    try:
        # Create parameters and motion profile
        parameters = create_default_system_parameters()
        motion_profile = generate_sinusoidal_motion(
            duration=0.5,  # Short duration for quick test
            frequency=1.0,
            amplitude_deg=5.0,
            dt=0.01
        )
        
        # Run simulation
        simulator = Simulator(parameters)
        results = simulator.run_simulation(motion_profile, verbose=False)
        
        # Basic validation
        assert len(results.time) > 0
        assert len(results.joint_loads) > 0
        assert len(results.total_kinetic_energy) > 0
        
        # Check that we have reasonable force values
        for joint_name, joint_loads in results.joint_loads.items():
            forces = joint_loads['force']
            moments = joint_loads['moment']
            
            assert forces.shape[1] == 3  # 3D forces
            assert moments.shape[1] == 3  # 3D moments
            assert np.any(np.abs(forces) > 1e-6)  # Non-zero forces
        
        print("✓ Basic simulation successful")
        print(f"  Simulated {len(results.time)} time steps")
        print(f"  Max force: {np.max([np.max(np.linalg.norm(loads['force'], axis=1)) for loads in results.joint_loads.values()]):.1f} N")
        return True
        
    except Exception as e:
        print(f"✗ Basic simulation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_postprocessing():
    """Test basic postprocessing functionality."""
    print("Testing postprocessing...")
    
    try:
        # Run a minimal simulation first
        parameters = create_default_system_parameters()
        motion_profile = generate_sinusoidal_motion(
            duration=0.5,
            frequency=1.0,
            amplitude_deg=5.0,
            dt=0.01
        )
        
        simulator = Simulator(parameters)
        results = simulator.run_simulation(motion_profile, verbose=False)
        
        # Test load processing
        first_joint = list(results.joint_loads.keys())[0]
        load_components = process_simulation_loads(results, first_joint)
        
        assert hasattr(load_components, 'F_magnitude')
        assert hasattr(load_components, 'M_magnitude')
        assert len(load_components.F_magnitude) > 0
        
        # Test bearing analysis
        bearing_loads = analyze_bearing_loads(load_components)
        assert hasattr(bearing_loads, 'dynamic_load')
        assert bearing_loads.dynamic_load > 0
        
        # Test drive analysis
        drive_loads = analyze_drive_loads(results, first_joint)
        assert hasattr(drive_loads, 'peak_torque')
        assert drive_loads.peak_torque > 0
        
        print("✓ Postprocessing tests successful")
        return True
        
    except Exception as e:
        print(f"✗ Postprocessing test failed: {e}")
        return False


def test_validation():
    """Test validation functionality."""
    print("Testing validation...")
    
    try:
        # Run a minimal simulation
        parameters = create_default_system_parameters()
        motion_profile = generate_sinusoidal_motion(
            duration=0.5,
            frequency=1.0,
            amplitude_deg=5.0,
            dt=0.01
        )
        
        simulator = Simulator(parameters)
        results = simulator.run_simulation(motion_profile, verbose=False)
        
        # Run validation
        validation_results = run_all_validation_checks(results, parameters, motion_profile)
        
        assert hasattr(validation_results, 'all_checks_passed')
        assert hasattr(validation_results, 'static_equilibrium_error')
        assert hasattr(validation_results, 'energy_conservation_error')
        
        print("✓ Validation tests successful")
        print(f"  Static equilibrium error: {validation_results.static_equilibrium_error:.2e}")
        print(f"  Energy conservation error: {validation_results.energy_conservation_error:.2e}")
        return True
        
    except Exception as e:
        print(f"✗ Validation test failed: {e}")
        return False


def run_all_tests():
    """Run all verification tests."""
    print("MOTION PLATFORM SIMULATION - VERIFICATION TESTS")
    print("=" * 60)
    print()
    
    tests = [
        test_imports,
        test_parameter_creation,
        test_motion_profile,
        test_basic_simulation,
        test_postprocessing,
        test_validation
    ]
    
    results = []
    
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with exception: {e}")
            results.append(False)
        print()
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    print("VERIFICATION SUMMARY")
    print("-" * 30)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("✓ ALL TESTS PASSED - Installation verified!")
        return True
    else:
        print(f"✗ {total - passed} tests failed - Installation needs attention")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)