"""
Motion Platform Simulation Package

A comprehensive parametric multi-body dynamics simulation for 3-axis nested rotational motion platforms.

This package provides a comprehensive simulation framework for analyzing
the dynamics of multi-axis motion platforms with full parameterization
and time-history analysis capabilities.

Features:
- Fully parameterized system configuration
- Time-history dynamics simulation with gyroscopic effects
- Complete postprocessing: loads, bearings, drives, DAF analysis
- Automated validation and sensitivity analysis
- Comprehensive plotting and reporting
- Fully automated pipeline with no manual intervention required

Usage:
    python main.py --duration 10 --frequency 0.1 --amplitude 30
    
Or programmatically:
    from motion_solver.main import main
    results_dir = main(duration=10.0, frequency=0.1, amplitude_degrees=30.0)
"""

__version__ = "1.0.0"
__author__ = "Motion Platform Simulation Team"

# Main modules
from . import config
from . import inputs  
from . import core
from . import simulation
from . import postprocessing
from . import validation
from . import analysis
from . import outputs

# Convenience imports for common use cases
from .config.default_parameters import SystemParameters, create_default_system_parameters
from .inputs.motion_profiles import MotionProfile, generate_sinusoidal_motion, create_combined_motion_profile
from .simulation.simulator import Simulator, SimulationResults
from .main import main as run_simulation_pipeline

__all__ = [
    'config',
    'inputs', 
    'core',
    'simulation',
    'postprocessing',
    'validation',
    'analysis',
    'outputs',
    'SystemParameters',
    'create_default_system_parameters',
    'MotionProfile',
    'generate_sinusoidal_motion',
    'create_combined_motion_profile',
    'Simulator',
    'SimulationResults',
    'run_simulation_pipeline'
]