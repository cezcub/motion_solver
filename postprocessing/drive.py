"""
Drive system analysis for the motion platform actuators.

This module analyzes drive requirements including:
- Torque per axis (time series)
- Peak torque requirements  
- RMS torque for sizing
- Emergency stop torque
- Power requirements
- Drive system sizing recommendations
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
import warnings

from simulation.simulator import SimulationResults


@dataclass
class DriveLoads:
    """Container for drive load analysis."""
    
    # Torque time series
    torque: np.ndarray = field(default_factory=lambda: np.array([]))          # [N⋅m]
    angular_velocity: np.ndarray = field(default_factory=lambda: np.array([]))  # [rad/s]
    angular_acceleration: np.ndarray = field(default_factory=lambda: np.array([]))  # [rad/s²]
    
    # Power time series  
    mechanical_power: np.ndarray = field(default_factory=lambda: np.array([]))  # [W]
    
    # Peak values
    peak_torque: float = 0.0              # [N⋅m]
    peak_power: float = 0.0               # [W]
    peak_speed: float = 0.0               # [rad/s]
    peak_acceleration: float = 0.0        # [rad/s²]
    
    # RMS values for sizing
    rms_torque: float = 0.0               # [N⋅m]
    rms_power: float = 0.0                # [W]
    
    # Emergency stop requirements
    stop_torque: float = 0.0              # [N⋅m]
    stop_time: float = 0.0                # [s]
    stop_energy: float = 0.0              # [J]


@dataclass
class DriveSpecification:
    """Drive system specifications."""
    
    # Motor specifications
    continuous_torque: float = 0.0        # [N⋅m]
    peak_torque: float = 0.0              # [N⋅m]
    max_speed: float = 0.0                # [rad/s]
    
    # Power specifications
    continuous_power: float = 0.0         # [W]
    peak_power: float = 0.0               # [W]
    
    # Control specifications
    torque_bandwidth: float = 0.0         # [Hz]
    position_accuracy: float = 0.0        # [rad]
    
    # Gearbox specifications
    gear_ratio: float = 1.0
    gearbox_efficiency: float = 0.95
    gearbox_backlash: float = 0.0         # [rad]


def compute_drive_torques(
    simulation_results: SimulationResults,
    axis_inertias: Dict[str, float],
    gearbox_ratios: Dict[str, float] = None,
    friction_coefficients: Dict[str, float] = None) -> Dict[str, DriveLoads]:
    """
    Compute drive torques required for each axis.
    
    The total torque includes:
    - Inertial torque: T_inertia = J * α
    - Load torque from joint moments
    - Friction torque (optional)
    
    Args:
        simulation_results: SimulationResults from simulation
        axis_inertias: Dict with axis inertias [kg⋅m²]
        gearbox_ratios: Optional gear ratios for each axis
        friction_coefficients: Optional friction coefficients
        
    Returns:
        Dictionary with DriveLoads for each axis
    """
    if gearbox_ratios is None:
        gearbox_ratios = {'axis1': 1.0, 'axis2': 1.0, 'axis3': 1.0}
    
    if friction_coefficients is None:
        friction_coefficients = {'axis1': 0.0, 'axis2': 0.0, 'axis3': 0.0}
    
    drive_loads = {}
    time = simulation_results.time
    
    # Extract motion data
    motion_dict = simulation_results.motion_profile.to_dict()
    
    # Process each axis
    for i, axis_name in enumerate(['axis1', 'axis2', 'axis3'], 1):
        
        # Get kinematics
        omega = motion_dict['omega'][axis_name]  # [rad/s]
        alpha = motion_dict['alpha'][axis_name]  # [rad/s²]
        
        # Get axis inertia
        J_axis = axis_inertias.get(axis_name, 1.0)  # [kg⋅m²]
        
        # Inertial torque
        T_inertia = J_axis * alpha  # [N⋅m]
        
        # Load torque from joint moments (extract relevant component)
        joint_name = f'joint{i}'
        if joint_name in simulation_results.joint_loads:
            joint_moments = simulation_results.joint_loads[joint_name]['moment']
            
            # Extract torque component about the axis of rotation
            if i == 1:  # Z-axis rotation
                T_load = joint_moments[:, 2]
            elif i == 2:  # Y-axis rotation  
                T_load = joint_moments[:, 1]
            else:  # X-axis rotation
                T_load = joint_moments[:, 0]
        else:
            T_load = np.zeros_like(omega)
        
        # Friction torque (simplified viscous + coulomb)
        mu = friction_coefficients.get(axis_name, 0.0)
        T_friction = mu * np.sign(omega) * np.abs(omega)  # Simplified model
        
        # Total required torque at the motor (before gearbox)
        gear_ratio = gearbox_ratios.get(axis_name, 1.0)
        T_total_motor = (T_inertia + T_load + T_friction) / gear_ratio
        
        # Mechanical power
        P_mechanical = T_total_motor * omega  # [W]
        
        # Compute statistics
        peak_torque = np.max(np.abs(T_total_motor))
        peak_power = np.max(np.abs(P_mechanical))
        peak_speed = np.max(np.abs(omega))
        peak_acceleration = np.max(np.abs(alpha))
        
        rms_torque = np.sqrt(np.mean(T_total_motor**2))
        rms_power = np.sqrt(np.mean(P_mechanical**2))
        
        # Emergency stop analysis
        stop_torque, stop_time, stop_energy = compute_emergency_stop_requirements(
            omega_max=peak_speed,
            J_total=J_axis,
            max_deceleration=100.0  # [rad/s²] - from parameters
        )
        
        drive_loads[axis_name] = DriveLoads(
            torque=T_total_motor,
            angular_velocity=omega,
            angular_acceleration=alpha,
            mechanical_power=P_mechanical,
            peak_torque=peak_torque,
            peak_power=peak_power,
            peak_speed=peak_speed,
            peak_acceleration=peak_acceleration,
            rms_torque=rms_torque,
            rms_power=rms_power,
            stop_torque=stop_torque,
            stop_time=stop_time,
            stop_energy=stop_energy
        )
    
    return drive_loads


def compute_emergency_stop_requirements(
    omega_max: float,
    J_total: float,
    max_deceleration: float
) -> Tuple[float, float, float]:
    """
    Compute emergency stop requirements.
    
    Args:
        omega_max: Maximum angular velocity [rad/s]
        J_total: Total system inertia [kg⋅m²]
        max_deceleration: Maximum allowable deceleration [rad/s²]
        
    Returns:
        Tuple of (stop_torque, stop_time, stop_energy)
    """
    # Stop torque required
    stop_torque = J_total * max_deceleration  # [N⋅m]
    
    # Stop time
    stop_time = omega_max / max_deceleration  # [s]
    
    # Energy to be dissipated
    stop_energy = 0.5 * J_total * omega_max**2  # [J]
    
    return stop_torque, stop_time, stop_energy


def size_drive_system(
    drive_loads: DriveLoads,
    safety_factors: Dict[str, float] = None,
    duty_cycle: float = 1.0
) -> DriveSpecification:
    """
    Size drive system based on load requirements.
    
    Args:
        drive_loads: DriveLoads with computed requirements
        safety_factors: Dict with safety factors for different parameters
        duty_cycle: Operating duty cycle (0-1)
        
    Returns:
        DriveSpecification with recommended drive parameters
    """
    if safety_factors is None:
        safety_factors = {
            'continuous_torque': 1.5,
            'peak_torque': 1.2,
            'power': 1.3,
            'speed': 1.1
        }
    
    # Continuous torque requirement
    continuous_torque = (drive_loads.rms_torque * 
                        safety_factors['continuous_torque'] * 
                        np.sqrt(duty_cycle))
    
    # Peak torque requirement  
    peak_torque = (drive_loads.peak_torque * 
                  safety_factors['peak_torque'])
    
    # Speed requirement
    max_speed = (drive_loads.peak_speed * 
                safety_factors['speed'])
    
    # Power requirements
    continuous_power = (drive_loads.rms_power * 
                       safety_factors['power'] * 
                       np.sqrt(duty_cycle))
    
    peak_power = (drive_loads.peak_power * 
                 safety_factors['power'])
    
    # Control bandwidth (rule of thumb: 10x motion bandwidth)
    motion_bandwidth = estimate_motion_bandwidth(drive_loads.angular_acceleration)
    torque_bandwidth = motion_bandwidth * 10  # [Hz]
    
    return DriveSpecification(
        continuous_torque=continuous_torque,
        peak_torque=max(peak_torque, drive_loads.stop_torque),
        max_speed=max_speed,
        continuous_power=continuous_power,
        peak_power=peak_power,
        torque_bandwidth=torque_bandwidth,
        position_accuracy=0.001  # [rad] - typical requirement
    )


def estimate_motion_bandwidth(angular_acceleration: np.ndarray) -> float:
    """
    Estimate required motion bandwidth from acceleration profile.
    
    Args:
        angular_acceleration: Angular acceleration time series [rad/s²]
        
    Returns:
        Estimated bandwidth [Hz]
    """
    # Use FFT to estimate frequency content
    fft_accel = np.fft.fft(angular_acceleration)
    frequencies = np.fft.fftfreq(len(angular_acceleration), d=0.001)  # Assume 1ms sample
    
    # Find frequency where magnitude drops to 10% of peak
    magnitude = np.abs(fft_accel)
    peak_magnitude = np.max(magnitude)
    
    # Find positive frequencies
    pos_freq_idx = frequencies > 0
    pos_frequencies = frequencies[pos_freq_idx]
    pos_magnitudes = magnitude[pos_freq_idx]
    
    # Find bandwidth (90% energy criterion)
    threshold = 0.1 * peak_magnitude
    bandwidth_idx = np.where(pos_magnitudes > threshold)[0]
    
    if len(bandwidth_idx) > 0:
        bandwidth = pos_frequencies[bandwidth_idx[-1]]
    else:
        bandwidth = 1.0  # Default 1 Hz
    
    return max(bandwidth, 0.1)  # Minimum 0.1 Hz


def analyze_drive_efficiency(
    drive_loads: DriveLoads,
    motor_characteristics: Dict[str, Any] = None
) -> Dict[str, float]:
    """
    Analyze drive system efficiency.
    
    Args:
        drive_loads: DriveLoads object
        motor_characteristics: Optional motor efficiency curves
        
    Returns:
        Dictionary with efficiency analysis
    """
    if motor_characteristics is None:
        # Default motor characteristics
        motor_characteristics = {
            'peak_efficiency': 0.92,
            'rated_torque_fraction': 0.7,  # Torque at peak efficiency
            'rated_speed_fraction': 0.8    # Speed at peak efficiency
        }
    
    # Simplified efficiency model
    torque_utilization = drive_loads.rms_torque / drive_loads.peak_torque
    speed_utilization = np.mean(np.abs(drive_loads.angular_velocity)) / drive_loads.peak_speed
    
    # Efficiency decreases away from rated operating point
    torque_efficiency = (1.0 - 0.1 * abs(torque_utilization - 
                        motor_characteristics['rated_torque_fraction']))
    
    speed_efficiency = (1.0 - 0.05 * abs(speed_utilization - 
                       motor_characteristics['rated_speed_fraction']))
    
    overall_efficiency = (motor_characteristics['peak_efficiency'] * 
                         torque_efficiency * speed_efficiency)
    
    # Energy consumption
    mechanical_energy = np.trapz(np.abs(drive_loads.mechanical_power), 
                                dx=0.001)  # Assume 1ms time step
    
    electrical_energy = mechanical_energy / overall_efficiency
    
    return {
        'overall_efficiency': overall_efficiency,
        'torque_efficiency': torque_efficiency,
        'speed_efficiency': speed_efficiency,
        'mechanical_energy_Wh': mechanical_energy / 3600,  # [Wh]
        'electrical_energy_Wh': electrical_energy / 3600,  # [Wh]
        'energy_loss_Wh': (electrical_energy - mechanical_energy) / 3600
    }


def compute_thermal_analysis(
    drive_loads: DriveLoads,
    drive_specs: DriveSpecification,
    ambient_temperature: float = 20.0
) -> Dict[str, float]:
    """
    Perform thermal analysis of drive system.
    
    Args:
        drive_loads: DriveLoads object
        drive_specs: DriveSpecification object  
        ambient_temperature: Ambient temperature [°C]
        
    Returns:
        Dictionary with thermal analysis results
    """
    # Power losses (simplified model)
    copper_loss_fraction = 0.6  # Typical for servo motors
    iron_loss_fraction = 0.3
    mechanical_loss_fraction = 0.1
    
    # Estimate electrical power
    efficiency = 0.9  # Assumed motor efficiency
    electrical_power = drive_loads.rms_power / efficiency
    total_losses = electrical_power - drive_loads.rms_power
    
    # Loss components
    copper_losses = total_losses * copper_loss_fraction
    iron_losses = total_losses * iron_loss_fraction
    mechanical_losses = total_losses * mechanical_loss_fraction
    
    # Thermal resistance (simplified model)
    motor_thermal_resistance = 5.0  # [°C/W] - typical for small servo motor
    
    # Temperature rise
    temperature_rise = total_losses * motor_thermal_resistance
    operating_temperature = ambient_temperature + temperature_rise
    
    # Thermal time constant (for transient analysis)
    motor_thermal_mass = 1000.0  # [J/°C] - typical thermal mass
    thermal_time_constant = motor_thermal_mass * motor_thermal_resistance
    
    return {
        'total_losses': total_losses,              # [W]
        'copper_losses': copper_losses,            # [W]
        'iron_losses': iron_losses,                # [W]
        'mechanical_losses': mechanical_losses,    # [W]
        'temperature_rise': temperature_rise,      # [°C]
        'operating_temperature': operating_temperature,  # [°C]
        'thermal_time_constant': thermal_time_constant,  # [s]
        'thermal_limit_exceeded': operating_temperature > 120  # Typical limit
    }


# NOT YET USED: Intended to format drive system analysis results as a human-readable selection report; not yet called — report generation is handled by outputs/reports.py
def generate_drive_selection_report(
    drive_analysis: Dict[str, Any]
) -> str:
    """
    Generate drive selection report.
    
    Args:
        drive_analysis: Complete drive analysis results
        
    Returns:
        Formatted report string
    """
    report = []
    report.append("DRIVE SYSTEM SELECTION REPORT")
    report.append("=" * 40)
    report.append("")
    
    for axis_name, analysis in drive_analysis.items():
        report.append(f"AXIS: {axis_name.upper()}")
        report.append("-" * 20)
        
        loads = analysis['loads']
        specs = analysis['specifications']
        
        report.append(f"Load Requirements:")
        report.append(f"  Peak Torque: {loads.peak_torque:.1f} N⋅m")
        report.append(f"  RMS Torque: {loads.rms_torque:.1f} N⋅m")
        report.append(f"  Peak Speed: {loads.peak_speed:.1f} rad/s")
        report.append(f"  Peak Power: {loads.peak_power:.1f} W")
        report.append(f"  Stop Torque: {loads.stop_torque:.1f} N⋅m")
        report.append("")
        
        report.append(f"Motor Specifications:")
        report.append(f"  Continuous Torque: {specs.continuous_torque:.1f} N⋅m")
        report.append(f"  Peak Torque: {specs.peak_torque:.1f} N⋅m")
        report.append(f"  Max Speed: {specs.max_speed:.1f} rad/s")
        report.append(f"  Continuous Power: {specs.continuous_power:.1f} W")
        report.append(f"  Control Bandwidth: {specs.torque_bandwidth:.1f} Hz")
        report.append("")
        
        if 'efficiency' in analysis:
            eff = analysis['efficiency']
            report.append(f"Efficiency Analysis:")
            report.append(f"  Overall Efficiency: {eff['overall_efficiency']*100:.1f}%")
            report.append(f"  Energy Consumption: {eff['electrical_energy_Wh']:.1f} Wh")
            report.append("")
        
        if 'thermal' in analysis:
            thermal = analysis['thermal']
            report.append(f"Thermal Analysis:")
            report.append(f"  Operating Temperature: {thermal['operating_temperature']:.1f}°C")
            report.append(f"  Temperature Rise: {thermal['temperature_rise']:.1f}°C")
            report.append(f"  Thermal Limit OK: {not thermal['thermal_limit_exceeded']}")
            report.append("")
        
        report.append("")
    
    return "\n".join(report)


# NOT YET USED: Intended as a high-level wrapper to run drive system analysis for all axes in one call; not yet called — main.py calls compute_drive_torques per joint individually instead
def process_all_drive_systems(
    simulation_results: SimulationResults,
    system_parameters
) -> Dict[str, Dict[str, Any]]:
    """
    Process drive system analysis for all axes.
    
    Args:
        simulation_results: SimulationResults from simulation
        system_parameters: System parameters with inertias, etc.
        
    Returns:
        Complete drive analysis for all axes
    """
    # Extract axis inertias (simplified - would compute from system)
    axis_inertias = {
        'axis1': 10.0,  # [kg⋅m²] - outer axis
        'axis2': 5.0,   # [kg⋅m²] - middle axis  
        'axis3': 2.0    # [kg⋅m²] - inner axis
    }
    
    # Compute drive torques
    drive_loads = compute_drive_torques(
        simulation_results=simulation_results,
        axis_inertias=axis_inertias
    )
    
    # Analyze each axis
    drive_analysis = {}
    
    for axis_name, loads in drive_loads.items():
        
        # Size drive system
        specs = size_drive_system(loads)
        
        # Efficiency analysis
        efficiency = analyze_drive_efficiency(loads)
        
        # Thermal analysis
        thermal = compute_thermal_analysis(loads, specs)
        
        drive_analysis[axis_name] = {
            'loads': loads,
            'specifications': specs,
            'efficiency': efficiency,
            'thermal': thermal
        }
    
    return drive_analysis