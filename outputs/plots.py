"""
Plot generation for motion platform simulation results.

This module generates comprehensive plots including:
- Load vs time
- Torque vs time  
- Load envelopes
- Frequency analysis plots
- DAF analysis plots
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import warnings

try:
    import matplotlib
    matplotlib.use('Agg')  # non-interactive backend — saves files without opening windows
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("Matplotlib not available. Plotting functionality disabled.")

from simulation.simulator import SimulationResults
from postprocessing.loads import LoadComponents, process_simulation_loads
from postprocessing.daf import DAFResults


def setup_plot_style():
    plt.style.use('default')
    plt.rcParams.update({
        'figure.figsize': (12, 8),
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 1.5,
        'grid.alpha': 0.3
    })


def plot_load_time_series(
    simulation_results: SimulationResults,
    joint_name: str = 'joint1',
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    if joint_name not in simulation_results.joint_loads:
        raise ValueError(f"Joint {joint_name} not found in results")
    
    joint_loads = simulation_results.joint_loads[joint_name]
    time = simulation_results.time
    forces = joint_loads['force']
    moments = joint_loads['moment']
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Force components
    ax1.plot(time, forces[:, 0], 'r-', label='Fx')
    ax1.plot(time, forces[:, 1], 'g-', label='Fy')
    ax1.plot(time, forces[:, 2], 'b-', label='Fz')
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel('Force [N]')
    ax1.set_title(f'{joint_name} - Force Components')
    ax1.legend()
    ax1.grid(True)
    
    # Force magnitude
    force_magnitude = np.linalg.norm(forces, axis=1)
    ax2.plot(time, force_magnitude, 'k-', linewidth=2)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Force Magnitude [N]')
    ax2.set_title(f'{joint_name} - Force Magnitude')
    ax2.grid(True)
    
    # Moment components
    ax3.plot(time, moments[:, 0], 'r-', label='Mx')
    ax3.plot(time, moments[:, 1], 'g-', label='My')
    ax3.plot(time, moments[:, 2], 'b-', label='Mz')
    ax3.set_xlabel('Time [s]')
    ax3.set_ylabel('Moment [N⋅m]')
    ax3.set_title(f'{joint_name} - Moment Components')
    ax3.legend()
    ax3.grid(True)
    
    # Moment magnitude
    moment_magnitude = np.linalg.norm(moments, axis=1)
    ax4.plot(time, moment_magnitude, 'k-', linewidth=2)
    ax4.set_xlabel('Time [s]')
    ax4.set_ylabel('Moment Magnitude [N⋅m]')
    ax4.set_title(f'{joint_name} - Moment Magnitude')
    ax4.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_all_joints_summary(
    simulation_results: SimulationResults,
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    joint_names = list(simulation_results.joint_loads.keys())
    n_joints = len(joint_names)
    
    fig, axes = plt.subplots(n_joints, 2, figsize=(15, 4 * n_joints))
    
    if n_joints == 1:
        axes = axes.reshape(1, -1)
    
    for i, joint_name in enumerate(joint_names):
        joint_loads = simulation_results.joint_loads[joint_name]
        time = simulation_results.time
        forces = joint_loads['force']
        moments = joint_loads['moment']
        
        # Force magnitude
        force_magnitude = np.linalg.norm(forces, axis=1)
        axes[i, 0].plot(time, force_magnitude, 'b-', linewidth=2)
        axes[i, 0].set_ylabel('Force [N]')
        axes[i, 0].set_title(f'{joint_name} - Force Magnitude')
        axes[i, 0].grid(True)
        
        # Moment magnitude
        moment_magnitude = np.linalg.norm(moments, axis=1)
        axes[i, 1].plot(time, moment_magnitude, 'r-', linewidth=2)
        axes[i, 1].set_ylabel('Moment [N⋅m]')
        axes[i, 1].set_title(f'{joint_name} - Moment Magnitude')
        axes[i, 1].grid(True)
        
        # X-axis label only on bottom row
        if i == n_joints - 1:
            axes[i, 0].set_xlabel('Time [s]')
            axes[i, 1].set_xlabel('Time [s]')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_motion_profile(
    motion_profile,
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    motion_dict = motion_profile.to_dict()
    time = motion_dict['time']
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    
    axis_names = ['axis1', 'axis2', 'axis3']
    colors = ['r', 'g', 'b']
    
    for i, axis_name in enumerate(axis_names):
        color = colors[i]
        
        # Position
        axes[0, i].plot(time, motion_dict['theta'][axis_name], color=color, linewidth=2)
        axes[0, i].set_ylabel('Angle [rad]')
        axes[0, i].set_title(f'{axis_name} - Position')
        axes[0, i].grid(True)
        
        # Velocity
        axes[1, i].plot(time, motion_dict['omega'][axis_name], color=color, linewidth=2)
        axes[1, i].set_ylabel('Angular Velocity [rad/s]')
        axes[1, i].set_title(f'{axis_name} - Velocity')
        axes[1, i].grid(True)
        
        # Acceleration
        axes[2, i].plot(time, motion_dict['alpha'][axis_name], color=color, linewidth=2)
        axes[2, i].set_ylabel('Angular Acceleration [rad/s²]')
        axes[2, i].set_xlabel('Time [s]')
        axes[2, i].set_title(f'{axis_name} - Acceleration')
        axes[2, i].grid(True)
    
    plt.suptitle('Motion Profile - All Axes', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_energy_time_series(
    simulation_results: SimulationResults,
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    time = simulation_results.time
    ke = simulation_results.total_kinetic_energy
    pe = simulation_results.total_potential_energy
    me = simulation_results.total_mechanical_energy
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Individual energies
    ax1.plot(time, ke, 'r-', label='Kinetic Energy', linewidth=2)
    ax1.plot(time, pe, 'b-', label='Potential Energy', linewidth=2)
    ax1.plot(time, me, 'k-', label='Total Mechanical Energy', linewidth=2)
    ax1.set_ylabel('Energy [J]')
    ax1.set_title('System Energy Time Series')
    ax1.legend()
    ax1.grid(True)
    
    # Energy change from initial
    initial_energy = me[0]
    energy_change = me - initial_energy
    
    ax2.plot(time, energy_change, 'g-', linewidth=2)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Energy Change [J]')
    ax2.set_title('Total Energy Change from Initial')
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_load_envelope(
    loads_dict: Dict[str, LoadComponents],
    joint_name: str,
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    if not loads_dict:
        raise ValueError("No load cases provided")
    
    # Get time vector from first case
    first_case = list(loads_dict.values())[0]
    n_times = len(first_case.F_magnitude)
    time = np.arange(n_times) * 0.001  # Assume 1ms time step
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot individual cases
    colors = plt.cm.tab10(np.linspace(0, 1, len(loads_dict)))
    
    force_values = []
    moment_values = []
    
    for i, (case_name, loads) in enumerate(loads_dict.items()):
        ax1.plot(time, loads.F_magnitude, color=colors[i], alpha=0.7, 
                label=case_name, linewidth=1)
        ax2.plot(time, loads.M_magnitude, color=colors[i], alpha=0.7, 
                label=case_name, linewidth=1)
        
        force_values.append(loads.F_magnitude)
        moment_values.append(loads.M_magnitude)
    
    # Compute and plot envelope
    force_array = np.array(force_values)
    moment_array = np.array(moment_values)
    
    force_max = np.max(force_array, axis=0)
    force_min = np.min(force_array, axis=0)
    moment_max = np.max(moment_array, axis=0)
    moment_min = np.min(moment_array, axis=0)
    
    ax1.fill_between(time, force_min, force_max, alpha=0.3, color='red', 
                    label='Envelope')
    ax1.plot(time, force_max, 'r-', linewidth=3, label='Max Envelope')
    
    ax2.fill_between(time, moment_min, moment_max, alpha=0.3, color='blue', 
                    label='Envelope')
    ax2.plot(time, moment_max, 'b-', linewidth=3, label='Max Envelope')
    
    ax1.set_ylabel('Force Magnitude [N]')
    ax1.set_title(f'{joint_name} - Force Envelope')
    ax1.legend()
    ax1.grid(True)
    
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Moment Magnitude [N⋅m]')
    ax2.set_title(f'{joint_name} - Moment Envelope')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_frequency_analysis(
    time: np.ndarray,
    signal: np.ndarray,
    signal_name: str = "Signal",
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    dt = time[1] - time[0]
    fs = 1.0 / dt
    
    # Compute FFT
    fft_signal = np.fft.fft(signal)
    frequencies = np.fft.fftfreq(len(signal), dt)
    
    # Take positive frequencies
    pos_freq_idx = frequencies > 0
    pos_frequencies = frequencies[pos_freq_idx]
    magnitude = np.abs(fft_signal[pos_freq_idx])
    phase = np.angle(fft_signal[pos_freq_idx])
    
    # Power spectral density
    psd = magnitude**2 / len(signal)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Time domain
    ax1.plot(time, signal, 'b-', linewidth=1.5)
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel(f'{signal_name}')
    ax1.set_title('Time Domain')
    ax1.grid(True)
    
    # Magnitude spectrum
    ax2.semilogy(pos_frequencies, magnitude, 'r-', linewidth=1.5)
    ax2.set_xlabel('Frequency [Hz]')
    ax2.set_ylabel('Magnitude')
    ax2.set_title('Magnitude Spectrum')
    ax2.grid(True)
    ax2.set_xlim([0, min(100, fs/2)])  # Limit to 100 Hz or Nyquist
    
    # Phase spectrum
    ax3.plot(pos_frequencies, np.degrees(phase), 'g-', linewidth=1.5)
    ax3.set_xlabel('Frequency [Hz]')
    ax3.set_ylabel('Phase [degrees]')
    ax3.set_title('Phase Spectrum')
    ax3.grid(True)
    ax3.set_xlim([0, min(100, fs/2)])
    
    # Power spectral density
    ax4.semilogy(pos_frequencies, psd, 'm-', linewidth=1.5)
    ax4.set_xlabel('Frequency [Hz]')
    ax4.set_ylabel('PSD')
    ax4.set_title('Power Spectral Density')
    ax4.grid(True)
    ax4.set_xlim([0, min(100, fs/2)])
    
    plt.suptitle(f'Frequency Analysis - {signal_name}', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_3d_motion_trajectory(
    simulation_results: SimulationResults,
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    if 'frame_positions' not in simulation_results.__dict__:
        warnings.warn("Frame positions not available for 3D plot")
        return
    
    frame_positions = simulation_results.frame_positions
    
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    colors = ['red', 'green', 'blue', 'orange']
    frame_names = ['axis1_origin', 'axis2_origin', 'axis3_origin', 'payload_origin']
    
    for i, frame_name in enumerate(frame_names):
        if frame_name in frame_positions:
            positions = frame_positions[frame_name]
            
            ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
                   color=colors[i % len(colors)], linewidth=2, 
                   label=frame_name.replace('_', ' ').title())
            
            # Mark start and end points
            ax.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                      color=colors[i % len(colors)], s=100, marker='o')
            ax.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                      color=colors[i % len(colors)], s=100, marker='s')
    
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Z [m]')
    ax.set_title('3D Motion Trajectories')
    ax.legend()
    
    # Equal aspect ratio
    max_range = 0.5  # Adjust based on typical system size
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_daf_results(
    daf_results: Dict[str, DAFResults],
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    joint_names = list(daf_results.keys())
    n_joints = len(joint_names)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Force DAF
    force_dafs = []
    moment_dafs = []
    
    for joint_name in joint_names:
        daf_result = daf_results[joint_name]
        force_dafs.append(daf_result.overall_force_daf)
        moment_dafs.append(daf_result.overall_moment_daf)
    
    x_pos = np.arange(n_joints)
    
    bars1 = ax1.bar(x_pos, force_dafs, color='blue', alpha=0.7)
    ax1.set_xlabel('Joint')
    ax1.set_ylabel('Force DAF')
    ax1.set_title('Force Dynamic Amplification Factor')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(joint_names)
    ax1.grid(True, alpha=0.3)
    
    # Add DAF = 1 reference line
    ax1.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='DAF = 1')
    ax1.axhline(y=2.0, color='orange', linestyle='--', linewidth=1, label='DAF = 2')
    ax1.legend()
    
    # Add value labels on bars
    for bar, value in zip(bars1, force_dafs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{value:.2f}', ha='center', va='bottom')
    
    # Moment DAF
    bars2 = ax2.bar(x_pos, moment_dafs, color='red', alpha=0.7)
    ax2.set_xlabel('Joint')
    ax2.set_ylabel('Moment DAF')
    ax2.set_title('Moment Dynamic Amplification Factor')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(joint_names)
    ax2.grid(True, alpha=0.3)
    
    # Add DAF = 1 reference line
    ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label='DAF = 1')
    ax2.axhline(y=2.0, color='orange', linestyle='--', linewidth=1, label='DAF = 2')
    ax2.legend()
    
    # Add value labels on bars
    for bar, value in zip(bars2, moment_dafs):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{value:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def plot_sensitivity_results(
    sensitivity_results,
    metric_name: str = 'peak_force',
    save_path: Optional[str] = None) -> None:
    setup_plot_style()
    
    # Extract sensitivity coefficients for the specified metric
    param_names = []
    sensitivities = []
    
    for param_path, coeffs in sensitivity_results.sensitivity_coefficients.items():
        if metric_name in coeffs:
            param_names.append(param_path.split('.')[-1])  # Use last part of path
            sensitivities.append(abs(coeffs[metric_name]))
    
    if not param_names:
        warnings.warn(f"No sensitivity data available for {metric_name}")
        return
    
    # Sort by sensitivity
    sorted_indices = np.argsort(sensitivities)[::-1]  # Descending order
    param_names = [param_names[i] for i in sorted_indices]
    sensitivities = [sensitivities[i] for i in sorted_indices]
    
    # Limit to top 10 parameters
    param_names = param_names[:10]
    sensitivities = sensitivities[:10]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y_pos = np.arange(len(param_names))
    bars = ax.barh(y_pos, sensitivities, color='skyblue', alpha=0.8)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(param_names)
    ax.set_xlabel(f'Sensitivity Coefficient (d{metric_name}/dparameter)')
    ax.set_title(f'Parameter Sensitivity - {metric_name.replace("_", " ").title()}')
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, sensitivities):
        width = bar.get_width()
        ax.text(width + max(sensitivities) * 0.01, bar.get_y() + bar.get_height()/2,
                f'{value:.2e}', ha='left', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    


def export_simulation_csv(
    simulation_results: SimulationResults,
    output_dir: str = "./data/") -> None:
    """
    Export all simulation time-series data to CSV files.

    Files written
    -------------
    motion_profile.csv          — time, theta/omega/alpha for each axis
    {joint_name}_loads.csv      — time, Fx/Fy/Fz/|F|, Mx/My/Mz/|M|
    energy.csv                  — time, KE, PE, ME
    """
    import os, csv
    os.makedirs(output_dir, exist_ok=True)

    time = simulation_results.time
    mp   = simulation_results.motion_profile.to_dict()

    # ── motion profile ────────────────────────────────────────────────────────
    with open(os.path.join(output_dir, 'motion_profile.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'time_s',
            'theta1_rad', 'theta2_rad', 'theta3_rad',
            'omega1_rad_s', 'omega2_rad_s', 'omega3_rad_s',
            'alpha1_rad_s2', 'alpha2_rad_s2', 'alpha3_rad_s2',
        ])
        for i in range(len(mp['time'])):
            w.writerow([
                mp['time'][i],
                mp['theta']['axis1'][i], mp['theta']['axis2'][i], mp['theta']['axis3'][i],
                mp['omega']['axis1'][i], mp['omega']['axis2'][i], mp['omega']['axis3'][i],
                mp['alpha']['axis1'][i], mp['alpha']['axis2'][i], mp['alpha']['axis3'][i],
            ])

    # ── per-joint loads ───────────────────────────────────────────────────────
    for joint_name, loads in simulation_results.joint_loads.items():
        forces  = loads['force']    # (n, 3)
        moments = loads['moment']   # (n, 3)
        f_mag   = np.linalg.norm(forces,  axis=1)
        m_mag   = np.linalg.norm(moments, axis=1)

        with open(os.path.join(output_dir, f'{joint_name}_loads.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_s',
                        'Fx_N', 'Fy_N', 'Fz_N', 'F_mag_N',
                        'Mx_Nm', 'My_Nm', 'Mz_Nm', 'M_mag_Nm'])
            for i in range(len(time)):
                w.writerow([
                    time[i],
                    forces[i, 0], forces[i, 1], forces[i, 2], f_mag[i],
                    moments[i, 0], moments[i, 1], moments[i, 2], m_mag[i],
                ])

    # ── energy ────────────────────────────────────────────────────────────────
    if len(simulation_results.total_kinetic_energy) > 0:
        ke = simulation_results.total_kinetic_energy
        pe = simulation_results.total_potential_energy
        me = simulation_results.total_mechanical_energy

        with open(os.path.join(output_dir, 'energy.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['time_s', 'kinetic_J', 'potential_J', 'mechanical_J'])
            for i in range(len(time)):
                w.writerow([time[i], ke[i], pe[i], me[i]])


def generate_all_plots_interactive(
    simulation_results: SimulationResults,
    output_dir: str = "./plots/") -> None:
    """
    Generate interactive HTML plots using Plotly.

    Each plot is a self-contained HTML file — open in any browser.
    Supports zoom, pan, hover tooltips, and trace toggling.

    Files written
    -------------
    motion_profile.html         — θ / ω / α vs time for all three axes
    {joint_name}_loads.html     — force & moment components + resultants
    energy.html                 — KE / PE / ME vs time
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError(
            "Plotly is required for interactive plots. "
            "Install with:  pip install plotly"
        )

    import os
    os.makedirs(output_dir, exist_ok=True)

    time = simulation_results.time
    mp   = simulation_results.motion_profile.to_dict()

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']   # blue, orange, green

    # ── motion profile ────────────────────────────────────────────────────────
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=('Angular Position [rad]',
                        'Angular Velocity [rad/s]',
                        'Angular Acceleration [rad/s²]'),
        vertical_spacing=0.08,
    )
    for ax_name, label, color in zip(
            ['axis1', 'axis2', 'axis3'],
            ['Axis 1', 'Axis 2', 'Axis 3'],
            colors):
        t = mp['time']
        fig.add_trace(go.Scatter(x=t, y=mp['theta'][ax_name], name=f'{label} θ',
                                 line=dict(color=color)), row=1, col=1)
        fig.add_trace(go.Scatter(x=t, y=mp['omega'][ax_name], name=f'{label} ω',
                                 line=dict(color=color), showlegend=False), row=2, col=1)
        fig.add_trace(go.Scatter(x=t, y=mp['alpha'][ax_name], name=f'{label} α',
                                 line=dict(color=color), showlegend=False), row=3, col=1)
    fig.update_xaxes(title_text='Time [s]', row=3, col=1)
    fig.update_layout(title='Motion Profile', height=750, hovermode='x unified')
    fig.write_html(os.path.join(output_dir, 'motion_profile.html'))

    # ── per-joint loads ───────────────────────────────────────────────────────
    for joint_name, loads in simulation_results.joint_loads.items():
        forces  = loads['force']
        moments = loads['moment']
        f_mag   = np.linalg.norm(forces,  axis=1)
        m_mag   = np.linalg.norm(moments, axis=1)

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            subplot_titles=(f'{joint_name} — Force Components [N]',
                            f'{joint_name} — Moment Components [N·m]',
                            'Resultant Magnitudes'),
            vertical_spacing=0.08,
        )
        for j, (comp, color) in enumerate(zip(['X', 'Y', 'Z'], colors)):
            fig.add_trace(go.Scatter(x=time, y=forces[:, j],
                                     name=f'F{comp}', line=dict(color=color)),
                          row=1, col=1)
            fig.add_trace(go.Scatter(x=time, y=moments[:, j],
                                     name=f'M{comp}', line=dict(color=color, dash='dash')),
                          row=2, col=1)
        fig.add_trace(go.Scatter(x=time, y=f_mag,
                                 name='|F| [N]', line=dict(color='black', width=2)),
                      row=3, col=1)
        fig.add_trace(go.Scatter(x=time, y=m_mag,
                                 name='|M| [N·m]', line=dict(color='gray', width=2, dash='dash')),
                      row=3, col=1)
        fig.update_xaxes(title_text='Time [s]', row=3, col=1)
        fig.update_layout(title=f'{joint_name} Loads', height=750, hovermode='x unified')
        fig.write_html(os.path.join(output_dir, f'{joint_name}_loads.html'))

    # ── energy ────────────────────────────────────────────────────────────────
    if len(simulation_results.total_kinetic_energy) > 0:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=time, y=simulation_results.total_kinetic_energy,
                                 name='Kinetic Energy', line=dict(color='red')))
        fig.add_trace(go.Scatter(x=time, y=simulation_results.total_potential_energy,
                                 name='Potential Energy', line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=time, y=simulation_results.total_mechanical_energy,
                                 name='Mechanical Energy', line=dict(color='black', width=2)))
        fig.update_xaxes(title_text='Time [s]')
        fig.update_yaxes(title_text='Energy [J]')
        fig.update_layout(title='System Energy', height=500, hovermode='x unified')
        fig.write_html(os.path.join(output_dir, 'energy.html'))


def generate_all_plots(
    simulation_results: SimulationResults,
    output_dir: str = "./plots/") -> None:
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating plots...")
    
    try:
        # Motion profile
        print("  - Motion profile")
        plot_motion_profile(simulation_results.motion_profile, 
                          os.path.join(output_dir, "motion_profile.png"))
        
        # All joints summary
        print("  - Joint loads summary")
        plot_all_joints_summary(simulation_results,
                               os.path.join(output_dir, "joint_loads_summary.png"))
        
        # Individual joint details
        for joint_name in simulation_results.joint_loads.keys():
            print(f"  - {joint_name} detailed loads")
            plot_load_time_series(simulation_results, joint_name,
                                 os.path.join(output_dir, f"{joint_name}_loads.png"))
        
        # Energy analysis
        if len(simulation_results.total_kinetic_energy) > 0:
            print("  - Energy time series")
            plot_energy_time_series(simulation_results,
                                   os.path.join(output_dir, "energy_analysis.png"))
        
        # Frequency analysis for first joint
        if simulation_results.joint_loads:
            first_joint = list(simulation_results.joint_loads.keys())[0]
            forces = simulation_results.joint_loads[first_joint]['force']
            force_magnitude = np.linalg.norm(forces, axis=1)
            
            print(f"  - Frequency analysis ({first_joint})")
            plot_frequency_analysis(simulation_results.time, force_magnitude,
                                   f"{first_joint} Force Magnitude",
                                   os.path.join(output_dir, f"{first_joint}_frequency.png"))
        
        print("Plot generation completed!")
        
    except Exception as e:
        print(f"Error generating plots: {str(e)}")
        raise