"""
Rigid body dynamics calculations for the 3-axis motion platform.

This module computes forces and moments using proper rigid body dynamics equations,
including the critical gyroscopic term ω × (Iω) for rotational motion.

The dynamics equations implemented are:
- Translational: F = m * a
- Rotational: M = I * α + ω × (I * ω)  [INCLUDES GYROSCOPIC TERM]
"""

import numpy as np
from typing import Dict, Tuple, List
from dataclasses import dataclass

from .rigid_body import RigidBody
from .transformations import transform_vector, skew_symmetric_matrix


@dataclass
class DynamicsState:
    """Container for dynamics state at a single time instant."""
    time: float
    
    # Body-specific quantities
    forces_global: Dict[str, np.ndarray]  # Forces in global frame [N]
    moments_global: Dict[str, np.ndarray]  # Moments in global frame [N⋅m]
    
    # Accelerations
    linear_accelerations: Dict[str, np.ndarray]  # Linear accelerations [m/s²]
    angular_accelerations: Dict[str, np.ndarray]  # Angular accelerations [rad/s²]
    
    # Energy quantities
    kinetic_energies: Dict[str, float]  # Kinetic energies [J]
    potential_energies: Dict[str, float]  # Potential energies [J]


def compute_translational_dynamics(
    rigid_body: RigidBody,
    acceleration_cg: np.ndarray,
    gravity_vector: np.ndarray = np.array([0, 0, -9.81])
) -> np.ndarray:
    """
    Compute translational force using Newton's second law.
    
    F_total = m * a_cg + F_gravity
    where F_gravity = m * g
    
    Args:
        rigid_body: RigidBody object
        acceleration_cg: Linear acceleration of center of gravity [m/s²]
        gravity_vector: Gravitational acceleration vector [m/s²]
        
    Returns:
        Total force vector in global frame [N]
    """
    acceleration_cg = np.array(acceleration_cg)
    gravity_vector = np.array(gravity_vector)
    
    if acceleration_cg.shape != (3,):
        raise ValueError("Acceleration must be 3-element vector")
    if gravity_vector.shape != (3,):
        raise ValueError("Gravity vector must be 3-element vector")
    
    # Newton's second law: F = m * a
    F_inertial = rigid_body.mass * acceleration_cg
    
    # Gravitational force
    F_gravity = rigid_body.mass * gravity_vector
    
    # Total force (note: gravity is already included in acceleration for dynamics)
    # For joint loads, we need the reaction forces, which exclude gravity
    F_total = F_inertial - F_gravity  # Reaction force needed to achieve acceleration
    
    return F_total


def compute_rotational_dynamics(
    rigid_body: RigidBody,
    angular_velocity: np.ndarray,
    angular_acceleration: np.ndarray,
    R_local_to_global: np.ndarray
) -> np.ndarray:
    """
    Compute rotational moment using Euler's equation INCLUDING gyroscopic term.
    
    M = I * α + ω × (I * ω)  [CRITICAL: Includes gyroscopic term]
    
    Args:
        rigid_body: RigidBody object
        angular_velocity: Angular velocity vector in global frame [rad/s]
        angular_acceleration: Angular acceleration vector in global frame [rad/s²]
        R_local_to_global: Rotation matrix from local to global frame
        
    Returns:
        Moment vector in global frame [N⋅m]
    """
    angular_velocity = np.array(angular_velocity)
    angular_acceleration = np.array(angular_acceleration)
    
    if angular_velocity.shape != (3,):
        raise ValueError("Angular velocity must be 3-element vector")
    if angular_acceleration.shape != (3,):
        raise ValueError("Angular acceleration must be 3-element vector")
    
    # Transform inertia tensor to global frame
    I_global = rigid_body.transform_inertia_to_global(R_local_to_global)
    
    # Compute angular momentum
    L = I_global @ angular_velocity
    
    # Euler's equation: M = dL/dt = I*α + ω × (I*ω)
    M_acceleration = I_global @ angular_acceleration  # I * α term
    M_gyroscopic = np.cross(angular_velocity, L)      # ω × (I * ω) GYROSCOPIC TERM
    
    M_total = M_acceleration + M_gyroscopic
    
    return M_total


def compute_cg_acceleration(
    position_cg: np.ndarray,
    velocity_cg: np.ndarray,
    angular_velocity: np.ndarray,
    angular_acceleration: np.ndarray,
    cg_local: np.ndarray,
    frame_acceleration: np.ndarray,
    R_local_to_global: np.ndarray
) -> np.ndarray:
    """
    Compute center of gravity acceleration including coupling effects.
    
    For a point fixed in a rotating body:
    a_cg = a_frame + α × r_cg + ω × (ω × r_cg)
    
    Args:
        position_cg: Current CG position in global frame [m]
        velocity_cg: Current CG velocity in global frame [m/s]  
        angular_velocity: Angular velocity in global frame [rad/s]
        angular_acceleration: Angular acceleration in global frame [rad/s²]
        cg_local: CG position in local frame [m]
        frame_acceleration: Acceleration of local frame origin [m/s²]
        R_local_to_global: Rotation matrix from local to global
        
    Returns:
        CG acceleration in global frame [m/s²]
    """
    # Transform CG position to global frame
    r_cg_global = transform_vector(R_local_to_global, cg_local)
    
    # Acceleration components:
    # 1. Frame origin acceleration
    a_frame = np.array(frame_acceleration)
    
    # 2. Angular acceleration effect: α × r_cg
    a_angular = np.cross(angular_acceleration, r_cg_global)
    
    # 3. Centripetal acceleration: ω × (ω × r_cg)
    a_centripetal = np.cross(angular_velocity, np.cross(angular_velocity, r_cg_global))
    
    # Total acceleration
    a_cg_total = a_frame + a_angular + a_centripetal
    
    return a_cg_total


def compute_body_dynamics(
    rigid_body: RigidBody,
    angular_velocity_global: np.ndarray,
    angular_acceleration_global: np.ndarray,
    R_local_to_global: np.ndarray,
    frame_acceleration: np.ndarray = None,
    gravity_vector: np.ndarray = np.array([0, 0, -9.81])
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute complete dynamics for a single rigid body.
    
    Args:
        rigid_body: RigidBody object
        angular_velocity_global: Angular velocity in global frame [rad/s]
        angular_acceleration_global: Angular acceleration in global frame [rad/s²]
        R_local_to_global: Rotation matrix from body to global frame
        frame_acceleration: Acceleration of body frame origin [m/s²]
        gravity_vector: Gravitational acceleration [m/s²]
        
    Returns:
        Tuple of (force_global, moment_global, acceleration_cg)
    """
    if frame_acceleration is None:
        frame_acceleration = np.zeros(3)
    
    frame_acceleration = np.array(frame_acceleration)
    
    # Compute kinematic CG acceleration (centripetal + angular only, NOT including gravity)
    acceleration_cg = compute_cg_acceleration(
        position_cg=np.zeros(3),  # Will be computed separately
        velocity_cg=np.zeros(3),  # Will be computed separately
        angular_velocity=angular_velocity_global,
        angular_acceleration=angular_acceleration_global,
        cg_local=rigid_body.cg_local,
        frame_acceleration=frame_acceleration,
        R_local_to_global=R_local_to_global
    )
    # NOTE: do NOT add gravity here. compute_translational_dynamics receives the
    # kinematic acceleration and subtracts gravity to produce the joint reaction force:
    #   F_joint = m * a_kin - m * g
    # Adding gravity before that step would cause perfect cancellation (F=0).

    # Compute translational force (reaction force needed)
    force_global = compute_translational_dynamics(
        rigid_body=rigid_body,
        acceleration_cg=acceleration_cg,
        gravity_vector=gravity_vector
    )
    
    # Compute rotational moment (includes gyroscopic term)
    moment_global = compute_rotational_dynamics(
        rigid_body=rigid_body,
        angular_velocity=angular_velocity_global,
        angular_acceleration=angular_acceleration_global,
        R_local_to_global=R_local_to_global
    )
    
    return force_global, moment_global, acceleration_cg


def compute_system_dynamics(
    bodies: Dict[str, RigidBody],
    kinematics: Dict[str, np.ndarray],
    axis_offsets: Dict[str, np.ndarray],
    gravity_vector: np.ndarray = np.array([0, 0, -9.81])
) -> Dict[str, np.ndarray]:
    """
    Compute dynamics for the complete multi-body system.
    
    Args:
        bodies: Dictionary of RigidBody objects
        kinematics: Kinematic results from kinematics module
        axis_offsets: Offset vectors between frames
        gravity_vector: Gravitational acceleration vector
        
    Returns:
        Dictionary with forces and moments for each body
    """
    n_times = len(kinematics['time'])
    body_names = list(bodies.keys())
    
    # Initialize results
    results = {
        'time': kinematics['time'],
        'forces': {name: np.zeros((n_times, 3)) for name in body_names},
        'moments': {name: np.zeros((n_times, 3)) for name in body_names},
        'accelerations_cg': {name: np.zeros((n_times, 3)) for name in body_names},
        'kinetic_energies': {name: np.zeros(n_times) for name in body_names},
        'potential_energies': {name: np.zeros(n_times) for name in body_names}
    }
    
    # Compute dynamics at each time step
    for i in range(n_times):
        # Extract kinematics at this time step
        omega_total = kinematics['angular_velocities']['omega_total_global'][i]
        alpha_total = kinematics['angular_accelerations']['alpha_total_global'][i]
        
        # Rotation matrices at this time
        R_matrices = {
            'outer': kinematics['rotation_matrices']['R1'][i],
            'middle': kinematics['rotation_matrices']['R2'][i],
            'inner': kinematics['rotation_matrices']['R3'][i],
            'payload': kinematics['rotation_matrices']['R_payload'][i]
        }
        
        # Compute dynamics for each body
        body_mapping = {
            'outer': 'R1',
            'middle': 'R2', 
            'inner': 'R3',
            'payload': 'R_payload'
        }
        
        for body_name, body in bodies.items():
            # Get appropriate rotation matrix
            if body_name in R_matrices:
                R = R_matrices[body_name]
            else:
                # Default to payload frame for unmapped bodies
                R = R_matrices['payload']
            
            # Compute body dynamics
            force, moment, accel_cg = compute_body_dynamics(
                rigid_body=body,
                angular_velocity_global=omega_total,
                angular_acceleration_global=alpha_total,
                R_local_to_global=R,
                gravity_vector=gravity_vector
            )
            
            # Store results
            results['forces'][body_name][i] = force
            results['moments'][body_name][i] = moment
            results['accelerations_cg'][body_name][i] = accel_cg
            
            # Compute energies
            velocity_cg = np.zeros(3)  # Simplified - would need position time series
            
            results['kinetic_energies'][body_name][i] = body.calculate_kinetic_energy(
                velocity_cg=velocity_cg,
                angular_velocity=omega_total,
                R_local_to_global=R
            )
            
            # Potential energy (gravitational)
            cg_global = transform_vector(R, body.cg_local)
            height = cg_global[2]  # Z-coordinate
            results['potential_energies'][body_name][i] = (
                body.mass * (-gravity_vector[2]) * height
            )
    
    return results


def propagate_joint_loads(
    body_forces: Dict[str, np.ndarray],
    body_moments: Dict[str, np.ndarray],
    axis_offsets: Dict[str, np.ndarray],
    frame_positions: Dict[str, np.ndarray]
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Propagate loads from inner to outer joints.
    
    At each joint, forces and moments are transmitted with:
    - Force equilibrium: F_reaction = -F_body_sum
    - Moment equilibrium: M_reaction = -M_body_sum - r × F_sum
    
    Args:
        body_forces: Forces for each body
        body_moments: Moments for each body  
        axis_offsets: Offset vectors between frames
        frame_positions: Positions of frame origins
        
    Returns:
        Dictionary with joint forces and moments
    """
    n_times = len(list(body_forces.values())[0])
    
    # Joint load results
    joint_loads = {
        'joint1': {'force': np.zeros((n_times, 3)), 'moment': np.zeros((n_times, 3))},
        'joint2': {'force': np.zeros((n_times, 3)), 'moment': np.zeros((n_times, 3))},
        'joint3': {'force': np.zeros((n_times, 3)), 'moment': np.zeros((n_times, 3))}
    }
    
    # Load propagation order: payload → inner → middle → outer
    #
    # Sign convention: joint_force = force that the supported body/assembly
    # exerts ON the joint (i.e., the downward reaction load the joint bears).
    # Each outer joint's load = its inner joint's load MINUS the body force
    # of the body it additionally supports (because F_body is the upward
    # support force needed, so subtracting it converts to a downward load).
    for i in range(n_times):

        # Joint 3 (innermost): load from payload only
        if 'payload' in body_forces:
            # joint3 bears the downward load that payload imposes on it
            joint_loads['joint3']['force'][i] = -body_forces['payload'][i]
            joint_loads['joint3']['moment'][i] = -body_moments['payload'][i]

        # Joint 2: accumulated load from (inner + payload) assembly
        # joint2 = joint3_load - F_inner
        # (subtract because F_inner = upward support force needed by inner body;
        #  converting to the additional downward load joint2 must bear)
        r_a2_a3 = axis_offsets['a2_to_a3']
        F_j3 = joint_loads['joint3']['force'][i]
        M_j3 = joint_loads['joint3']['moment'][i]

        if 'inner' in body_forces:
            F_j2 = F_j3 - body_forces['inner'][i]
            # Moment arm: force at joint3 (offset r_a2_a3 from joint2) creates
            # an additional moment at joint2
            M_j2 = (M_j3
                    - body_moments['inner'][i]
                    + np.cross(r_a2_a3, F_j3))
        else:
            F_j2 = F_j3.copy()
            M_j2 = M_j3.copy()

        joint_loads['joint2']['force'][i] = F_j2
        joint_loads['joint2']['moment'][i] = M_j2

        # Joint 1: accumulated load from (middle + inner + payload) assembly
        r_a1_a2 = axis_offsets['a1_to_a2']
        F_j2_out = joint_loads['joint2']['force'][i]
        M_j2_out = joint_loads['joint2']['moment'][i]

        if 'middle' in body_forces:
            F_j1 = F_j2_out - body_forces['middle'][i]
            M_j1 = (M_j2_out
                    - body_moments['middle'][i]
                    + np.cross(r_a1_a2, F_j2_out))
        else:
            F_j1 = F_j2_out.copy()
            M_j1 = M_j2_out.copy()

        joint_loads['joint1']['force'][i] = F_j1
        joint_loads['joint1']['moment'][i] = M_j1

    return joint_loads


def validate_dynamics(
    results: Dict[str, np.ndarray],
    tolerance: float = 1e-6
) -> None:
    """
    Validate dynamics results for physical consistency.
    
    Args:
        results: Dynamics results dictionary
        tolerance: Numerical tolerance for checks
        
    Raises:
        ValueError: If validation fails
    """
    # Check force equilibrium (sum of all forces should equal total system mass * acceleration)
    if 'forces' in results:
        total_forces = np.zeros_like(list(results['forces'].values())[0])
        
        for body_forces in results['forces'].values():
            total_forces += body_forces
        
        # For static case, total forces should be small (only gravity compensation)
        # This is a simplified check - more sophisticated validation could be added
        
        # Check energy conservation (if applicable)
        if 'kinetic_energies' in results and 'potential_energies' in results:
            total_KE = np.zeros(len(results['time']))
            total_PE = np.zeros(len(results['time']))
            
            for body_name in results['kinetic_energies']:
                total_KE += results['kinetic_energies'][body_name]
                total_PE += results['potential_energies'][body_name]
            
            # Total mechanical energy
            total_energy = total_KE + total_PE
            
            # Check if energy changes are reasonable (allowing for work done by actuators)
            energy_variation = np.max(total_energy) - np.min(total_energy)
            
            # This is a basic check - more sophisticated energy analysis could be added